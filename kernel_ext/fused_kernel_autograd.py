"""Differentiable fused kernel-mix + LayerNorm (training support).

Wraps ONLY the middle section `mix_ln` (Gaussian/poly kernel mix -> LayerNorm)
in a torch.autograd.Function with a hand-derived analytical backward. The two
matmuls (IP = X@M^T, out = K_normed@W2), the softmax of kernel_weights, and the
X_sq/M_sq reductions stay as ordinary PyTorch ops, so autograd differentiates
them natively.

Forward uses the CUDA kernel on GPU (fast) and a PyTorch fallback on CPU (for
gradcheck). Backward is pure PyTorch here (vectorized); a CUDA backward kernel
is a later optimization. Validated by gradcheck on CPU (see __main__).

Middle math (per element, last dim j of length p; LayerNorm over j):
    dist = X_sq + M_sq - 2*IP
    kg   = exp(-gamma * dist / D)
    pb   = IP / sqrt(D) + poly_c
    km   = w0*kg + w1*pb + w2*pb^2 + w3*pb^3
    K    = layer_norm(km, (p,), ln_w, ln_b, eps)         # affine included
"""
import os, sys, math
import torch
import torch.nn.functional as F

_EXT = None


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    import alpha_kernel_ext as ext
    _EXT = ext
    return ext


def _mix_ln_forward_torch(IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b, in_feat, eps, gated=False):
    """PyTorch forward of the middle (CPU fallback / reference). All shapes:
    IP [B,G,L,p], X_sq [B,L], M_sq [G,p], gamma/poly_c [G], w [G,4], ln_* [p].
    gated=True → v2: LN(IP ⊙ K) (原始内积门控); False → v1: LN(K)."""
    inv_D = 1.0 / in_feat
    inv_scale = 1.0 / math.sqrt(in_feat)
    Xsq = X_sq.unsqueeze(1).unsqueeze(-1)        # [B,1,L,1]
    Msq = M_sq.unsqueeze(0).unsqueeze(2)         # [1,G,1,p]
    gam = gamma.view(1, -1, 1, 1)
    pc  = poly_c.view(1, -1, 1, 1)
    w0, w1, w2, w3 = [w[:, i].view(1, -1, 1, 1) for i in range(4)]

    dist = Xsq + Msq - 2.0 * IP
    kg   = torch.exp(-gam * dist * inv_D)
    pb   = IP * inv_scale + pc
    km   = w0 * kg + w1 * pb + w2 * pb * pb + w3 * pb * pb * pb
    if gated:
        km = IP * km
    return F.layer_norm(km, (IP.shape[-1],), ln_w, ln_b, eps)


def _mix_ln_backward_torch(g_out, IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b, in_feat, eps, gated=False):
    """Analytical backward. Returns grads for (IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b).
    gated=True → v2: LN 输入是 (IP ⊙ km_mix); 梯度按 km_mix=IP*kmix 链式拆分。"""
    p = IP.shape[-1]
    inv_D = 1.0 / in_feat
    inv_scale = 1.0 / math.sqrt(in_feat)
    Xsq = X_sq.unsqueeze(1).unsqueeze(-1)
    Msq = M_sq.unsqueeze(0).unsqueeze(2)
    gam = gamma.view(1, -1, 1, 1)
    pc  = poly_c.view(1, -1, 1, 1)
    w0, w1, w2, w3 = [w[:, i].view(1, -1, 1, 1) for i in range(4)]

    # ---- recompute forward intermediates ----
    dist = Xsq + Msq - 2.0 * IP
    kg   = torch.exp(-gam * dist * inv_D)
    pb   = IP * inv_scale + pc
    pb2  = pb * pb
    pb3  = pb2 * pb
    kmix = w0 * kg + w1 * pb + w2 * pb2 + w3 * pb3   # 门控前的 mix 值
    km   = IP * kmix if gated else kmix              # LN 的输入
    mean = km.mean(-1, keepdim=True)
    xmu  = km - mean
    var  = (xmu * xmu).mean(-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    y    = xmu * rstd                              # normalized, pre-affine

    # ---- affine ----
    dln_b = g_out.sum(dim=(0, 1, 2))
    dln_w = (g_out * y).sum(dim=(0, 1, 2))
    dy = g_out * ln_w                              # [B,G,L,p]

    # ---- LayerNorm backward over last dim p ----
    mean_dy   = dy.mean(-1, keepdim=True)
    mean_dy_y = (dy * y).mean(-1, keepdim=True)
    dkgated = rstd * (dy - mean_dy - y * mean_dy_y)   # grad wrt LN 输入 (km)

    # ---- gate split: km = IP * kmix ----
    if gated:
        dkm = dkgated * IP        # grad wrt kmix
        dIP_gate = dkgated * kmix  # 门控对 IP 的额外贡献
    else:
        dkm = dkgated
        dIP_gate = 0.0

    # ---- kernel mix backward (对 kmix) ----
    dkg = dkm * w0
    dpb = dkm * (w1 + 2.0 * w2 * pb + 3.0 * w3 * pb2)
    dw0 = (dkm * kg).sum(dim=(0, 2, 3))
    dw1 = (dkm * pb).sum(dim=(0, 2, 3))
    dw2 = (dkm * pb2).sum(dim=(0, 2, 3))
    dw3 = (dkm * pb3).sum(dim=(0, 2, 3))
    dw  = torch.stack([dw0, dw1, dw2, dw3], dim=-1)   # [G,4]

    # ---- gaussian backward: kg = exp(-gam*dist*inv_D) ----
    d_dist = dkg * kg * (-gam * inv_D)               # [B,G,L,p]
    dgamma = (dkg * kg * (-dist * inv_D)).sum(dim=(0, 2, 3))

    # ---- dist = X_sq + M_sq - 2*IP ; pb = IP*inv_scale + poly_c ----
    dX_sq   = d_dist.sum(dim=(1, 3))                  # [B,L]
    dM_sq   = d_dist.sum(dim=(0, 2))                  # [G,p]
    dpoly_c = dpb.sum(dim=(0, 2, 3))                  # [G]
    dIP     = (-2.0) * d_dist + dpb * inv_scale + dIP_gate   # [B,G,L,p]

    return dIP, dX_sq, dM_sq, dgamma, dpoly_c, dw, dln_w, dln_b


class _MixLN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b, in_feat, eps, gated):
        ctx.in_feat = float(in_feat)
        ctx.eps = float(eps)
        ctx.gated = bool(gated)
        ctx.save_for_backward(IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b)
        if IP.is_cuda:
            ext = _load_ext()
            return ext.kernel_mix_ln(
                IP, X_sq.contiguous(), M_sq.contiguous(),
                gamma.float().contiguous(), poly_c.float().contiguous(), w.float().contiguous(),
                ln_w.float().contiguous(), ln_b.float().contiguous(),
                float(in_feat), float(eps), bool(gated))
        return _mix_ln_forward_torch(IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b,
                                     ctx.in_feat, ctx.eps, ctx.gated)

    @staticmethod
    def backward(ctx, g_out):
        IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b = ctx.saved_tensors
        if IP.is_cuda:
            ext = _load_ext()
            dIP, dX_sq, dM_sq, dgamma, dpoly_c, dw, dln_w, dln_b = ext.kernel_mix_ln_backward(
                g_out.contiguous(), IP, X_sq.contiguous(), M_sq.contiguous(),
                gamma.float().contiguous(), poly_c.float().contiguous(), w.float().contiguous(),
                ln_w.float().contiguous(), ctx.in_feat, ctx.eps, ctx.gated)
        else:
            # CPU/gradcheck path: keep fp64 exact (only upcast bf16/fp16 to fp32)
            wdt = torch.float32 if IP.dtype in (torch.float16, torch.bfloat16) else IP.dtype
            c = lambda t: t.to(wdt)
            dIP, dX_sq, dM_sq, dgamma, dpoly_c, dw, dln_w, dln_b = _mix_ln_backward_torch(
                c(g_out), c(IP), c(X_sq), c(M_sq), c(gamma), c(poly_c),
                c(w), c(ln_w), c(ln_b), ctx.in_feat, ctx.eps, ctx.gated)
        return (dIP.to(IP.dtype), dX_sq.to(X_sq.dtype), dM_sq.to(M_sq.dtype),
                dgamma.to(gamma.dtype), dpoly_c.to(poly_c.dtype), dw.to(w.dtype),
                dln_w.to(ln_w.dtype), dln_b.to(ln_b.dtype), None, None, None)


def mix_ln(IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b, in_feat, eps=1e-5, gated=False):
    return _MixLN.apply(IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b, in_feat, eps, gated)


def kernel_mapping_fused_grad(X, W0_weight, G, p, W2, ln_weight, ln_bias,
                              gamma, poly_c, kernel_weights, eps=1e-5):
    """Differentiable drop-in for _kernel_mapping (training). X [B,L,in_feat] -> [B,L,G*p].
    All ops except mix_ln are native-autograd."""
    B, L, in_feat = X.shape
    M = W0_weight.view(G, p, in_feat)
    # fp32 accumulation for low-precision I/O; keep fp32/fp64 as-is (gradcheck)
    acc = torch.float32 if X.dtype in (torch.float16, torch.bfloat16) else X.dtype
    X_sq = (X ** 2).sum(-1, dtype=acc)
    M_sq = (M ** 2).sum(-1, dtype=acc)
    IP   = torch.einsum('bld,gpd->bglp', X, M).contiguous()
    w    = F.softmax(kernel_weights, dim=-1)
    K_normed = mix_ln(IP, X_sq, M_sq, gamma.reshape(G), poly_c.reshape(G), w,
                      ln_weight, ln_bias, float(in_feat), eps)
    out = torch.einsum('bglp,gpc->blgc', K_normed, W2).flatten(2)
    return out


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # CPU gradcheck of the analytical backward (double precision, small shapes).
    torch.manual_seed(0)
    B, G, L, p = 2, 3, 4, 8
    in_feat = 64
    dt = torch.float64
    IP     = (torch.randn(B, G, L, p, dtype=dt) * 0.3).requires_grad_()
    X_sq   = (torch.rand(B, L, dtype=dt) + 0.5).requires_grad_()
    M_sq   = (torch.rand(G, p, dtype=dt) + 0.5).requires_grad_()
    gamma  = (torch.rand(G, dtype=dt) + 0.5).requires_grad_()
    poly_c = (0.1 * torch.randn(G, dtype=dt)).requires_grad_()
    w      = F.softmax(torch.randn(G, 4, dtype=dt), dim=-1).requires_grad_()
    ln_w   = (torch.rand(p, dtype=dt) + 0.5).requires_grad_()
    ln_b   = (0.1 * torch.randn(p, dtype=dt)).requires_grad_()

    print("running gradcheck (CPU, float64) ...")
    for gated in (False, True):
        ok = torch.autograd.gradcheck(
            lambda *a: _MixLN.apply(*a, in_feat, 1e-5, gated),
            (IP, X_sq, M_sq, gamma, poly_c, w, ln_w, ln_b),
            eps=1e-6, atol=1e-5, rtol=1e-3, nondet_tol=0.0)
        print(f"gradcheck mix_ln (gated={gated}):", "PASS" if ok else "FAIL")

    # Also gradcheck the full mapping (X, W0, W2, gamma, poly_c, kernel_weights).
    in_feat2 = 16
    X  = (torch.randn(1, 5, in_feat2, dtype=dt) * 0.5).requires_grad_()
    W0 = (torch.randn(G * p, in_feat2, dtype=dt) / in_feat2 ** 0.5).requires_grad_()
    W2 = (torch.randn(G, p, p, dtype=dt) * 0.1).requires_grad_()
    lnw = (torch.rand(p, dtype=dt) + 0.5).requires_grad_()
    lnb = (0.1 * torch.randn(p, dtype=dt)).requires_grad_()
    gam = (torch.rand(G, dtype=dt) + 0.5).requires_grad_()
    pc  = (0.1 * torch.randn(G, dtype=dt)).requires_grad_()
    kw  = torch.randn(G, 4, dtype=dt).requires_grad_()
    ok2 = torch.autograd.gradcheck(
        lambda X, W0, W2, lnw, lnb, gam, pc, kw:
            kernel_mapping_fused_grad(X, W0, G, p, W2, lnw, lnb, gam, pc, kw),
        (X, W0, W2, lnw, lnb, gam, pc, kw),
        eps=1e-6, atol=1e-5, rtol=1e-3)
    print("gradcheck full mapping:", "PASS" if ok2 else "FAIL")
