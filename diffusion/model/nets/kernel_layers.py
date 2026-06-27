"""
AlphaKernel: 参数对齐的核映射线性层 (nn.Linear 的 drop-in 替换)。
把标准 out = X·W0ᵀ 替换成 out = K(X, M)·W2:
  M  = 每组锚点 [G, p, in]
  K(X,M) = softmax(w)·[Gauss, poly¹, poly², poly³]  逐组混合核, [.., G, p]
  out = (LN(K)) · W2     W2=[G, p, out/G]
p 取调和平均使 (M+W2) 参数量 ≈ 原 W0 (out·in), 保证与 baseline 公平对比。
泛化自 diffsynth wan_video_dit.KernelSelfAttention / KernelFFN。
从零训练用: M/W2~0.02·randn, gamma=1, poly_c=0, kernel_weights=0(均匀混合)。
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- fused CUDA mix_ln (可选加速; 失败则纯 PyTorch 回退) ----
_MIXLN = None
_MIXLN_TRIED = False
# fused CUDA 扩展目录: 默认用仓库内 kernel_ext/(需先编译, 见 README/kernel_ext/setup.py); 可用 env ALPHA_KERNEL_EXT_DIR 覆盖
_KERNEL_EXT_DIR = os.environ.get(
    'ALPHA_KERNEL_EXT_DIR',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'kernel_ext')))


def _get_mixln():
    """懒加载 fused mix_ln (来自 DiffSynth kernel_ext)。返回 None 表示不可用。"""
    global _MIXLN, _MIXLN_TRIED
    if _MIXLN_TRIED:
        return _MIXLN
    _MIXLN_TRIED = True
    try:
        import sys
        if _KERNEL_EXT_DIR not in sys.path:
            sys.path.insert(0, _KERNEL_EXT_DIR)
        import alpha_kernel_ext  # noqa: F401  (触发 .so 加载, 须与当前 torch ABI 匹配)
        from fused_kernel_autograd import mix_ln
        _MIXLN = mix_ln
    except Exception as e:
        print(f"[KernelLinear] fused mix_ln 不可用, 用纯 PyTorch: {e}")
        _MIXLN = None
    return _MIXLN


class KernelLinear(nn.Module):
    def __init__(self, in_features, out_features, groups=1, bias=True,
                 norm=True, eps=1e-5, use_fused=False, p_full=False, v2=False,
                 residual=False, residual_ratio=1.0):
        super().__init__()
        assert out_features % groups == 0, f"out_features({out_features}) % groups({groups}) != 0"
        # v2: 门控核 LN(IP ⊙ K(X,M))·W2 (SwiGLU 风格, 用原始内积 IP 逐元素门控 K), 参数量与 v1 相同。
        # fused mix_ln CUDA 算子已支持门控(gated=v2, 2026-06-21), v2 也可走 fused 加速。
        #
        # residual (v3): out = X·W0ᵀ + K(X,M)·W2 + bias  —— 主导线性项 + 非线性核残差。
        #   * W0[out,in]: 主导项, 与 base nn.Linear 同形状/同初值 (在 _kl_from_linear 里拷贝 base 权重);
        #   * M[G,p,in] / W2[G,p,out/G]: 两个独立参数 (区别于 fullrank 里 M 兼任主权重的"一个参数"方案),
        #     K(X,M) 为高斯+poly 混合核+LN, 不含任何线性 → 纯非线性残差;
        #   * W2 初始化小 → 残差初值≈0, 训练初期 XW 主导, 核项缓慢长出;
        #   * p 由 residual_ratio 控制: 额外参数 ≈ p·(G·in+out) = ratio·(out·in), 即增幅≈ratio×base。
        self.v2 = v2
        self.residual = residual
        self.use_fused = use_fused      # CUDA 上用 fused mix_ln 加速 (需 norm=True; gated 由 v2 决定)
        self.in_features = in_features
        self.out_features = out_features
        self.groups = groups
        self.out_per_g = out_features // groups
        if residual:
            # 增幅控制: 额外参数 p·G·in (M) + p·out (W2) ≈ ratio·(out·in)
            #   => p = ratio·out·in / (G·in + out)
            self.p = max(1, round(residual_ratio * out_features * in_features
                                  / (groups * in_features + out_features)))
        elif p_full:
            # 满秩变体: p = out/G  =>  M[G,p,in] 与 base W0[out,in] 参数量逐位相等,
            # G·p = out_features 补掉有效秩瓶颈; W2[G,p,out/G] 成为唯一多出参数 (~+out/G·out)。
            self.p = self.out_per_g
        else:
            # 参数对齐: G·p·(in+out/G) ≈ G·(out/G)·in  =>  p = in·(out/G)/(in+out/G)
            self.p = max(1, round(in_features * self.out_per_g / (in_features + self.out_per_g)))

        # 主导线性项 W0 (仅 residual 模式): 形状与 base nn.Linear 对齐, 初值在 _kl_from_linear 里拷贝
        self.W0 = nn.Parameter(torch.empty(out_features, in_features)) if residual else None

        # 核残差初值: residual 模式下 W2 用更小的 std (0.005), 保证初期残差≈0、XW 主导
        m_std = 0.02
        w2_std = 0.005 if residual else 0.02
        self.M = nn.Parameter(torch.randn(groups, self.p, in_features) * m_std)
        self.W2 = nn.Parameter(torch.randn(groups, self.p, self.out_per_g) * w2_std)
        self.gamma = nn.Parameter(torch.ones(groups, 1, 1))
        self.poly_c = nn.Parameter(torch.zeros(groups, 1, 1))
        self.kernel_weights = nn.Parameter(torch.zeros(groups, 4))   # softmax→均匀
        self.norm = norm
        if norm:
            self.ln_weight = nn.Parameter(torch.ones(self.p))
            self.ln_bias = nn.Parameter(torch.zeros(self.p))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.eps = eps

    def forward(self, x):
        # x: [..., in_features]  ->  [..., out_features]
        lead = x.shape[:-1]
        X = x.reshape(-1, self.in_features)          # [N, in]
        N, D = X.shape

        mixln = _get_mixln() if (self.use_fused and self.norm and x.is_cuda) else None
        if mixln is not None:
            # ---- fused 路径: IP/out matmul 留 PyTorch, 中间 mix+LN 交给 CUDA 算子 ----
            # CUDA kernel 要求 X_sq/M_sq 为 fp32 (内部 fp32 数学); IP 可保持 bf16/fp16
            X_sq = (X ** 2).sum(-1, dtype=torch.float32)                  # [N] fp32
            M_sq = (self.M ** 2).sum(-1, dtype=torch.float32)            # [G,p] fp32
            IP = torch.einsum('nd,gpd->gnp', X, self.M).unsqueeze(0).contiguous()  # [1,G,N,p]
            w = F.softmax(self.kernel_weights, dim=-1)                    # [G,4]
            K = mixln(IP, X_sq.view(1, N), M_sq,
                      self.gamma.reshape(self.groups), self.poly_c.reshape(self.groups), w,
                      self.ln_weight, self.ln_bias, float(self.in_features), self.eps,
                      gated=self.v2)  # [1,G,N,p]; gated=v2 → LN(IP⊙K)
            out = torch.einsum('bgnp,gpc->bngc', K, self.W2).reshape(N, self.out_features)
        else:
            # ---- 纯 PyTorch 路径 ----
            scale = D ** 0.5
            X_sq = (X ** 2).sum(-1).view(1, N, 1)        # [1,N,1]
            M_sq = (self.M ** 2).sum(-1).unsqueeze(1)    # [G,1,p]
            IP = torch.einsum('nd,gpd->gnp', X, self.M)  # [G,N,p]
            gamma = self.gamma.view(self.groups, 1, 1)
            K_gauss = torch.exp(-gamma * (X_sq + M_sq - 2.0 * IP) / D)
            pb = IP / scale + self.poly_c.view(self.groups, 1, 1)
            w = F.softmax(self.kernel_weights, dim=-1)
            w0, w1, w2, w3 = [w[:, i].view(self.groups, 1, 1) for i in range(4)]
            K_mixed = w0 * K_gauss + w1 * pb + w2 * pb ** 2 + w3 * pb ** 3
            if self.v2:
                K_mixed = IP * K_mixed   # gated: 原始内积 IP ⊙ K (SwiGLU 风格), 在 LN 之前
            if self.norm:
                K_mixed = F.layer_norm(K_mixed, (self.p,), self.ln_weight, self.ln_bias, self.eps)
            out = torch.einsum('gnp,gpc->ngc', K_mixed, self.W2).reshape(N, self.out_features)

        if self.residual:
            # 主导线性项 XW0ᵀ + 非线性核残差 (out 此时是核分支输出)
            out = F.linear(X, self.W0) + out
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*lead, self.out_features)

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, groups={self.groups}, "
                f"p={self.p}, norm={self.norm}")


def make_linear(in_features, out_features, bias=True, use_kernel=False, groups=1, **kw):
    """统一构造: use_kernel=False→nn.Linear; True→KernelLinear。供 PixArt block 调用。"""
    if use_kernel:
        return KernelLinear(in_features, out_features, groups=groups, bias=bias, **kw)
    return nn.Linear(in_features, out_features, bias=bias)


def _kl_from_linear(lin, groups, norm, use_fused, p_full=False, v2=False,
                    residual=False, residual_ratio=1.0):
    kl = KernelLinear(lin.in_features, lin.out_features, groups=groups,
                      bias=(lin.bias is not None), norm=norm, use_fused=use_fused,
                      p_full=p_full, v2=v2, residual=residual, residual_ratio=residual_ratio)
    if residual:
        # 主导项 W0/bias 用 base nn.Linear 的同位置权重初始化 → 与 baseline 完全对齐 (形状+初值)
        with torch.no_grad():
            kl.W0.copy_(lin.weight)
            if lin.bias is not None and kl.bias is not None:
                kl.bias.copy_(lin.bias)
    return kl.to(lin.weight.device, lin.weight.dtype)


def kernelize_pixart(model, groups=None, norm=True, use_fused=False, verbose=True, p_full=False, v2=False,
                     residual=False, residual_ratio=1.0):
    """建模后手术: 把每个 PixArtBlock 内的线性投影替换成参数对齐的 KernelLinear。
    范围(已和用户确认): self-attn qkv/proj + cross-attn q/kv/proj + mlp fc1/fc2 全换；
    embedder / t_block(adaLN 调制) / final_layer 保持线性不动。
    groups=None → 用每块的 num_heads。use_fused=True → CUDA 上用 fused mix_ln 加速。"""
    n = 0
    kw = dict(p_full=p_full, v2=v2, residual=residual, residual_ratio=residual_ratio)
    for blk in model.blocks:
        g = groups or blk.attn.num_heads
        blk.attn.qkv = _kl_from_linear(blk.attn.qkv, g, norm, use_fused, **kw)
        blk.attn.proj = _kl_from_linear(blk.attn.proj, g, norm, use_fused, **kw)
        blk.cross_attn.q_linear = _kl_from_linear(blk.cross_attn.q_linear, g, norm, use_fused, **kw)
        blk.cross_attn.kv_linear = _kl_from_linear(blk.cross_attn.kv_linear, g, norm, use_fused, **kw)
        blk.cross_attn.proj = _kl_from_linear(blk.cross_attn.proj, g, norm, use_fused, **kw)
        blk.mlp.fc1 = _kl_from_linear(blk.mlp.fc1, g, norm, use_fused, **kw)
        blk.mlp.fc2 = _kl_from_linear(blk.mlp.fc2, g, norm, use_fused, **kw)
        n += 7
    if verbose:
        print(f"[kernelize_pixart] 替换 {n} 个线性层为 KernelLinear "
              f"(groups={'num_heads' if groups is None else groups}, norm={norm}, "
              f"use_fused={use_fused}, p_full={p_full}, v2={v2}, "
              f"residual={residual}, residual_ratio={residual_ratio}); embedder/调制/输出层保持线性")
    return model
