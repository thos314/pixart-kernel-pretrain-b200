"""
KernelLoRA: 把预训练版"残差核"(kernel_layers.KernelLinear residual=True) 改写成 LoRA 式 SFT 适配器。

核心区别(对比预训练残差版):
  预训练版 residual:  out = X·W0ᵀ + K(X,M)·W2 + b      —— W0 也参与训练(全参)
  LoRA 式 SFT 版   :  out = base(x)[冻结] + K(X,M)·W2  —— W0/b 冻结, 只训练核残差分支

与 LoRA 的对应关系:
  - 冻结主干 base nn.Linear          ↔ LoRA 冻结 W0
  - 旁路加法注入 + K(X,M)·W2         ↔ LoRA 的 + B·A·x  (这里旁路是非线性核, 不是低秩线性)
  - W2 零初值(std 小) → 残差初值≈0  ↔ LoRA 的 B=0, 训练从原模型行为出发
  - ratio 控制额外参数量 p           ↔ LoRA 的 rank r

⚠️ 与 LoRA 的关键不同: 核残差是**非线性**的, 无法像 LoRA 那样把旁路合并回 W0 (no merge),
   推理时必须保留核分支。换来的是比低秩线性更强的表达力(高斯/多项式混合核)。

K(X,M) 数学与 kernel_layers.KernelLinear 的纯 PyTorch 路径完全一致(已验证)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class KernelLoRALinear(nn.Module):
    """冻结 base nn.Linear, 旁加可训练非线性核残差 K(X,M)·W2 (LoRA 式加法注入)。

    Args:
        base:   被包裹的 nn.Linear(权重冻结, 不复制, 直接引用以省显存)
        groups: 分组数(类比多头; 默认 1 = 全连接核)
        ratio:  额外参数比例, p = round(ratio·out·in / (G·in + out))。类比 LoRA rank。
                SFT 建议 0.1~0.25(参数高效); =1.0 时额外参数≈base 大小。
        norm:   核输出是否过 LayerNorm(沿 p 维), 默认 True。
        v2:     门控核 LN(IP⊙K)·W2 (SwiGLU 风格), 默认 False。
        w2_std: W2 初值 std。默认 0.0 → W2 零初值, 残差 step0 严格=0, 输出完全等于
                原模型(LoRA 式 B=0 零初值, SFT 从原行为出发)。设>0 则残差小扰动起步。
    """

    def __init__(self, base: nn.Linear, groups: int = 1, ratio: float = 0.25,
                 norm: bool = True, v2: bool = False, eps: float = 1e-5,
                 w2_std: float = 0.0, m_std: float = 0.02):
        super().__init__()
        assert isinstance(base, nn.Linear)
        in_f, out_f = base.in_features, base.out_features
        assert out_f % groups == 0, f"out_features({out_f}) % groups({groups}) != 0"

        # --- 冻结主干(LoRA 式: 不训练 base, 也不复制权重, 直接引用) ---
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = in_f
        self.out_features = out_f
        self.groups = groups
        self.out_per_g = out_f // groups
        self.v2 = v2
        self.norm = norm
        self.eps = eps

        # 额外参数量 p·G·in (M) + p·out (W2) ≈ ratio·(out·in) => p = ratio·out·in/(G·in+out)
        self.p = max(1, round(ratio * out_f * in_f / (groups * in_f + out_f)))

        # --- 可训练核残差分支 ---
        self.M = nn.Parameter(torch.randn(groups, self.p, in_f) * m_std)
        # W2 零初值(默认) → 核残差 step0 严格=0, 输出==原模型(LoRA 式 B=0)
        W2_init = torch.zeros(groups, self.p, self.out_per_g) if w2_std == 0.0 \
            else torch.randn(groups, self.p, self.out_per_g) * w2_std
        self.W2 = nn.Parameter(W2_init)
        self.gamma = nn.Parameter(torch.ones(groups, 1, 1))
        self.poly_c = nn.Parameter(torch.zeros(groups, 1, 1))
        self.kernel_weights = nn.Parameter(torch.zeros(groups, 4))   # softmax→均匀混合
        if norm:
            self.ln_weight = nn.Parameter(torch.ones(self.p))
            self.ln_bias = nn.Parameter(torch.zeros(self.p))

    def _kernel(self, X: torch.Tensor) -> torch.Tensor:
        """X:[N,in] -> [N,out]。纯 PyTorch, 与 KernelLinear 一致。"""
        N, D = X.shape
        scale = D ** 0.5
        X_sq = (X ** 2).sum(-1).view(1, N, 1)            # [1,N,1]
        M_sq = (self.M ** 2).sum(-1).unsqueeze(1)        # [G,1,p]
        IP = torch.einsum('nd,gpd->gnp', X, self.M)      # [G,N,p]
        gamma = self.gamma.view(self.groups, 1, 1)
        K_gauss = torch.exp(-gamma * (X_sq + M_sq - 2.0 * IP) / D)
        pb = IP / scale + self.poly_c.view(self.groups, 1, 1)
        w = F.softmax(self.kernel_weights, dim=-1)
        w0, w1, w2, w3 = [w[:, i].view(self.groups, 1, 1) for i in range(4)]
        K = w0 * K_gauss + w1 * pb + w2 * pb ** 2 + w3 * pb ** 3
        if self.v2:
            K = IP * K                                   # gated
        if self.norm:
            K = F.layer_norm(K, (self.p,), self.ln_weight, self.ln_bias, self.eps)
        out = torch.einsum('gnp,gpc->ngc', K, self.W2).reshape(N, self.out_features)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        base_out = self.base(x)                          # 冻结主干(含 bias)
        X = x.reshape(-1, self.in_features).to(self.M.dtype)
        res = self._kernel(X).reshape(*lead, self.out_features).to(base_out.dtype)
        return base_out + res                            # LoRA 式加法

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, groups={self.groups}, "
                f"p={self.p}, norm={self.norm}, v2={self.v2}  [base frozen]")


# --------------------------------------------------------------------------- #
# 注入工具: 把模型里指定的 nn.Linear 替换成 KernelLoRALinear(冻结主干, 只训练核残差)
# --------------------------------------------------------------------------- #
def _get_parent(model, dotted):
    *parents, last = dotted.split('.')
    obj = model
    for pn in parents:
        obj = getattr(obj, pn)
    return obj, last


def add_kernel_lora(model, target_keys=('q_proj', 'k_proj', 'v_proj', 'o_proj',
                                        'gate_proj', 'up_proj', 'down_proj'),
                    groups=1, ratio=0.25, norm=True, v2=False, verbose=True):
    """遍历替换: 名字命中 target_keys 的 nn.Linear → KernelLoRALinear。

    默认 target_keys 是 Qwen3/Llama 的注意力+MLP 投影名; PixArt 用 ('qkv','proj','q_linear',
    'kv_linear','fc1','fc2')。替换后 base 权重自动冻结, 只有核残差分支可训练。
    返回 (model, n_replaced)。
    """
    to_replace = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(k in name.split('.')[-1] for k in target_keys):
            to_replace.append(name)
    for name in to_replace:
        parent, attr = _get_parent(model, name)
        base = getattr(parent, attr)
        setattr(parent, attr, KernelLoRALinear(base, groups=groups, ratio=ratio,
                                               norm=norm, v2=v2))
    if verbose:
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"[add_kernel_lora] 替换 {len(to_replace)} 个 Linear 为 KernelLoRALinear "
              f"(groups={groups}, ratio={ratio}, v2={v2}); "
              f"可训练 {n_tr/1e6:.2f}M / 总 {n_all/1e6:.1f}M ({100*n_tr/n_all:.2f}%)")
    return model, len(to_replace)


def mark_only_kernel_trainable(model):
    """保险: 冻结所有非 KernelLoRA 参数, 只留核残差分支可训练(同 LoRA 的 mark_only_lora)。"""
    for name, p in model.named_parameters():
        keep = any(t in name for t in ('.M', '.W2', '.gamma', '.poly_c',
                                       '.kernel_weights', '.ln_weight', '.ln_bias'))
        # 仅当该参数属于 KernelLoRALinear 时才训练; base.* 一律冻结
        p.requires_grad_(keep and '.base.' not in name)
    return model
