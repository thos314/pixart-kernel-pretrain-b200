_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 KERNEL-v2 (门控核) + lr=1e-3 : 低秩 AlphaKernel-v2(参数对齐base) =====
# 目的: 在 PixArt 600M 从零预训练上, 评估 v2 门控核架构 (相对 v1 / baseline) 的收敛优劣。
# v2 架构: A2 = LN( IP ⊙ K(X,M) ) @ W2   (IP = X@M^T 原始内积逐元素门控 K, SwiGLU 风格)
#   - 与 v1 (A2 = LN(K(X,M)) @ W2) 参数量完全相同 (低秩 p=harmonic-mean, M+W2 ≈ base W0)。
#   - 门控插在 mix 与 LN 之间, 与 fused mix_ln CUDA 算子不兼容 → 强制纯 PyTorch 前向。
# 唯一对比变量 = 架构(v2 门控) + lr=1e-3; 其余 (数据/全局batch/warmup/seed) 与 base/v1 对齐。
load_from = None
use_kernel = True
kernel_groups = None        # None = 每层用 num_heads 分组 (与 v1/base 一致)
kernel_norm = True          # K 之后 LayerNorm 再乘 W2 (方案A)
kernel_p_full = False       # 低秩: p=harmonic-mean(dim,out/G), 参数量对齐 base (不采用 fullrank)
kernel_v2 = True            # << 门控核 v2: LN(IP ⊙ K)·W2
use_fused_kernel = False    # v2 与 fused mix_ln 不兼容 (代码内也会强制关), 走纯 PyTorch
seed = 42                   # 同 seed
# 纯 PyTorch 路径单块内 7 层中间张量驻留, bs256 易 OOM →
# bs64 × accum4 × 4卡 = 1024 global (与 base/v1 全局 batch 一致, 仅 per-GPU micro-batch 变小)。
# 注意 step 口径: accum4 → 日志 global_step ÷4 才是优化步 (=已见样本/1024)。
train_batch_size = 64
gradient_accumulation_steps = 4
# lr = 1e-3 (constant + warmup1000, 与其余 run 同 schedule), 其余继承 stage1
optimizer = dict(type='AdamW', lr=1e-3, weight_decay=0.03, eps=1e-10)
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_v2_lr1e3'
