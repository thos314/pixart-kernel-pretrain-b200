_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 KERNEL-v2 (门控核) + lr=5e-4 : 与已有 base/v1 公平三方对照 =====
# lr=5e-4 上已有训满 10k 的公平对照: baseline_lr5e4(val@10k=0.23216) 与
# kernel_lowrank_lr5e4(v1, val@10k=0.23286)。本组补 v2 门控核, 同 lr/同参数量/同 global batch,
# 直接做 base vs v1 vs v2 的干净三方对比 (val_loss 固定batch fp32, 逐优化步可比)。
# v2 架构: A2 = LN( IP ⊙ K(X,M) ) @ W2 (IP=X@M^T 原始内积逐元素门控 K, SwiGLU 风格), 参数量同 v1。
load_from = None
use_kernel = True
kernel_groups = None        # None = 每层用 num_heads 分组 (与 v1/base 一致)
kernel_norm = True
kernel_p_full = False       # 低秩: 参数量对齐 base (与 v1 lowrank_lr5e4 同口径)
kernel_v2 = True            # 门控核 v2
use_fused_kernel = True     # v2 fused CUDA 已支持门控(gated, 2026-06-21) → 用 fused 加速
seed = 42
# fused 省显存, bs256×accum1×4卡 = 1024 global, 与 base/v1 lr5e4 完全同 batching(可逐步比, step=优化步)。
train_batch_size = 256
gradient_accumulation_steps = 1
optimizer = dict(type='AdamW', lr=5e-4, weight_decay=0.03, eps=1e-10)
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_v2_lr5e4'
