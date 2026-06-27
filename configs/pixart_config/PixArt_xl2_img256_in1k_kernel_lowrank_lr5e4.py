_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== LR 搜索 KERNEL-LOWRANK: 低秩 AlphaKernel(参数对齐base), lr=5e-4 =====
# 目的: 搜 kernel 模型的"极限"。lr1e-4 下 kernel(低秩) 仍不及 base_lr1e4,
# 继续加大 lr(1e-4 -> 5e-4, 5×)看 kernel 能否进一步逼近/反超 base。
# 统一采用参数量对齐 base 的低秩版本(kernel_p_full=False), 不再用 fullrank。
load_from = None
use_kernel = True
kernel_groups = None
kernel_norm = True
kernel_p_full = False   # 低秩: p=harmonic-mean(dim,out/G), 参数量对齐 base
use_fused_kernel = True
seed = 42
train_batch_size = 256
gradient_accumulation_steps = 1
# lr 1e-4 -> 5e-4 (5×, constant + warmup1000, 其余继承 stage1)
optimizer = dict(type='AdamW', lr=5e-4, weight_decay=0.03, eps=1e-10)
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_lowrank_lr5e4'
