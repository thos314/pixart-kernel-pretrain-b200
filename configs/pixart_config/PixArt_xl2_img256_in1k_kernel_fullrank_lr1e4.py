_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 KERNEL-FULLRANK + 大LR: 满秩 AlphaKernel, lr=1e-4 =====
# 思路转向: 满秩(M[G,p,in] 对齐 base W0, 无低秩损耗)+ 5× 大 lr,
# 检验 kernel 的高 loss 是否主要是"优化不足"(核映射+均匀核初始化更难优化),
# 而非容量问题 —— 若大 lr 能把 fullrank loss 压到 base 附近, 则印证优化假设。
load_from = None
use_kernel = True
kernel_groups = None
kernel_norm = True
kernel_p_full = True    # 满秩: p = out/G, M 对齐 W0, 无低秩损耗 (与 fullrank 一致)
use_fused_kernel = True
seed = 42               # 同 seed
# lr 2e-5 -> 1e-4 (5×, constant + warmup), 其余不变
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.03, eps=1e-10)
# 全局 batch 仍严格 1024 (bs128×4×accum2; bs256 会 OOM)
train_batch_size = 128
gradient_accumulation_steps = 2
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_fullrank_lr1e4'
