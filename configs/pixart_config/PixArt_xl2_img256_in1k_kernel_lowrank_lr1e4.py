_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 KERNEL-LOWRANK + 大LR: 低秩 AlphaKernel(参数对齐base), lr=1e-4 =====
# 目的: 排除"满秩多出的参数量"对 kernel_fullrank_lr1e4 领先的贡献。
# kernel_fullrank_lr1e4 用满秩 p=out/G(参数比 base 多 ~6.25%)且 lr1e-4, 当前反超 baseline。
# 这一组保持低秩 p=harmonic-mean(M+W2 参数量 ≈ base W0, 与早期 kernel_lr2e-5 一致),
# 仅把 lr 2e-5 -> 1e-4:
#   - 若 lowrank_lr1e4 也追平/接近 fullrank_lr1e4 → 领先主要来自 lr, 满秩额外参数非必要;
#   - 若明显不及 fullrank_lr1e4 → 满秩多出的参数(无低秩损耗)确有贡献。
load_from = None
use_kernel = True
kernel_groups = None
kernel_norm = True
kernel_p_full = False   # 低秩: p=harmonic-mean(dim,out/G), 参数量对齐 base (排除参数增加变量)
use_fused_kernel = True # 与其余 kernel 跑一致(fp32 已对齐)
seed = 42               # 同 seed
# batch 与早期 kernel_lr2e-5 一致(bs256×4×accum1=1024 global, 低秩省显存可放下 256), 仅改 lr
train_batch_size = 256
gradient_accumulation_steps = 1
# lr 2e-5 -> 1e-4 (5×, constant + warmup1000, 与 fullrank_lr1e4 同), 其余继承 stage1
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.03, eps=1e-10)
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_lowrank_lr1e4'
