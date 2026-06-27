_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 BASELINE + 大LR: 标准 PixArt, lr=1e-4 =====
# 目的: 排除"大 lr 对谁都更好"的混淆。kernel_fullrank 在 lr1e-4 下追平/反超 baseline(lr2e-5),
# 但那既换了架构又换了 lr。这一组保持 baseline 架构, 仅把 lr 2e-5 -> 1e-4 (与 kernel_lr1e4 同),
# 看 baseline 自己在大 lr 下表现:
#   - 若 baseline_lr1e4 也大幅提升甚至超过 kernel_lr1e4 → 增益是 lr 普适, 非 kernel 专属;
#   - 若 baseline_lr1e4 提升有限 / 仍不及 kernel_lr1e4 → kernel 对大 lr 的获益是架构相关的。
load_from = None
use_kernel = False      # 标准线性层 (与 baseline 完全一致)
seed = 42               # 同 seed
# batch 与 baseline 一致 (bs256×4×accum1 = 1024 global), 仅改 lr 以干净隔离学习率变量
train_batch_size = 256
gradient_accumulation_steps = 1
# lr 2e-5 -> 1e-4 (5×, constant + warmup1000, 与 kernel_fullrank_lr1e4 同), 其余继承 stage1
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.03, eps=1e-10)
work_dir = '/data/zhaohanzhen/pixart_cmp_baseline_lr1e4'
