_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== LR 搜索 BASELINE + 超大LR: 标准 PixArt, lr=5e-4 =====
# 目的: 验证"同 lr 下 baseline < kernel(train/val loss)"的相对趋势是否随 lr 增大持续存在。
# 已有 lr2e-5 / lr1e-4 两档 baseline; 这一组把 lr 拉到 5e-4 (与 kernel_lowrank_lr5e4 同),
# 与 kernel_lowrank_lr5e4 配对, 看在 5e-4 这档 baseline 是否仍优于/追平 kernel。
load_from = None
use_kernel = False      # 标准线性层 (与 baseline 完全一致)
seed = 42               # 同 seed
# batch 与 baseline 一致 (bs256×4×accum1 = 1024 global), 仅改 lr 以干净隔离学习率变量
train_batch_size = 256
gradient_accumulation_steps = 1
# lr 1e-4 -> 5e-4 (与 kernel_lowrank_lr5e4 同档, constant + warmup1000), 其余继承 stage1
optimizer = dict(type='AdamW', lr=5e-4, weight_decay=0.03, eps=1e-10)
work_dir = '/data/zhaohanzhen/pixart_cmp_baseline_lr5e4'
