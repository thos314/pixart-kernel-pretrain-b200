_base_ = ['./PixArt_xl2_img256_SAM.py']
# ===== 二阶段(文图对齐): 从 base@lr5e-4 一阶段ckpt 继续, SA-1B 半量数据, lr cosine 5e-4→5e-5 =====
# 起点: 一阶段标准Linear baseline lr5e-4 训满10k(val0.23216)的 ckpt。
# 数据: SA-1B 640,583 张(=一阶段 1,281,167 的一半), 离线 VAE+T5 特征。GPU 4,5,6,7 四卡。

# ---- 起点 ckpt ----
load_from = '/data/zhaohanzhen/pixart_cmp_baseline_lr5e4/checkpoints/epoch_8_step_10016.pth'

# ---- 数据(覆盖 SAM 默认 data/SA1B 路径 → 本项目抽好的特征目录) ----
data_root = '/data/zhaohanzhen'
image_list_txt = [f'part{k}.txt' for k in range(32)]
data = dict(type='SAM', root='pixart_sa1b_stage2', image_list_txt=image_list_txt,
            transform='default_train', load_vae_feat=True)
image_size = 256

# ---- 精度: 必须 bf16 (fp16 下预训练权重/大lr 反向溢出 grad_norm=nan, 见一阶段教训) ----
mixed_precision = 'bf16'

# ---- batch: 256/卡 × accum1 × 4卡 = 1024 global (与一阶段同口径, baseline 256/卡可放下) ----
train_batch_size = 256
gradient_accumulation_steps = 1
num_workers = 10

# ---- 训练时长: 8 epoch 过 640k ≈ 5000 优化步 (与一阶段 8 epoch 同"过几遍"口径) ----
num_epochs = 8

# ---- lr: cosine 衰减到常数, base lr=5e-4, final_lr=0.1 → 末段恒定 5e-4×0.1=5e-5 ----
# auto_lr=None 关掉 SAM 基配里的 sqrt 自动缩放(否则 5e-4 会被放大到 1e-3), 严格保持 5e-4。
auto_lr = None
optimizer = dict(type='AdamW', lr=5e-4, weight_decay=3e-2, eps=1e-10)
lr_schedule = 'cosine_decay_to_constant'
lr_schedule_args = dict(num_warmup_steps=1000, final_lr=0.1)
gradient_clip = 0.01

# ---- 存档 / 日志 ----
save_model_steps = 2500
save_model_epochs = 1
log_interval = 20
work_dir = '/data/zhaohanzhen/pixart_stage2_base5e4_sa1b'
seed = 42
