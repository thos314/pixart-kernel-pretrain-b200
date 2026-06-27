_base_ = ['../PixArt_xl2_internal.py']
# ============ 正式 Stage 1: ImageNet 像素依赖学习 (对齐 PixArt-α 论文 Table 4 / A.5) ============
data_root = '/xxx/pixart_in1k_full'   # ← 改成你的【离线VAE特征数据集】路径 (内含 InternData/partition/data_info.json)
image_list_json = ['data_info.json']

data = dict(type='InternalData', root='InternData', image_list_json=image_list_json,
            transform='default_train', load_vae_feat=True)
image_size = 256

# model setting
window_block_indexes = []
window_size = 0
use_rel_pos = False
model = 'PixArt_XL_2'
fp32_attention = True
mixed_precision = 'bf16'   # DiT 初始化 fp16 会 grad_norm=nan，必须 bf16
# 论文 Stage1 = 从 ImageNet 预训练 DiT 初始化（boost from ImageNet-pretrained model）
load_from = '/xxx/dit_xl2_256_to_pixart.pth'   # ← DiT-XL/2 初始化权重 (注: bs512_50k 实验 config 已设 load_from=None 从scratch, 用不到此项)
vae_pretrained = '/xxx/sd-vae-ft-ema'   # ← 改成你的【VAE 权重(sd-vae-ft-ema)】目录路径

# ===== 训练超参（论文值）=====
# AdamW, lr=2e-5 (constant), wd=0.03, 全局 batch=256*4=1024, 300K steps
auto_lr = None             # 关闭 sqrt 自动缩放, 让 lr 严格 = 2e-5 (论文值)
optimizer = dict(type='AdamW', lr=2e-5, weight_decay=0.03, eps=1e-10)
lr_schedule = 'constant'   # 论文: constant lr
lr_schedule_args = dict(num_warmup_steps=1000)   # warmup 保留(扛 DiT-init 初期大 grad)

train_batch_size = 256     # 每卡 256 × 4 卡 = 1024 全局 (= 论文 128×8)
gradient_accumulation_steps = 1
grad_checkpointing = True
gradient_clip = 0.01

# 10K 优化步对比实验: 1.28M/1024 ≈ 1251 优化步/epoch → 8 epoch ≈ 10K 优化步
num_epochs = 8

num_workers = 8
eval_sampling_steps = 250
log_interval = 50
eval_loss_interval = 500   # 每 500 步在固定 batch 上评 fp32 val_loss (架构对比可比曲线)
eval_loss_bs = 32
save_model_epochs = 10000   # 不按 epoch 存
save_model_steps = 20000    # 每 20K 步存一次 (300K 全程约 15 个 ckpt)
work_dir = '/xxx/output_stage1'   # ← (默认输出目录, 会被各实验 config 自己的 work_dir 覆盖)
seed = 43
