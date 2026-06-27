_base_ = ['../PixArt_xl2_internal.py']
data_root = '/data/zhaohanzhen/pixart_in1k'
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
mixed_precision = 'bf16'   # DiT 预训练权重在 fp16 下反向会溢出(grad_norm=nan)，bf16 指数范围同 fp32 更稳
# 用 DiT-XL/2-256 转换来的权重初始化（backbone 继承自 ImageNet 类条件 DiT）
load_from = '/data/zhaohanzhen/pretrained_models/DiT/dit_xl2_256_to_pixart.pth'
vae_pretrained = '/data/zhaohanzhen/pretrained_models/sd-vae-ft-ema'

# training setting (smoke: 验证 DiT 初始化能正常加载并训练)
num_workers = 4
train_batch_size = 32
num_epochs = 2
gradient_accumulation_steps = 1
grad_checkpointing = True
gradient_clip = 0.01
optimizer = dict(type='AdamW', lr=2e-5, weight_decay=3e-2, eps=1e-10)
lr_schedule_args = dict(num_warmup_steps=100)

eval_sampling_steps = 200
log_interval = 5
save_model_epochs = 100
save_model_steps = 100000
work_dir = '/data/zhaohanzhen/pixart_ditinit_exp'
