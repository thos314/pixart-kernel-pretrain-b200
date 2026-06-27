_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 新设备(8卡/大显存) KERNEL-LOWRANK(保参数量,低秩 AlphaKernel) 预训练 =====
# bs512×8×accum1 = 4096 global; num_epochs160 → ~49.9K steps; lr1e-3; warmup4000; grad_ckpt关
load_from = None
use_kernel = True
kernel_groups = None
kernel_norm = True
kernel_p_full = False             # 低秩: p=harmonic-mean(dim,out/G), 参数量对齐 base
use_fused_kernel = True           # 中间 mix+LN 走编译好的 CUDA 融合算子
seed = 42
train_batch_size = 512
gradient_accumulation_steps = 1
grad_checkpointing = False
auto_lr = None
optimizer = dict(type='AdamW', lr=1e-3, weight_decay=0.03, eps=1e-10)
lr_schedule = 'constant'
lr_schedule_args = dict(num_warmup_steps=4000)
num_epochs = 160
work_dir = '/xxx/output_kernel_lowrank_bs512_50k'   # ← 改成你的输出目录
