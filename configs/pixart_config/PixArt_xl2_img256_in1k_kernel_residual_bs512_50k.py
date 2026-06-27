_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 新设备(8卡/大显存) KERNEL-RESIDUAL(主路径 X·W0ᵀ + 非线性核残差 K(X,M)·W2, +24%参数) 预训练 =====
# bs512×8×accum1 = 4096 global; num_epochs160 → ~49.9K steps; lr1e-3; warmup4000; grad_ckpt关
# ⚠️ 三者中显存压力最大: +24%参数 + 关grad_ckpt + bs512。原设备(46G)用 bs128×accum2+grad_ckpt 才放下。
#    新设备 180G 大概率可行; 若 OOM, 优先级: ①开 grad_checkpointing=True ②bs降到 256 + accum2(保 global 不变需 ×8=... 注意补偿)
load_from = None
use_kernel = True
kernel_groups = None
kernel_norm = True
kernel_residual = True
kernel_residual_ratio = 0.25      # +24%参数, 瓶颈 p=17 (可在 [0.2,0.5] 调)
use_fused_kernel = True
seed = 42
train_batch_size = 512
gradient_accumulation_steps = 1
grad_checkpointing = False
auto_lr = None
optimizer = dict(type='AdamW', lr=1e-3, weight_decay=0.03, eps=1e-10)
lr_schedule = 'constant'
lr_schedule_args = dict(num_warmup_steps=4000)
num_epochs = 160
work_dir = '/xxx/output_kernel_residual_bs512_50k'   # ← 改成你的输出目录
