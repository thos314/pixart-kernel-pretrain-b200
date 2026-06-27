_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 新设备(8卡/大显存) BASE 预训练 =====
# bs512/卡 × 8卡 × accum1 = 4096 global (= 4× 原 1024); num_epochs160 → ~49.9K steps (≈50K)
# lr 1e-3 (用户定, 原 1024-batch 用 5e-4, 大 batch 放大); warmup 4000; grad_ckpt 关(大显存换速度)
load_from = None                  # 从 scratch (对齐架构对比实验, 不用 DiT init)
use_kernel = False                # 标准线性层
seed = 42
train_batch_size = 512
gradient_accumulation_steps = 1
grad_checkpointing = False
auto_lr = None                    # 关 sqrt 自动缩放, lr 严格 = 1e-3
optimizer = dict(type='AdamW', lr=1e-3, weight_decay=0.03, eps=1e-10)
lr_schedule = 'constant'
lr_schedule_args = dict(num_warmup_steps=4000)
num_epochs = 160                  # 1281167/4096 ≈ 312 步/epoch × 160 ≈ 49920 步 ≈ 50K
work_dir = '/xxx/output_base_bs512_50k'   # ← 改成你的输出目录
