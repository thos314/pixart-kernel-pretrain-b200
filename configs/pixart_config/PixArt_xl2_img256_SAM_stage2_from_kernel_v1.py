_base_ = ['./PixArt_xl2_img256_SAM.py']
# ===== 二阶段(文图对齐): 从 kernel-v1(低秩)@lr5e-4 一阶段ckpt 继续; setting 与 base 二阶段逐项对齐 =====
# 起点: 一阶段 AlphaKernel v1 低秩(无门控) lr5e-4 训满10k(val0.23286)的 ckpt。
# 数据/batch/lr/epoch 与 PixArt_xl2_img256_SAM_stage2_from_base5e4.py 完全相同, 唯一差别 = 架构(kernel)。GPU 0-3。

# ---- 起点 ckpt (kernel 一阶段) ----
load_from = '/data/zhaohanzhen/pixart_cmp_kernel_lowrank_lr5e4/checkpoints/epoch_8_step_10016.pth'

# ---- 架构: AlphaKernel v1 低秩(与一阶段 kernel_lowrank_lr5e4 完全一致) ----
# train.py 先 kernelize 建 KernelLinear 再 load_from → 核参数(M/W2/gamma/...)正确加载。
use_kernel = True
kernel_groups = None        # 每层用 num_heads 分组
kernel_norm = True
kernel_p_full = False       # 低秩(参数对齐 base)
kernel_v2 = False           # v1: 无门控 LN(K)·W2
use_fused_kernel = True     # fused mix_ln CUDA 加速(v1 已对拍)

# ---- 数据(与 base 二阶段同一份 SA-1B 640,583 特征) ----
data_root = '/data/zhaohanzhen'
image_list_txt = [f'part{k}.txt' for k in range(32)]
data = dict(type='SAM', root='pixart_sa1b_stage2', image_list_txt=image_list_txt,
            transform='default_train', load_vae_feat=True)
image_size = 256

mixed_precision = 'bf16'
train_batch_size = 256
gradient_accumulation_steps = 1
num_workers = 10
num_epochs = 8

auto_lr = None
optimizer = dict(type='AdamW', lr=5e-4, weight_decay=3e-2, eps=1e-10)
lr_schedule = 'cosine_decay_to_constant'
lr_schedule_args = dict(num_warmup_steps=1000, final_lr=0.1)
gradient_clip = 0.01

save_model_steps = 2500
save_model_epochs = 1
log_interval = 20
work_dir = '/data/zhaohanzhen/pixart_stage2_kernel_v1_sa1b'
seed = 42
