_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== KERNEL-v2 门控核 + lr=1e-4 : v2@5e-4 若 NaN 的回退组(用户授权 2026-06-20) =====
# 架构/数据/batch 与 v2@5e-4 完全一致, 仅 lr 5e-4→1e-4 (更稳, 且 1e-4 上有 base@1e-4=0.23466 对照)。
load_from = None
use_kernel = True
kernel_groups = None
kernel_norm = True
kernel_p_full = False       # 低秩参数对齐 base
kernel_v2 = True            # 门控核 v2
use_fused_kernel = True     # v2 fused CUDA 已支持门控 → 用 fused
seed = 42
train_batch_size = 256
gradient_accumulation_steps = 1   # bs256×accum1×4卡 = 1024 global (与 base/v1 同 batching)
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.03, eps=1e-10)
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_v2_lr1e4'
