_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 KERNEL: AlphaKernel 架构, 从零随机初始化 =====
load_from = None        # 从零 (与 baseline 一致)
use_kernel = True       # block 内 qkv/proj/cross/mlp → KernelLinear (带内部 LayerNorm)
kernel_groups = None    # None = 每层用 num_heads 分组
kernel_norm = True      # K 之后做 LayerNorm 再乘 W2 (方案A)
use_fused_kernel = True  # CUDA 上用 fused mix_ln 算子加速 (已验证 fp32 对齐 1e-5)
seed = 42               # 与 baseline 同 seed
# 4卡×256×累积1 = 1024 global (4卡并行, 峰值~43GB/卡)
train_batch_size = 256
gradient_accumulation_steps = 1
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel'
# 其余超参与 baseline 完全相同, 唯一变量 = 架构
