#!/bin/bash
# 新设备 KERNEL-RESIDUAL(主路径 X·W0ᵀ + 非线性核残差·+24%参数) 预训练: bs512×8×accum1 = 4096 global, ~50K steps, lr1e-3, warmup4000, grad_ckpt关
# ⚠️ 三者中显存最大(+24%参数+关grad_ckpt+bs512)。若 OOM: 把对应 config 里 grad_checkpointing 改回 True。
# 运行前请看同目录 README_newdev.md, 把 /xxx/ 占位都改成真实路径。
source /xxx/anaconda3/etc/profile.d/conda.sh   # ← 改成你的 conda/miniconda 安装路径
conda activate pixart
cd "$(dirname "$0")"
export PYTHONPATH=$PWD:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}     # 8 卡
# export NCCL_P2P_DISABLE=1
export WANDB_API_KEY=xxx                        # ← 你的 wandb key (可选)
export WANDB_NAME=newdev_kernel_residual_bs512_50k
torchrun --nproc_per_node=8 --master_port=29573 train_scripts/train.py \
  configs/pixart_config/PixArt_xl2_img256_in1k_kernel_residual_bs512_50k.py \
  --work-dir /xxx/output_kernel_residual_bs512_50k \
  --report_to wandb --tracker_project_name pixart_newdev
