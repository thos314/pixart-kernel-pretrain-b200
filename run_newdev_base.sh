#!/bin/bash
# 新设备 BASE 预训练: bs512×8卡×accum1 = 4096 global, ~50K steps(num_epochs160), lr1e-3, warmup4000, grad_ckpt关
# 运行前请看同目录 README_newdev.md, 并把下面 /xxx/ 占位 + stage1 config 里的 /xxx/ 都改成真实路径。
source /xxx/anaconda3/etc/profile.d/conda.sh   # ← 改成你的 conda/miniconda 安装路径
conda activate pixart
cd "$(dirname "$0")"                            # 代码根目录(脚本所在目录)
export PYTHONPATH=$PWD:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}     # 8 卡
# export NCCL_P2P_DISABLE=1                     # 仅当 NCCL 初始化报错时取消注释
# --- wandb (可选: 不用就删这两行 + 命令末尾 --report_to wandb) ---
export WANDB_API_KEY=xxx                        # ← 你的 wandb key
export WANDB_NAME=newdev_base_bs512_50k
torchrun --nproc_per_node=8 --master_port=29571 train_scripts/train.py \
  configs/pixart_config/PixArt_xl2_img256_in1k_base_bs512_50k.py \
  --work-dir /xxx/output_base_bs512_50k \
  --report_to wandb --tracker_project_name pixart_newdev
