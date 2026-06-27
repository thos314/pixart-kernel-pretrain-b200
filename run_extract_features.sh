#!/bin/bash
# ImageNet-1k 特征提取(VAE latent + T5 类特征) -> 训练用的 InternData 特征。
# 跑完把 $OUT 填进三个训练 config 的 data_root(或 stage1 config 的 data_root)。
# 用前改下面 5 个变量。VAE/T5 可填本地路径, 也可填 HF id(自动下载): VAE=stabilityai/sd-vae-ft-ema  T5=DeepFloyd/t5-v1_1-xxl
set -e
source /xxx/anaconda3/etc/profile.d/conda.sh    # ← 你的 conda 路径
conda activate pixart
cd "$(dirname "$0")"
export PYTHONPATH=$PWD:$PYTHONPATH

IMAGENET=/xxx/imagenet-1k        # ← HF imagenet-1k 目录(含 data/train-*.parquet + classes.py)
OUT=/xxx/pixart_in1k_full        # ← 输出目录(填进 config 的 data_root)
VAE=/xxx/sd-vae-ft-ema           # ← VAE 权重(本地路径 或 HF id)
T5=/xxx/t5-v1_1-xxl              # ← T5 权重(本地路径 或 HF id)
NSHARD=${NSHARD:-8}              # VAE 提取用几张卡分片(默认 8)

echo "[1/3] T5 类特征 (1 GPU)"
CUDA_VISIBLE_DEVICES=0 python extract_imagenet_features.py --mode t5class \
  --imagenet_dir "$IMAGENET" --out_dir "$OUT" --t5 "$T5"

echo "[2/3] VAE 特征 ($NSHARD 卡分片并行)"
for k in $(seq 0 $((NSHARD-1))); do
  CUDA_VISIBLE_DEVICES=$k python extract_imagenet_features.py --mode vae --shard $k --nshard $NSHARD \
    --imagenet_dir "$IMAGENET" --out_dir "$OUT" --vae "$VAE" --batch 64 \
    > "${OUT}_extract_shard$k.log" 2>&1 &
done
wait

echo "[3/3] 合并 data_info"
python extract_imagenet_features.py --mode merge --out_dir "$OUT"
echo "完成 -> $OUT  (把它填进训练 config 的 data_root)"
