#!/bin/bash
# B200 (Blackwell / sm_100) 环境安装 —— 本地实测验证过的版本组合 (torch 2.11+cu128)。
# 用法: bash install_b200.sh [env名, 默认 pixart_b200]
# 前提: 已装 conda; 系统有 CUDA 12.8 toolkit(含 nvcc, 编译 CUDA 扩展用)。
set -e
ENV=${1:-pixart_b200}
CONDA_BASE=$(conda info --base)

echo "[1/8] 建环境 $ENV (python 3.10)"
conda create -n "$ENV" python=3.10 -y
PIP="$CONDA_BASE/envs/$ENV/bin/pip"

echo "[2/8] torch/torchvision cu128 (B200 sm_100)"
$PIP install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "[3/8] setuptools<81 (mmcv1.7.2 构建需 pkg_resources) + numpy<2 + ninja"
$PIP install "setuptools<81" wheel "numpy<2" ninja

echo "[4/8] mmcv 1.7.2 lite (只用 runner/Config, 不编译算子; --no-build-isolation 用上面的 setuptools)"
$PIP install mmcv==1.7.2 --no-build-isolation

echo "[5/8] huggingface_hub 固定 0.25.2 (diffusers0.27.2 需 cached_download, 新版已删)"
$PIP install "huggingface_hub==0.25.2"

echo "[6/8] xformers cu128 (匹配 torch 2.11)"
$PIP install xformers --index-url https://download.pytorch.org/whl/cu128

echo "[7/8] 其余依赖"
$PIP install diffusers==0.27.2 transformers==4.38.2 accelerate==0.25.0 \
  timm einops opencv-python sentencepiece ftfy beautifulsoup4 pyarrow pandas

echo "[8/8] 完成。验证:"
$CONDA_BASE/envs/$ENV/bin/python -c "import torch; print('torch', torch.__version__, '| sm_100(B200):', 'sm_100' in torch.cuda.get_arch_list())"
echo "下一步: 编译 CUDA 融合 kernel(见 README_newdev.md '编译 CUDA 扩展' 一节), 或直接训练(不编则自动回退纯PyTorch)。"
