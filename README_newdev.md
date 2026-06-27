# PixArt-α 预训练对比实验（base vs kernel）— 运行指南

从头预训练 3 个对比模型，训练设置**完全一致、仅架构不同**：

| 实验 | 启动脚本 | 架构 |
|---|---|---|
| base | `run_newdev_base.sh` | 标准 PixArt-XL/2（线性层） |
| kernel_lowrank | `run_newdev_kernel_lowrank.sh` | AlphaKernel 低秩（参数量对齐 base） |
| kernel_residual | `run_newdev_kernel_residual.sh` | 主路径 + 非线性核残差（+24% 参数） |

**训练设置**：PixArt-XL/2，256×256，bf16；global batch = 512/卡 × 8卡 = 4096；~50K steps（num_epochs=160）；AdamW lr 1e-3，constant + warmup 4000，wd 0.03；grad checkpointing 关；从 scratch（不需要 DiT init）。

按顺序做这 4 步即可。

---

## 第 1 步 · 装环境

按 GPU 选其一：

**A. 老一些的卡（≤Hopper，CUDA 11.8 驱动）**
```bash
conda env create -f environment.yml      # 装不上就用 environment_nobuild.yml
conda activate pixart
```
绑定 torch2.1.1+cu118 / mmcv-full1.7.2 / xformers0.0.23+cu118。

**B. B200 / Blackwell（sm_100，必须 CUDA 12.8+）** —— 本地实测验证过的栈
```bash
bash install_b200.sh                      # 建 pixart_b200 环境, torch 2.11+cu128(原生sm_100)
conda activate pixart_b200
```
> 关键版本差异（cu118→cu128）：torch 2.11+cu128 / **mmcv 1.7.2 lite**（先装 setuptools<81 再 `--no-build-isolation`）/ **huggingface_hub 0.25.2**（diffusers0.27.2 要 cached_download）/ xformers 0.0.35。脚本已处理好顺序，直接跑即可。需系统装 CUDA 12.8 toolkit（含 nvcc）。

### 编译 CUDA 融合 kernel（kernel 实验加速，可选但推荐）
kernel 模型的中间 mix+LN 段可走自带的 fused CUDA 算子加速（~1.2–1.5×）。**不编译也能跑**（自动回退纯 PyTorch，结果一致，只是慢些）。要加速就在装好环境后编译一次：
```bash
cd kernel_ext
# B200(sm_100):  其它卡改 ARCH —— 8.9=Ada/L40S, 9.0=Hopper/H100, 10.0=Blackwell/B200
TORCH_CUDA_ARCH_LIST="10.0" CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES="" \
    python setup.py build_ext --inplace
cd ..
```
编出 `kernel_ext/alpha_kernel_ext*.so`，训练时 `kernel_layers.py` 自动加载（路径可用 env `ALPHA_KERNEL_EXT_DIR` 覆盖）。
> 注：`kernel_residual` / `kernel_lowrank` 的 config 里 `use_fused_kernel=True`；编了就用 fused，没编就回退 PyTorch，都不影响正确性。

## 第 2 步 · 提取特征
训练读的是**预提取好的 VAE + T5 特征**（不会在训练时做、也不会自动下载 VAE）。先准备：

**(a) ImageNet-1k**：HF 格式，含 `data/train-*.parquet`（行含 image+label）和 `classes.py`。

**(b) VAE 权重 + T5 权重** —— 从 HuggingFace 下载，两种方式任选：

方式一：先下载到本地（推荐，可断点续传）
```bash
# 国内加速(可选): export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download stabilityai/sd-vae-ft-ema --local-dir /your/path/sd-vae-ft-ema   # VAE, ~330MB
huggingface-cli download DeepFloyd/t5-v1_1-xxl     --local-dir /your/path/t5-v1_1-xxl     # T5, ~9GB(bf16)
```
然后把这两个本地路径填进下面 `run_extract_features.sh` 的 `VAE` / `T5`。

方式二：不下载，直接在 `run_extract_features.sh` 里把 `VAE`/`T5` 写成 HF id（`stabilityai/sd-vae-ft-ema` / `DeepFloyd/t5-v1_1-xxl`），脚本首次运行时自动下载。

> 注：`DeepFloyd/t5-v1_1-xxl` 是 gated 仓库，需先 `huggingface-cli login` 并在其页面同意 license；不想登录可改用 PixArt 官方打包版 `python tools/download.py`（从 `PixArt-alpha/PixArt-alpha` 下 vae+t5）。

改 `run_extract_features.sh` 顶部 5 个变量（`IMAGENET / OUT / VAE / T5 / NSHARD`），然后：
```bash
bash run_extract_features.sh
```
会自动跑：T5 类特征 → VAE 特征（默认 8 卡分片）→ merge，结果输出到 `OUT`。

> ⚠️ 脚本默认读 HF imagenet-1k 的 parquet 格式；若你的 ImageNet 是 ImageFolder/JPEG 等，需改 `extract_imagenet_features.py` 里 `mode_vae` 的读取部分。

## 第 3 步 · 填路径（把所有 `/xxx/` 改成真实路径）
| 文件 | 要填的项 |
|---|---|
| `configs/pixart_config/PixArt_xl2_img256_in1k_stage1.py` | `data_root`（= 第 2 步的 `OUT`）、`vae_pretrained` |
| 三个 `*_bs512_50k.py` | `work_dir`（各实验输出目录） |
| 三个 `run_newdev_*.sh` | conda 安装路径、`WANDB_API_KEY`、`--work-dir` |

## 第 4 步 · 训练（8 卡，逐个跑）
```bash
bash run_newdev_base.sh
bash run_newdev_kernel_lowrank.sh
bash run_newdev_kernel_residual.sh
```
输出在各自 `work_dir`：`checkpoints/`（每 20K 步存）、`train_log.log`；wandb project = `pixart_newdev`。

---

## 备注
- **residual 显存最大**（+24% 参数 + 关 grad_ckpt + bs512）；若 OOM，把它 config 里 `grad_checkpointing` 改回 `True`。
- **不用 wandb**：删 run sh 里 `WANDB_*` 两行 + 命令末尾 `--report_to wandb`。
- **NCCL 初始化报错**：取消 run sh 里 `# export NCCL_P2P_DISABLE=1` 的注释。
- 改卡数（如 4 卡）：`GPUS=0,1,2,3 bash run_newdev_base.sh`，但会改变 global batch，需相应调 lr / num_epochs。

---

## Codebase 来源

本仓库基于 **PixArt-α** 官方代码库二次开发：https://github.com/PixArt-alpha/PixArt-alpha
在其之上新增了 AlphaKernel 架构实现，以及本预训练对比实验（base / kernel_lowrank / kernel_residual）的配置、训练脚本、特征提取脚本与本说明。原始代码版权归 PixArt-α 作者所有。
