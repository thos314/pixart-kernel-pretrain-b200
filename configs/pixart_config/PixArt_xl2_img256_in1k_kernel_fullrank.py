_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 KERNEL-FULLRANK: 补掉有效秩瓶颈的 AlphaKernel, 从零随机初始化 =====
# 唯一相对 kernel run 的改动: p = out/G (而非调和平均) => M[G,p,in] 与 base W0[out,in]
# 参数量逐位相等, G·p = out_features 满秩 (1152); W2[G,p,out/G] 成为唯一多出参数 (每层 +out/G·out ≈ +6.25%)。
# 目的: 验证 kernel loss 偏高是否由有效秩瓶颈造成。
load_from = None        # 从零 (与 baseline / kernel 一致)
use_kernel = True       # block 内 qkv/proj/cross/mlp → KernelLinear
kernel_groups = None    # None = 每层用 num_heads 分组 (与 kernel run 一致)
kernel_norm = True      # K 之后做 LayerNorm 再乘 W2 (方案A, 与 kernel run 一致)
kernel_p_full = True    # << 唯一变量: p = out/G 满秩, 补掉 rank 瓶颈
use_fused_kernel = True  # CUDA fused mix_ln 加速 (前向 1e-5 / 反向 fp32 地板, 均已对拍)
seed = 42               # 与 baseline / kernel 同 seed
# 4卡×128×累积2 = 1024 global (与 baseline/kernel 全局 batch 严格一致;
# p=72>68 + W2 增大使 bs256 OOM, 故 bs 减半、accum 加倍, 数学等价、显存减半)
train_batch_size = 128
gradient_accumulation_steps = 2
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_fullrank'
# 其余超参与 baseline / kernel 完全相同
