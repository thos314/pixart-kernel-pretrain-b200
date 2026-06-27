_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 KERNEL-RESIDUAL (v3): 主导线性 + 非线性核残差, lr=1e-4 =====
# 架构: out = X·W0ᵀ + K(X,M)·W2 + bias
#   * 主导项 X·W0ᵀ: W0[out,in] 与 base nn.Linear 同形状/同初值 (kernelize 时拷贝 base 权重),
#     是层的主路径 —— 初期就等价 baseline;
#   * 非线性核残差 K(X,M)·W2: M[G,p,in] 与 W2[G,p,out/G] 是【两个独立参数】
#     (区别于 fullrank 里 M 兼任主权重的"一个参数"方案), K 为高斯+poly 混合核+LN, 不含任何线性;
#     W2 用小初值 (std 0.005) → 残差初值≈0, 训练初期 XW 主导, 核项作残差缓慢长出。
#   * residual_ratio: 每层额外参数 p·(G·in+out) ≈ ratio×(out·in)。
#     ratio=0.25 选定 → 全模型 610.9M → ~760M (+24%); 各层 p: 方层/fc2=17, kv=32, qkv=45, fc1=58
#     (ratio=0.2 时瓶颈 p=14 偏薄, 0.25 抬到 17 更稳; ratio=1.0 会 OOM, 已弃)。
# 目的: 检验"在保留满表达力的 baseline 主路径之上、叠加一个增参数非线性核残差"能否
#       在等样本/等 lr 下超过纯 baseline —— 与 fullrank(整层换成核)对比, 隔离"核作残差 vs 核替换"。
load_from = None
use_kernel = True
kernel_groups = None
kernel_norm = True
kernel_residual = True
kernel_residual_ratio = 0.25  # +24%参数, 瓶颈 p=17; 可在 [0.2, 0.5] 调 (≤0.5)
use_fused_kernel = True        # 中间 mix+LN 走已编译 CUDA 融合算子
seed = 42                      # 同 seed, 与 baseline_lr1e4 / kernel_fullrank_lr1e4 可比
# lr=1e-4 (constant + warmup1000), 对齐表现最好的两组对照
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.03, eps=1e-10)
# 全局 batch 严格 1024 (bs128×4卡×accum2); 实测 ratio1.0 bs128 峰值 28.4GB + EMA ≈ 36GB < 44GB
train_batch_size = 128
gradient_accumulation_steps = 2
work_dir = '/data/zhaohanzhen/pixart_cmp_kernel_residual_lr1e4'
