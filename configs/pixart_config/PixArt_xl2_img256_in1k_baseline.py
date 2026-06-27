_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# ===== 对比实验 BASELINE: 标准 PixArt, 从零随机初始化 =====
load_from = None        # 从零 (不用 DiT init, 公平对比架构)
use_kernel = False      # 标准线性层
seed = 42
# 4 卡 × bs256 × 累积1 = 1024 global (4卡并行, 无需累积, ~2×快)
train_batch_size = 256
gradient_accumulation_steps = 1
work_dir = '/data/zhaohanzhen/pixart_cmp_baseline'
# 其余 (lr2e-5 constant / wd0.03 / bs256×4 / bf16 / 全量ImageNet) 继承自 stage1
