_base_ = ['./PixArt_xl2_img256_in1k_stage1.py']
# 仅用于自检: 复用已提取的 2000 条数据, 验证 bs=256/卡 显存是否够 + lr 是否严格 2e-5
data_root = '/data/zhaohanzhen/pixart_in1k'
num_epochs = 1
save_model_epochs = 100000
save_model_steps = 100000
work_dir = '/data/zhaohanzhen/pixart_stage1_oomtest'
