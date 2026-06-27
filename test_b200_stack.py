"""B200/cu128 依赖栈本地验证: import链 + build 3个模型 + CPU小前向(kernel走PyTorch回退)。
照搬 train.py 的构建方式。不需要GPU(本地L40S被占), 只验证装得通/跑得起来。"""
import sys
sys.path.insert(0, '/home/zhaohanzhen/PixArt-alpha')
import torch
print(f'[torch] {torch.__version__} | cuda {torch.version.cuda} | sm_100(B200)支持: {"sm_100" in torch.cuda.get_arch_list()}')

from mmcv import Config           # lite mmcv
from mmcv.runner import set_random_seed  # noqa  验证 mmcv.runner(训练用)可导入
import diffusers                  # noqa
from diffusion.model.builder import build_model
from diffusion import IDDPM       # noqa
from diffusion.utils.optimizer import build_optimizer       # noqa  (用 mmcv.runner)
from diffusion.utils.lr_scheduler import build_lr_scheduler  # noqa
print('[import] mmcv.runner / diffusers / diffusion.* 全部导入成功')

for name in ['base', 'kernel_lowrank', 'kernel_residual']:
    cfg = Config.fromfile(f'configs/pixart_config/PixArt_xl2_img256_in1k_{name}_bs512_50k.py')
    import os
    cfg.work_dir = f'/tmp/b200test_{name}'; os.makedirs(cfg.work_dir, exist_ok=True)  # 占位路径换真实临时目录
    latent = int(cfg.image_size) // 8
    pred_sigma = getattr(cfg, 'pred_sigma', True)
    learn_sigma = getattr(cfg, 'learn_sigma', True) and pred_sigma
    mk = {"window_block_indexes": cfg.window_block_indexes, "window_size": cfg.window_size,
          "use_rel_pos": cfg.use_rel_pos, "lewei_scale": cfg.lewei_scale, 'config': cfg,
          'model_max_length': cfg.model_max_length}
    model = build_model(cfg.model, cfg.grad_checkpointing, cfg.get('fp32_attention', False),
                        input_size=latent, learn_sigma=learn_sigma, pred_sigma=pred_sigma, **mk).train()
    if cfg.get('use_kernel', False):
        from diffusion.model.nets.kernel_layers import kernelize_pixart
        kernelize_pixart(model, groups=cfg.get('kernel_groups', None), norm=cfg.get('kernel_norm', True),
                         use_fused=cfg.get('use_fused_kernel', False), p_full=cfg.get('kernel_p_full', False),
                         v2=cfg.get('kernel_v2', False), residual=cfg.get('kernel_residual', False),
                         residual_ratio=cfg.get('kernel_residual_ratio', 1.0), verbose=False)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    # CPU 小前向(1样本, kernel无.so会走PyTorch回退)
    fwd = 'skip'
    try:
        model = model.float().eval()
        x = torch.randn(1, 4, latent, latent)
        t = torch.tensor([10])
        y = torch.randn(1, 1, cfg.model_max_length, 1152)
        mask = torch.ones(1, cfg.model_max_length, dtype=torch.long)
        with torch.no_grad():
            out = model(x, t, y, mask=mask, data_info={'img_hw': torch.tensor([[cfg.image_size, cfg.image_size]]), 'aspect_ratio': torch.tensor([[1.0]])})
        fwd = f'OK out={tuple(out.shape)}'
    except Exception as e:
        fwd = f'前向失败(非阻塞): {str(e)[:70]}'
    print(f'✓ {name:16s} build成功 {n:6.1f}M参数 use_kernel={cfg.get("use_kernel", False)} | CPU前向: {fwd}')

print('=== 结论: cu128 栈 import+build 通过 ===')
