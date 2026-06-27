"""
DiT-XL/2-256 (facebookresearch 原版 .pt) -> PixArt_XL_2 初始化权重
策略（对应论文 "boost from ImageNet-pretrained model" + cross-attn zero-init）:
  - 按 (key名, shape) 求交集，迁移共享 backbone: x_embedder / t_embedder / blocks.*.attn / blocks.*.mlp / final_layer.linear
  - PixArt 独有层(adaLN-single 的 t_block + scale_shift_table、文本 y_embedder、cross_attn) 不迁移,
    保持 PixArt 自身的 initialize_weights() 初始化(其中 cross_attn.proj 已被 zero-init = 恒等映射)
  - DiT 独有层(每块 adaLN_modulation、class y_embedder.embedding_table、final adaLN) 丢弃
产出 {'state_dict': matched} 格式, 供 train.py 的 config.load_from + load_checkpoint(strict=False) 使用。
"""
import warnings; warnings.filterwarnings("ignore")
import argparse, os, sys, re
from collections import Counter
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusion.model.nets.PixArt import PixArt_XL_2


def fold(k):
    return re.sub(r'\.\d+\.', '.N.', k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dit', default='/data/zhaohanzhen/pretrained_models/DiT/DiT-XL-2-256x256.pt')
    ap.add_argument('--out', default='/data/zhaohanzhen/pretrained_models/DiT/dit_xl2_256_to_pixart.pth')
    args = ap.parse_args()

    print('load DiT ckpt ...', flush=True)
    dit = torch.load(args.dit, map_location='cpu')
    for wrap in ('ema', 'model', 'state_dict'):   # 兼容可能的外层包装
        if isinstance(dit, dict) and wrap in dit and isinstance(dit[wrap], dict):
            print(f'  unwrap "{wrap}"')
            dit = dit[wrap]
    dit = {k: v for k, v in dit.items() if torch.is_tensor(v)}
    print('DiT tensors:', len(dit))

    print('build PixArt_XL_2 ...', flush=True)
    m = PixArt_XL_2()
    psd = m.state_dict()
    print('fresh cross_attn.proj.weight abs-sum (应=0):',
          m.state_dict()['blocks.0.cross_attn.proj.weight'].abs().sum().item())

    matched, shape_mismatch, pixart_only = {}, [], []
    for k, v in psd.items():
        if k in dit and tuple(dit[k].shape) == tuple(v.shape):
            matched[k] = dit[k].clone()
        elif k in dit:
            shape_mismatch.append((k, tuple(v.shape), tuple(dit[k].shape)))
        else:
            pixart_only.append(k)
    dit_only = [k for k in dit if k not in psd]

    print('\n== 迁移成功 (PixArt<-DiT 同名同形状) ==')
    for g, c in Counter(fold(k) for k in matched).items():
        print(f'  [{c:3d}] {g}')
    print('\n== PixArt 独有/保持新初始化 (将成为 missing) ==')
    for g, c in Counter(fold(k) for k in pixart_only).items():
        print(f'  [{c:3d}] {g}')
    print('\n== DiT 独有/丢弃 (unexpected) ==')
    for g, c in Counter(fold(k) for k in dit_only).items():
        print(f'  [{c:3d}] {g}')
    if shape_mismatch:
        print('\n== 同名但形状不符(未迁移) ==')
        for k, a, b in shape_mismatch[:30]:
            print(f'  {k}: pixart{a} vs dit{b}')

    mp = sum(matched[k].numel() for k in matched) / 1e6
    tp = sum(v.numel() for v in psd.values()) / 1e6
    print(f'\n迁移张量: {len(matched)}/{len(psd)} ({100*len(matched)/len(psd):.1f}%) | '
          f'迁移参数: {mp:.1f}M/{tp:.1f}M ({100*mp/tp:.1f}%)')

    torch.save({'state_dict': matched}, args.out)
    print('saved ->', args.out)

    # 验证: strict=False 加载
    m2 = PixArt_XL_2()
    miss, unexp = m2.load_state_dict(matched, strict=False)
    print(f'\n[验证] load_state_dict(strict=False): missing={len(miss)}, unexpected={len(unexp)}')
    print('[验证] cross_attn.proj 加载后仍为0:',
          m2.state_dict()['blocks.0.cross_attn.proj.weight'].abs().sum().item() == 0)
    kk = 'blocks.0.attn.qkv.weight'
    print(f'[验证] {kk} 等于 DiT 权重:',
          torch.equal(m2.state_dict()[kk], dit[kk]) if kk in dit else 'NA')


if __name__ == '__main__':
    main()
