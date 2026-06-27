"""
ImageNet-1k -> PixArt InternalData 格式 离线特征提取（smoke test 用小子集）
产出目录结构（与 diffusion/data/datasets/InternalData.py 完全对齐）:
  {out}/InternImgs/train/{stem}.png                                  原图
  {out}/InternData/partition/data_info.json                          样本清单
  {out}/InternData/caption_feature_wmask/train_{stem}.npz            T5特征 (caption_feature 1xTx4096, attention_mask 1xT)
  {out}/InternData/img_vae_features_256resolution/noflip/train_{stem}.npy   VAE latent [mean,std] (8,32,32)
"""
import os, io, glob, json, argparse, sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers.models import AutoencoderKL
from diffusion.model.t5 import T5Embedder

# ImageNet label(int 0..999) -> class name
sys.path.insert(0, '/data/zhaohanzhen/imagenet-1k')
from classes import IMAGENET2012_CLASSES
CLASS_NAMES = list(IMAGENET2012_CLASSES.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--out', default='/data/zhaohanzhen/pixart_in1k')
    ap.add_argument('--vae', default='/data/zhaohanzhen/pretrained_models/sd-vae-ft-ema')
    ap.add_argument('--t5', default='/data/zhaohanzhen/pretrained_models/t5-v1_1-xxl')
    ap.add_argument('--res', type=int, default=256)
    args = ap.parse_args()

    img_dir = os.path.join(args.out, 'InternImgs', 'train')
    vae_dir = os.path.join(args.out, 'InternData', f'img_vae_features_{args.res}resolution', 'noflip')
    t5_dir = os.path.join(args.out, 'InternData', 'caption_feature_wmask')
    part_dir = os.path.join(args.out, 'InternData', 'partition')
    for d in (img_dir, vae_dir, t5_dir, part_dir):
        os.makedirs(d, exist_ok=True)

    device = 'cuda'
    transform = T.Compose([
        T.Lambda(lambda im: im.convert('RGB')),
        T.Resize(args.res), T.CenterCrop(args.res),
        T.ToTensor(), T.Normalize([.5], [.5]),
    ])
    print('loading VAE ...', flush=True)
    vae = AutoencoderKL.from_pretrained(args.vae).to(device).eval()
    print('loading T5 (t5-v1_1-xxl, bf16) ...', flush=True)
    t5 = T5Embedder(device=device, dir_or_name=args.t5, local_cache=True,
                    model_max_length=120, torch_dtype=torch.bfloat16)

    files = sorted(glob.glob('/data/zhaohanzhen/imagenet-1k/data/train-*.parquet'))
    assert files, 'no train parquet found'
    meta, cnt = [], 0
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if cnt >= args.n:
                    break
                cls = CLASS_NAMES[r['label']].split(',')[0]
                prompt = f'a photo of a {cls}'
                stem = f'img_{cnt:07d}'
                try:
                    img = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
                except Exception as e:
                    print('decode fail, skip:', e, flush=True); continue
                img.save(os.path.join(img_dir, f'{stem}.png'))
                # VAE latent
                x = transform(img).to(device)[None]
                with torch.no_grad():
                    post = vae.encode(x).latent_dist
                    z = torch.cat([post.mean, post.std], dim=1).detach().cpu().numpy().squeeze()
                np.save(os.path.join(vae_dir, f'train_{stem}.npy'), z)
                # T5 feature
                with torch.no_grad():
                    emb, mask = t5.get_text_embeddings([prompt])
                np.savez_compressed(os.path.join(t5_dir, f'train_{stem}.npz'),
                                    caption_feature=emb.float().cpu().numpy(),
                                    attention_mask=mask.cpu().numpy())
                meta.append({'path': f'train/{stem}.png', 'ratio': 1.0,
                             'height': args.res, 'width': args.res, 'prompt': prompt})
                cnt += 1
            if cnt >= args.n:
                break
        print(f'  processed {cnt}/{args.n}', flush=True)
        if cnt >= args.n:
            break

    with open(os.path.join(part_dir, 'data_info.json'), 'w') as fp:
        json.dump(meta, fp)
    print(f'DONE: {cnt} samples -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
