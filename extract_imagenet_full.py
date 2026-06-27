"""
全量 ImageNet-1k -> PixArt InternalData 特征 (高效版)
优化:
  1) 训练 load_vae_feat=True 不读原图 => 不保存 PNG (省空间/文件)
  2) caption 仅 1000 类 => T5 只算 1000 次, 每图 symlink 指向类 npz (避免 ~2TB 爆炸)
  3) 4 卡分片 (--shard k --nshard N --gpu g) + VAE 批处理
用法:
  python extract_imagenet_full.py --mode t5class        # 先算 1000 类 T5 (需 1 GPU)
  CUDA_VISIBLE_DEVICES=4 python ... --mode vae --shard 0 --nshard 4   # 每卡一个 shard
  python extract_imagenet_full.py --mode merge          # 合并各 shard 的 data_info
"""
import warnings; warnings.filterwarnings("ignore")
import argparse, os, io, glob, json, sys
import numpy as np, torch
from PIL import Image
from torchvision import transforms as T
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers.models import AutoencoderKL
from diffusion.model.t5 import T5Embedder
sys.path.insert(0, '/data/zhaohanzhen/imagenet-1k')
from classes import IMAGENET2012_CLASSES
CLASS_NAMES = list(IMAGENET2012_CLASSES.values())

OUT = '/data/zhaohanzhen/pixart_in1k_full'
RES = 256
VAE_PATH = '/data/zhaohanzhen/pretrained_models/sd-vae-ft-ema'
T5_PATH = '/data/zhaohanzhen/pretrained_models/t5-v1_1-xxl'
VAE_DIR = os.path.join(OUT, 'InternData', f'img_vae_features_{RES}resolution', 'noflip')
T5_DIR = os.path.join(OUT, 'InternData', 'caption_feature_wmask')
T5CLS_DIR = os.path.join(OUT, 'InternData', 'caption_feature_wmask_classes')
PART_DIR = os.path.join(OUT, 'InternData', 'partition')
for d in (VAE_DIR, T5_DIR, T5CLS_DIR, PART_DIR):
    os.makedirs(d, exist_ok=True)


def prompt_of(label):
    return f"a photo of a {CLASS_NAMES[label].split(',')[0]}"


def mode_t5class():
    t5 = T5Embedder(device='cuda', dir_or_name=T5_PATH, local_cache=True,
                    model_max_length=120, torch_dtype=torch.bfloat16)
    for label in range(len(CLASS_NAMES)):
        out = os.path.join(T5CLS_DIR, f'class_{label:04d}.npz')
        if os.path.exists(out):
            continue
        with torch.no_grad():
            emb, mask = t5.get_text_embeddings([prompt_of(label)])
        np.savez_compressed(out, caption_feature=emb.float().cpu().numpy(),
                            attention_mask=mask.cpu().numpy())
        if label % 100 == 0:
            print(f'  t5 class {label}/1000', flush=True)
    print('t5class DONE', flush=True)


def mode_vae(shard, nshard, batch=64):
    transform = T.Compose([
        T.Lambda(lambda im: im.convert('RGB')),
        T.Resize(RES), T.CenterCrop(RES), T.ToTensor(), T.Normalize([.5], [.5]),
    ])
    vae = AutoencoderKL.from_pretrained(VAE_PATH).to('cuda').eval()
    files = sorted(glob.glob('/data/zhaohanzhen/imagenet-1k/data/train-*.parquet'))
    my_files = [(i, f) for i, f in enumerate(files) if i % nshard == shard]
    print(f'[shard {shard}/{nshard}] files: {len(my_files)}', flush=True)

    meta = []
    buf_x, buf_stem, buf_label = [], [], []

    def flush():
        if not buf_x:
            return
        x = torch.stack(buf_x).to('cuda')
        with torch.no_grad():
            post = vae.encode(x).latent_dist
            z = torch.cat([post.mean, post.std], dim=1).cpu().numpy()  # (B,8,32,32)
        for j, stem in enumerate(buf_stem):
            np.save(os.path.join(VAE_DIR, f'train_{stem}.npy'), z[j])
            link = os.path.join(T5_DIR, f'train_{stem}.npz')
            if not os.path.islink(link) and not os.path.exists(link):
                os.symlink(os.path.join('..', 'caption_feature_wmask_classes',
                                        f'class_{buf_label[j]:04d}.npz'), link)
        buf_x.clear(); buf_stem.clear(); buf_label.clear()

    cnt = 0
    for gfidx, f in my_files:
        pf = pq.ParquetFile(f)
        for bi, batch_tbl in enumerate(pf.iter_batches(batch_size=128)):
            for ri, r in enumerate(batch_tbl.to_pylist()):
                stem = f'{gfidx:05d}_{bi:04d}_{ri:03d}'
                npy = os.path.join(VAE_DIR, f'train_{stem}.npy')
                label = r['label']
                meta.append({'path': f'train/{stem}.png', 'ratio': 1.0,
                             'height': RES, 'width': RES, 'prompt': prompt_of(label)})
                if os.path.exists(npy):   # 断点续传
                    continue
                try:
                    img = Image.open(io.BytesIO(r['image']['bytes']))
                    buf_x.append(transform(img)); buf_stem.append(stem); buf_label.append(label)
                except Exception as e:
                    print('skip decode fail:', e, flush=True); meta.pop()
                    continue
                if len(buf_x) >= batch:
                    flush()
                cnt += 1
        print(f'[shard {shard}] file {gfidx} done, total {cnt}', flush=True)
    flush()
    with open(os.path.join(PART_DIR, f'data_info_shard{shard}.json'), 'w') as fp:
        json.dump(meta, fp)
    print(f'[shard {shard}] DONE: {len(meta)} samples', flush=True)


def mode_merge():
    shards = sorted(glob.glob(os.path.join(PART_DIR, 'data_info_shard*.json')))
    allmeta = []
    for s in shards:
        allmeta.extend(json.load(open(s)))
    with open(os.path.join(PART_DIR, 'data_info.json'), 'w') as fp:
        json.dump(allmeta, fp)
    print(f'merged {len(shards)} shards -> {len(allmeta)} samples', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['t5class', 'vae', 'merge'])
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=4)
    ap.add_argument('--batch', type=int, default=16)
    args = ap.parse_args()
    if args.mode == 't5class':
        mode_t5class()
    elif args.mode == 'vae':
        mode_vae(args.shard, args.nshard, batch=args.batch)
    else:
        mode_merge()
