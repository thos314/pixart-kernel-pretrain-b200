"""
ImageNet-1k -> PixArt InternalData 特征提取 (交付版, 路径全参数化)。
训练 load_vae_feat=True 需要的预提取特征就由本脚本产生。

输入要求:
  --imagenet_dir : HF imagenet-1k 格式目录, 内含 data/train-*.parquet (每行: image(bytes)+label) 和 classes.py(IMAGENET2012_CLASSES)
                   (若你的 ImageNet 是 ImageFolder/JPEG 等其它格式, 需改 mode_vae 里的读取部分)
输出 (即训练 config 的 data_root):
  <out_dir>/InternData/
    img_vae_features_256resolution/noflip/*.npy   (VAE latent)
    caption_feature_wmask_classes/class_*.npz     (1000 类 T5 特征)
    caption_feature_wmask/*.npz                   (每图 symlink 指向其类的 npz)
    partition/data_info.json                      (索引)
权重: --vae / --t5 可填【本地路径】或【HF hub id】(from_pretrained 会自动下载):
  VAE: stabilityai/sd-vae-ft-ema    T5: DeepFloyd/t5-v1_1-xxl

3 步用法 (单卡示例; 多卡分片见 run_extract_features.sh):
  python extract_imagenet_features.py --mode t5class --imagenet_dir X --out_dir Y --t5 T
  CUDA_VISIBLE_DEVICES=0 python extract_imagenet_features.py --mode vae --shard 0 --nshard 8 --imagenet_dir X --out_dir Y --vae V
  python extract_imagenet_features.py --mode merge --out_dir Y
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
RES = 256


def class_names(imagenet_dir):
    sys.path.insert(0, imagenet_dir)              # 用 imagenet-1k 自带的 classes.py
    from classes import IMAGENET2012_CLASSES
    return list(IMAGENET2012_CLASSES.values())


def prompt_of(names, label):
    return f"a photo of a {names[label].split(',')[0]}"


def make_dirs(out_dir):
    vae = os.path.join(out_dir, 'InternData', f'img_vae_features_{RES}resolution', 'noflip')
    t5 = os.path.join(out_dir, 'InternData', 'caption_feature_wmask')
    t5cls = os.path.join(out_dir, 'InternData', 'caption_feature_wmask_classes')
    part = os.path.join(out_dir, 'InternData', 'partition')
    for d in (vae, t5, t5cls, part):
        os.makedirs(d, exist_ok=True)
    return vae, t5, t5cls, part


def mode_t5class(args, names):
    _, _, t5cls, _ = make_dirs(args.out_dir)
    t5 = T5Embedder(device='cuda', dir_or_name=args.t5, local_cache=True,
                    model_max_length=120, torch_dtype=torch.bfloat16)
    for label in range(len(names)):
        out = os.path.join(t5cls, f'class_{label:04d}.npz')
        if os.path.exists(out):
            continue
        with torch.no_grad():
            emb, mask = t5.get_text_embeddings([prompt_of(names, label)])
        np.savez_compressed(out, caption_feature=emb.float().cpu().numpy(),
                            attention_mask=mask.cpu().numpy())
        if label % 100 == 0:
            print(f'  t5 class {label}/{len(names)}', flush=True)
    print('t5class DONE', flush=True)


def mode_vae(args, names):
    vae_dir, t5_dir, _, part = make_dirs(args.out_dir)
    transform = T.Compose([
        T.Lambda(lambda im: im.convert('RGB')),
        T.Resize(RES), T.CenterCrop(RES), T.ToTensor(), T.Normalize([.5], [.5]),
    ])
    vae = AutoencoderKL.from_pretrained(args.vae).to('cuda').eval()
    files = sorted(glob.glob(os.path.join(args.imagenet_dir, 'data', 'train-*.parquet')))
    assert files, f'未找到 parquet: {args.imagenet_dir}/data/train-*.parquet'
    my = [(i, f) for i, f in enumerate(files) if i % args.nshard == args.shard]
    print(f'[shard {args.shard}/{args.nshard}] files: {len(my)}', flush=True)

    meta, bx, bs, bl = [], [], [], []

    def flush():
        if not bx:
            return
        x = torch.stack(bx).to('cuda')
        with torch.no_grad():
            post = vae.encode(x).latent_dist
            z = torch.cat([post.mean, post.std], dim=1).cpu().numpy()
        for j, stem in enumerate(bs):
            np.save(os.path.join(vae_dir, f'train_{stem}.npy'), z[j])
            link = os.path.join(t5_dir, f'train_{stem}.npz')
            if not os.path.islink(link) and not os.path.exists(link):
                os.symlink(os.path.join('..', 'caption_feature_wmask_classes',
                                        f'class_{bl[j]:04d}.npz'), link)
        bx.clear(); bs.clear(); bl.clear()

    cnt = 0
    for gfidx, f in my:
        pf = pq.ParquetFile(f)
        for bi, tbl in enumerate(pf.iter_batches(batch_size=128)):
            for ri, r in enumerate(tbl.to_pylist()):
                stem = f'{gfidx:05d}_{bi:04d}_{ri:03d}'
                npy = os.path.join(vae_dir, f'train_{stem}.npy')
                label = r['label']
                meta.append({'path': f'train/{stem}.png', 'ratio': 1.0,
                             'height': RES, 'width': RES, 'prompt': prompt_of(names, label)})
                if os.path.exists(npy):           # 断点续传
                    continue
                try:
                    img = Image.open(io.BytesIO(r['image']['bytes']))
                    bx.append(transform(img)); bs.append(stem); bl.append(label)
                except Exception as e:
                    print('skip decode fail:', e, flush=True); meta.pop(); continue
                if len(bx) >= args.batch:
                    flush()
                cnt += 1
        print(f'[shard {args.shard}] file {gfidx} done, total {cnt}', flush=True)
    flush()
    json.dump(meta, open(os.path.join(part, f'data_info_shard{args.shard}.json'), 'w'))
    print(f'[shard {args.shard}] DONE: {len(meta)} samples', flush=True)


def mode_merge(args):
    _, _, _, part = make_dirs(args.out_dir)
    shards = sorted(glob.glob(os.path.join(part, 'data_info_shard*.json')))
    allm = []
    for s in shards:
        allm.extend(json.load(open(s)))
    json.dump(allm, open(os.path.join(part, 'data_info.json'), 'w'))
    print(f'merged {len(shards)} shards -> {len(allm)} samples', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['t5class', 'vae', 'merge'])
    ap.add_argument('--imagenet_dir', default='/xxx/imagenet-1k',
                    help='HF imagenet-1k 目录(含 data/train-*.parquet + classes.py)')
    ap.add_argument('--out_dir', default='/xxx/pixart_in1k_full',
                    help='输出特征数据集目录(填进训练 config 的 data_root)')
    ap.add_argument('--vae', default='/xxx/sd-vae-ft-ema',
                    help='VAE 权重: 本地路径 或 HF id (stabilityai/sd-vae-ft-ema)')
    ap.add_argument('--t5', default='/xxx/t5-v1_1-xxl',
                    help='T5 权重: 本地路径 或 HF id (DeepFloyd/t5-v1_1-xxl)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=8)
    ap.add_argument('--batch', type=int, default=64)
    args = ap.parse_args()
    names = class_names(args.imagenet_dir) if args.mode != 'merge' else None
    {'t5class': lambda: mode_t5class(args, names),
     'vae': lambda: mode_vae(args, names),
     'merge': lambda: mode_merge(args)}[args.mode]()
