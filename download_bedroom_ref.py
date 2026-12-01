"""
FID の参照用 bedroom 画像（学習に使わない画像）を Hugging Face から追加でダウンロードする。

LSUN_origin/bedroom の 1 万枚は、LSUNdataloader.py が pcuenq/lsun-bedrooms をストリーミングで
先頭から順に保存したもの（00000.jpg〜09999.jpg）。ここではその続き（10000 番目以降）を --n 枚取り、
学習用と重ならないようにする。

  1. 先頭の数枚が LSUN_origin/bedroom と同じ画像か確かめる（並び順が変わっていないことの確認）
  2. 10000 番目から --n 枚を LSUN_origin/bedroom_ref/ に元のまま保存
  3. 256×256（短い辺を 256 に縮小 → 中央を切り出し）にして --out-dir に png で保存

例:
  python3 download_bedroom_ref.py --n 5000
"""
import argparse
import os

import numpy as np
from PIL import Image
from datasets import load_dataset
from torchvision import transforms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--skip", type=int, default=10000, help="学習用に使った先頭の枚数")
    p.add_argument("--train-dir", default="LSUN_origin/bedroom")
    p.add_argument("--raw-dir", default="LSUN_origin/bedroom_ref")
    p.add_argument("--out-dir", default="dataset/fid_ref_5k/bedroom")
    args = p.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    to256 = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256)])  # LSUNdataloader.py と同じ

    ds = load_dataset("pcuenq/lsun-bedrooms", split="train", streaming=True)
    saved = 0
    for i, item in enumerate(ds):
        img = item["image"].convert("RGB")
        if i < 3:
            # 並び順の確認: 保存済みの学習用画像（JPEG で保存し直したもの）とほぼ同じはず
            old = Image.open(os.path.join(args.train_dir, f"{i:05d}.jpg")).convert("RGB")
            diff = np.abs(np.asarray(old, np.float32) - np.asarray(img, np.float32)).mean() if old.size == img.size else 999
            print(f"check {i}: size {img.size} vs {old.size}, mean abs diff {diff:.2f}")
            if diff > 5:
                raise SystemExit("並び順が以前と違う。学習用と重なるおそれがあるので止める")
        if i < args.skip:
            continue
        img.save(os.path.join(args.raw_dir, f"{i:05d}.jpg"), quality=95)
        to256(img).save(os.path.join(args.out_dir, f"{i:05d}.png"))
        saved += 1
        if saved % 500 == 0:
            print(f"  saved {saved}/{args.n} (stream index {i})", flush=True)
        if saved >= args.n:
            break
    print(f"完了: {saved} 枚を {args.raw_dir} と {args.out_dir} に保存")


if __name__ == "__main__":
    main()
