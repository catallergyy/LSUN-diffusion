"""
LSUN church_outdoor の画像を Hugging Face（tglcourse/lsun_church_train、約 12 万枚）から先頭 --n 枚取る。
256×256（短い辺を 256 に縮小 → 中央を切り出し）にして --out-dir に png で保存する。
選別（学習用・参照用）はこのあと CLIP で行う。

例:
  python3 download_lsun_church.py --n 40000
"""
import argparse
import os

from datasets import load_dataset
from torchvision import transforms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=40000)
    p.add_argument("--out-dir", default="LSUN_origin/church_256")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    to256 = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256)])  # LSUNdataloader.py と同じ
    ds = load_dataset("tglcourse/lsun_church_train", split="train", streaming=True)
    n = 0
    for item in ds:
        to256(item["image"].convert("RGB")).save(os.path.join(args.out_dir, f"{n:06d}.png"))
        n += 1
        if n % 5000 == 0:
            print(f"  saved {n}/{args.n}", flush=True)
        if n >= args.n:
            break
    print(f"完了: {n} 枚を {args.out_dir} に保存")


if __name__ == "__main__":
    main()
