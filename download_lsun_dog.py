"""
LSUN dog の画像を、公式の dog.zip（155.6 GB）の先頭部分だけから取り出す。

dog.zip の中の dog/data.mdb（LMDB）は圧縮されずに入っていて、画像（WebP）がそのまま並んでいる。
全部ダウンロードすると 2.2 MB/s で約 20 時間かかるので、先頭 --gb GB だけを複数の接続で並行して取り、
"RIFF<長さ>WEBP" の並びを探して画像を切り出す。LMDB のキーはハッシュなので、先頭部分でも偏りはないはず。

  1. 先頭 --gb GB を --conns 本の接続で分割ダウンロード（--raw に保存、途中で止まっても続きから）
  2. WebP を切り出してデコードできるものだけ使い、短い辺を 256 に縮小 → 中央を切り出し → png で --out-dir に保存

例:
  python3 download_lsun_dog.py --gb 5
"""
import argparse
import os
import re
import struct
import urllib.request
import io
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from torchvision import transforms

URL = "http://dl.yf.io/lsun/objects/dog.zip"


def fetch(part, start, end, raw_dir):
    """start〜end バイト目を取る。切れたら続きから取り直す（コンテナに curl がないので urllib を使う）"""
    path = os.path.join(raw_dir, f"part{part:03d}.bin")
    want = end - start + 1
    for _ in range(50):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= want:
            return path
        req = urllib.request.Request(URL, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        except Exception as e:
            print(f"  part {part}: {e!r}、続きから取り直す", flush=True)
    raise RuntimeError(f"part {part}: ダウンロードが終わらない")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gb", type=float, default=5)
    p.add_argument("--conns", type=int, default=8)
    p.add_argument("--raw-dir", default="LSUN_origin/dog_raw")
    p.add_argument("--out-dir", default="LSUN_origin/dog_256")
    args = p.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    total = int(args.gb * 1024 ** 3)
    step = total // args.conns
    ranges = [(i, i * step, (i + 1) * step - 1 if i < args.conns - 1 else total - 1) for i in range(args.conns)]
    with ThreadPoolExecutor(args.conns) as ex:
        paths = list(ex.map(lambda r: fetch(r[0], r[1], r[2], args.raw_dir), ranges))
    print(f"downloaded {total / 1024 ** 3:.1f} GB", flush=True)

    # 分割の境目で画像が切れないよう、全部つなげて読む（5 GB 程度ならメモリに載る）
    data = b"".join(open(f, "rb").read() for f in paths)
    to256 = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256)])  # LSUNdataloader.py と同じ
    n_ok = n_bad = 0
    for m in re.finditer(rb"RIFF(....)WEBP", data, re.S):
        size = struct.unpack("<I", m.group(1))[0] + 8
        blob = data[m.start():m.start() + size]
        try:
            img = Image.open(io.BytesIO(blob)).convert("RGB")
            img.load()
        except Exception:
            n_bad += 1
            continue
        if min(img.size) < 256:
            n_bad += 1
            continue
        to256(img).save(os.path.join(args.out_dir, f"{n_ok:06d}.png"))
        n_ok += 1
        if n_ok % 10000 == 0:
            print(f"  saved {n_ok}", flush=True)
    print(f"完了: {n_ok} 枚を {args.out_dir} に保存（壊れている・小さすぎて除外 {n_bad} 枚）")


if __name__ == "__main__":
    main()
