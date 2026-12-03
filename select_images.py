"""
LSUN の画像（cat: archive/ の約 10 万枚、dog・church_outdoor: LSUN_origin/ の下）から、学習に向く画像を CLIP で自動で選ぶ。
クラスは --class-name で指定する（デフォルト cat）。

やること:
  1. 全画像を CLIP で特徴量にする（embeddings.npz に保存。2 回目からは再利用）
  2. 「そのクラスの写真」らしさから、「文字入りミーム・人・犬・商品写真…」らしさを引いた点数をつける
  3. ほぼ同じ画像（重複）を落とす
  4. 重複を除いた上位 --n-train + --n-ref 枚を、ランダムに学習用と FID 参照用に分ける（参照用を学習用と同じ分布にするため）
  5. 人がざっと確認するための一覧画像（上位・境界付近・落とした画像）を作る

画像のコピーはしない（リストだけ作る）。確認してから --materialize で dataset/ に書き出す。

例:
  python3 select_images.py --limit 300 --device cpu          # 動作確認
  python3 select_images.py                                   # 本番（GPU）
  python3 select_images.py --materialize                     # 確認後、選んだ画像を dataset/ にコピー
  python3 select_images.py --class-name dog                  # dog（church_outdoor も同様）
"""
import argparse
import csv
import glob
import os
import shutil

import numpy as np
import torch
from PIL import Image

# 共通の悪い例（ラベルはそのまま CSV に出る）
COMMON_NEGATIVE = {
    "meme": "a meme with a text caption",
    "text": "an image with large text on it",
    "drawing": "a cartoon or a drawing",
    "watermark": "a photo with a watermark logo",
    "screenshot": "a screenshot",
    "blurry": "a very blurry photo",
    "stock": "a stock photo with watermark text across it",
    "collage": "a collage of several photos",
}
# クラスごとの設定。cat は 12/1 に実行した選別と同じ文章（順番も同じ）
CLASSES = {
    "cat": dict(
        src="archive",
        exclude_ref="archive/0/0/000[0-4][0-9][0-9].png",  # 今までの学習（dataset/val_256/cat）に使った 500 枚
        positive=["a photo of a cat", "a close-up photo of a cat", "a photo of a cat lying on the floor",
                  "a high quality photo of a single cat"],
        negative={"meme": None, "text": None, "person": "a photo of a person", "dog": "a photo of a dog",
                  "product": "a product photo of a phone case or merchandise", "drawing": None, "watermark": None,
                  "screenshot": None, "no_cat": "a photo of a room with no animals", "blurry": None, "stock": None,
                  "collage": None, "other_animal": "a photo of a rabbit, a ferret or another animal",
                  "toy": "a stuffed toy or a costume"},
    ),
    "dog": dict(
        src="LSUN_origin/dog_256",
        exclude_ref="",
        positive=["a photo of a dog", "a close-up photo of a dog", "a photo of a dog lying on the floor",
                  "a high quality photo of a single dog"],
        negative={"meme": None, "text": None, "person": "a photo of a person", "cat": "a photo of a cat",
                  "product": "a product photo of a phone case or merchandise", "drawing": None, "watermark": None,
                  "screenshot": None, "no_dog": "a photo of a room with no animals", "blurry": None, "stock": None,
                  "collage": None, "other_animal": "a photo of a rabbit, a ferret or another animal",
                  "toy": "a stuffed toy or a costume"},
    ),
    "church_outdoor": dict(
        src="LSUN_origin/church_256",
        exclude_ref="",
        positive=["a photo of the outside of a church", "a photo of a church building exterior",
                  "a photo of a cathedral", "a high quality photo of a church"],
        negative={"meme": None, "text": None, "person": "a photo of a group of people", "drawing": None,
                  "watermark": None, "screenshot": None, "blurry": None, "stock": None, "collage": None,
                  "interior": "a photo of the inside of a church", "no_building": "a landscape photo with no buildings",
                  "map": "a map or a floor plan"},
    ),
}


def prompts(class_name):
    c = CLASSES[class_name]
    neg = {k: (v if v is not None else COMMON_NEGATIVE[k]) for k, v in c["negative"].items()}
    return c["positive"], neg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--class-name", default="cat", choices=list(CLASSES))
    p.add_argument("--src", default=None, help="デフォルトはクラスごとの設定")
    p.add_argument("--out-dir", default=None, help="デフォルト content/<class>_selection")
    p.add_argument("--model", default="ViT-L-14")
    p.add_argument("--pretrained", default="openai")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=0, help="先頭 N 枚だけ（動作確認用）")
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--n-ref", type=int, default=5000)
    p.add_argument("--exclude-ref-glob", default=None,
                   help="FID 参照用に選ばない画像。デフォルトはクラスごとの設定（cat は今までの学習に使った 500 枚）")
    p.add_argument("--dup-threshold", type=float, default=0.97,
                   help="CLIP 特徴の cos 類似度がこれ以上なら重複。0.95 だと別の猫の似た顔のアップまで落ちたので 0.97（12/3）")
    p.add_argument("--seed", type=int, default=0, help="学習用と参照用をランダムに分けるときの乱数")
    p.add_argument("--materialize", action="store_true", help="選んだ画像を dataset/ にコピーする")
    p.add_argument("--train-dir", default=None, help="デフォルト dataset/train_10k/<class>")
    p.add_argument("--ref-dir", default=None, help="デフォルト dataset/fid_ref_5k/<class>")
    a = p.parse_args()
    c = CLASSES[a.class_name]
    a.src = a.src or c["src"]
    a.out_dir = a.out_dir or f"content/{a.class_name}_selection"
    a.exclude_ref_glob = c["exclude_ref"] if a.exclude_ref_glob is None else a.exclude_ref_glob
    a.train_dir = a.train_dir or f"dataset/train_10k/{a.class_name}"
    a.ref_dir = a.ref_dir or f"dataset/fid_ref_5k/{a.class_name}"
    return a


@torch.no_grad()
def embed_images(paths, model, preprocess, device, batch_size):
    feats = []
    for i in range(0, len(paths), batch_size):
        ims = torch.stack([preprocess(Image.open(f).convert("RGB")) for f in paths[i:i + batch_size]]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            f = model.encode_image(ims)
        feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
        if (i // batch_size) % 50 == 0:
            print(f"  embedded {min(i + batch_size, len(paths))}/{len(paths)}", flush=True)
    return torch.cat(feats).numpy().astype(np.float16)


@torch.no_grad()
def embed_texts(texts, model, tokenizer, device):
    t = model.encode_text(tokenizer(texts).to(device))
    return torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy()


def find_duplicates(emb, order, threshold, device):
    """点数の高い順に見て、すでに残した画像と似すぎていたら重複として落とす。dup_of[i] = 似ている画像の番号（なければ -1）"""
    e = torch.from_numpy(emb.astype(np.float32)).to(device)
    dup_of = np.full(len(emb), -1)
    kept = []
    chunk = 2048
    for s in range(0, len(order), chunk):
        idx = order[s:s + chunk]
        x = e[idx]
        best_val = torch.full((len(idx),), -1.0, device=device)
        best_idx = torch.full((len(idx),), -1, device=device, dtype=torch.long)
        if kept:
            k = torch.tensor(kept, device=device)
            for ks in range(0, len(k), 8192):
                sim = x @ e[k[ks:ks + 8192]].T
                v, j = sim.max(dim=1)
                upd = v > best_val
                best_val[upd] = v[upd]; best_idx[upd] = k[ks:ks + 8192][j[upd]]
        # 同じチャンクの中で、自分より上位のものとの重複
        sim_in = x @ x.T
        sim_in = torch.triu(sim_in, diagonal=1).T  # [a, b] は b が a より上位（b < a）
        v_in, j_in = sim_in.max(dim=1)
        bv, bi = best_val.cpu().numpy(), best_idx.cpu().numpy()
        vin, jin = v_in.cpu().numpy(), j_in.cpu().numpy()
        for a, g in enumerate(idx):
            if bv[a] >= threshold:
                dup_of[g] = bi[a]
            elif vin[a] >= threshold and dup_of[idx[jin[a]]] == -1:
                dup_of[g] = idx[jin[a]]
            else:
                kept.append(int(g))
    return dup_of


def contact_sheet(paths, out, cols=16, size=96, labels=None):
    if not paths:
        return
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * size), "white")
    for i, f in enumerate(paths):
        im = Image.open(f).convert("RGB").resize((size, size))
        sheet.paste(im, ((i % cols) * size, (i // cols) * size))
    sheet.save(out, quality=85)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rank_csv = os.path.join(args.out_dir, "ranking.csv")

    if args.materialize:
        rows = list(csv.DictReader(open(rank_csv, encoding="utf-8")))
        for split, d in (("train", args.train_dir), ("ref", args.ref_dir)):
            os.makedirs(d, exist_ok=True)
            sel = [r for r in rows if r["split"] == split]
            for r in sel:
                src = r["path"]
                shutil.copy(src, os.path.join(d, src.replace("/", "_")))
            print(f"{split}: {len(sel)} 枚を {d} にコピー")
        return

    import open_clip
    paths = sorted(glob.glob(os.path.join(args.src, "**", "*.png"), recursive=True))
    if args.limit:
        paths = paths[:args.limit]
    print(f"{len(paths)} images from {args.src}, model {args.model}/{args.pretrained} on {args.device}")

    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device=args.device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)

    emb_file = os.path.join(args.out_dir, f"embeddings_{args.model}_{args.pretrained}_{len(paths)}.npz")
    if os.path.exists(emb_file):
        z = np.load(emb_file, allow_pickle=True)
        assert list(z["paths"]) == paths, "embeddings のファイル一覧が違う"
        emb = z["emb"]
        print(f"loaded {emb_file}")
    else:
        emb = embed_images(paths, model, preprocess, args.device, args.batch_size)
        np.savez(emb_file, emb=emb, paths=np.array(paths))

    POSITIVE, NEGATIVE = prompts(args.class_name)
    neg_keys = list(NEGATIVE)
    txt = embed_texts(POSITIVE + [NEGATIVE[k] for k in neg_keys], model, tokenizer, args.device)
    logits = 100.0 * emb.astype(np.float32) @ txt.T
    logits -= logits.max(axis=1, keepdims=True)
    prob = np.exp(logits); prob /= prob.sum(axis=1, keepdims=True)
    p_cat = prob[:, :len(POSITIVE)].sum(axis=1)          # 猫の写真である確率（0〜1）。上位はほぼ 1 に張り付く
    p_neg = prob[:, len(POSITIVE):]
    worst = [neg_keys[i] for i in p_neg.argmax(axis=1)]  # 一番当てはまる悪い例
    # 並べ替えの点数: 「一番合う良い例」と「一番合う悪い例」の cos 類似度の差。
    # 確率だと上位が 0.99 に張り付いて差がつかないので、生の類似度の差を使う
    sim = emb.astype(np.float32) @ txt.T
    score = sim[:, :len(POSITIVE)].max(axis=1) - sim[:, len(POSITIVE):].max(axis=1)

    order = np.argsort(-score)
    dup_of = find_duplicates(emb, order, args.dup_threshold, args.device)

    # 今までのモデルが学習に使った画像は参照用にしない（新しい参照で測り直したとき FID が良く出すぎるのを防ぐ）
    no_ref = set(glob.glob(args.exclude_ref_glob)) if args.exclude_ref_glob else set()
    print(f"参照用から外す画像: {len(no_ref)} 枚 ({args.exclude_ref_glob})")
    # 重複を除いた上位 n_train + n_ref 枚を、ランダムに学習用と参照用に分ける。
    # 点数順に上から学習用・その次を参照用にすると、参照用が学習用より質の低い集まりになり、FID が正しく測れない（12/3 に変更）
    split = np.array(["reject"] * len(paths), dtype=object)
    split[dup_of != -1] = "duplicate"
    pool = [i for i in order if dup_of[i] == -1][:args.n_train + args.n_ref]
    forced = [i for i in pool if paths[i] in no_ref]   # 参照用にできない画像は学習用に入れる
    free = np.random.default_rng(args.seed).permutation([i for i in pool if paths[i] not in no_ref])
    assert len(forced) <= args.n_train, "参照用から外す画像が多すぎる"
    n_free_train = args.n_train - len(forced)
    for i in forced + list(free[:n_free_train]):
        split[i] = "train"
    for i in free[n_free_train:]:
        split[i] = "ref"

    with open(rank_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "path", "score", "p_cat", "worst_negative", "p_worst", "split", "dup_of"])
        for r, i in enumerate(order):
            w.writerow([r, paths[i], f"{score[i]:.4f}", f"{p_cat[i]:.4f}", worst[i], f"{p_neg[i].max():.4f}", split[i],
                        paths[dup_of[i]] if dup_of[i] != -1 else ""])

    # 確認用の一覧画像
    ranked = [paths[i] for i in order if split[i] != "duplicate"]
    sheets = {
        "1_top.jpg": ranked[:256],
        "2_train_random.jpg": [paths[i] for i in np.random.default_rng(0).permutation(np.where(split == "train")[0])[:256]],
        "3_train_last.jpg": [paths[i] for i in order if split[i] == "train"][-256:],
        "4_ref_random.jpg": [paths[i] for i in np.random.default_rng(1).permutation(np.where(split == "ref")[0])[:256]],
        "5_rejected_first.jpg": [paths[i] for i in order if split[i] == "reject"][:256],
        "6_bottom.jpg": ranked[-256:],
        "7_duplicates.jpg": [p for i in order if split[i] == "duplicate" for p in (paths[i], paths[dup_of[i]])][:256],
    }
    for name, ps in sheets.items():
        contact_sheet(ps, os.path.join(args.out_dir, name))

    cnt = {k: int((split == k).sum()) for k in ("train", "ref", "reject", "duplicate")}
    th_train = min(score[i] for i in order if split[i] == "train") if cnt["train"] else float("nan")
    summary = (f"images={len(paths)} {cnt}\n"
               f"train の最低点 score={th_train:.4f}\n"
               f"p_cat >= 0.5 の枚数={int((p_cat >= 0.5).sum())}\n"
               f"一番当てはまる悪い例（全体）: " +
               ", ".join(f"{k}={worst.count(k)}" for k in neg_keys) + "\n")
    print(summary)
    open(os.path.join(args.out_dir, "summary.txt"), "w", encoding="utf-8").write(summary)


if __name__ == "__main__":
    main()
