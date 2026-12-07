## LSUN (256*256) cat & bedroom 条件付き拡散モデル + 重みへの透かし埋め込み
##
## 使い方:
##   python3 LSUNtrain.py --epochs 600
##   python3 LSUNtrain.py --epochs 600 --resume content/runs/2026-11-24/checkpoint_latest.pt   # 途中から再開
##   python3 LSUNtrain.py --epochs 600 --wandb                                              # wandbに記録（事前に wandb login）
##   python3 LSUNtrain.py --help                                                             # 全オプション
import argparse
import copy
import datetime
import os
import time

import matplotlib.pyplot as plt
import torch
import torchvision
from diffusers.optimization import get_cosine_schedule_with_warmup
from tqdm import tqdm

import LSUNembedding
import LSUNfunc


def parse_args():
    p = argparse.ArgumentParser(description="LSUN Diffusion Model Training (cat & bedroom)")
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000,
                   help="LRを0からlrまで線形に上げるステップ数。その後cosineで0まで下げる")
    p.add_argument("--arch", default=LSUNfunc.DEFAULT_ARCH, choices=list(LSUNfunc.ARCHS))
    p.add_argument("--zero-snr", action="store_true",
                   help="最後の時刻で元画像が完全に消えるスケジュール + v-prediction（色の偏り対策）")
    p.add_argument("--sort", action="store_true",
                   help="（古い指定）--select がないとき: 指定なし=bottom、指定あり=top")
    p.add_argument("--select", choices=["top", "bottom", "strided"], default=None,
                   help="GGWE の 1 次透かしの重みの選び方（1 エポック目の |勾配| の大きい順で、上位 m / 下位 m / 1 つおき m 個）")
    p.add_argument("--lambda", dest="lambda_", type=float, default=LSUNembedding.lambda_,
                   help="透かしの強さ λ（loss = 通常の loss + λ × BCE）。既定 0 = 透かしなし")
    p.add_argument("--init-from", default=None,
                   help="別の学習の 1 エポック目のチェックポイント（grad_order 入り）から始める。1 エポック目を共有して、透かしの位置・λ だけを変えて比べるため")
    p.add_argument("--finetune-from", default=None,
                   help="2 次学習: 1 次学習のチェックポイント（公開される EMA 重み）から始め、同じ層の 1 次透かし以外の重みすべてに"
                        "2 次透かしを入れる。1 次透かしは守らず、正解率と BCE を記録するだけ。--data-dir・--fid-ref-src も 2 次用にする")
    p.add_argument("--fid-ref-src", default=LSUNfunc.FID_REF_SRC, help="FID の参照画像（<class>/ ごとのフォルダ、学習に使わない画像）")
    p.add_argument("--stop-after", type=int, default=0,
                   help="N エポックで止める（λ の短い試し用。学習率の予定は --epochs のまま）。0 なら最後まで")
    # CFG
    p.add_argument("--cfg", type=float, default=3.0, help="guidance scale (評価・サンプル生成時)")
    p.add_argument("--cfg-dropout", type=float, default=0.1)
    # データ拡張
    p.add_argument("--no-hflip", action="store_true", help="左右反転のデータ拡張を使わない（2026-11-24 の実験と同じ条件）")
    # EMA
    p.add_argument("--ema-decay", type=float, default=0.9995,
                   help="EMA重みの減衰率。サンプル生成とFIDはEMA重みを使う")
    # 保存・確認
    p.add_argument("--no-amp", action="store_true", help="bf16 autocastを使わない（fp32で学習）")
    p.add_argument("--max-mem-gb", type=float, default=80,
                   help="PyTorchが使うGPUメモリの上限(GiB)。超えたらフリーズせずエラーで止まる。0で上限なし")
    p.add_argument("--save-every", type=int, default=50, help="N epochごとにチェックポイント保存")
    p.add_argument("--sample-every", type=int, default=25, help="N epochごとにサンプル画像を保存")
    p.add_argument("--sample-steps", type=int, default=50, help="DPM-Solver++ のステップ数")
    p.add_argument("--fid-samples", type=int, default=2000, help="最終FIDの生成枚数 (0でFIDなし)")
    p.add_argument("--noise-mean-scale", type=float, default=0.0,
                   help="生成の最初のノイズの色ごとの平均を何倍にするか。0.0=平均0（FID 118.9→91.7 になった土台の設定）、1.0=普通")
    p.add_argument("--data-dir", default=LSUNfunc.TRAIN_DIR, help="学習用画像（<class>/ ごとのフォルダ）")
    p.add_argument("--save-dir", default=None, help="default: ./content/runs/<日付>")
    p.add_argument("--resume", default=None, help="checkpoint_latest.pt などから再開")
    # wandb（ブラウザで loss・サンプル画像・GPU使用率を確認するため）
    p.add_argument("--wandb", action="store_true", help="wandb に記録する（事前にコンテナ内で wandb login）")
    p.add_argument("--wandb-project", default="LSUN-diffusion")
    p.add_argument("--wandb-name", default=None, help="default: save_dir のフォルダ名")
    return p.parse_args()


def save_loss_graph(history, title, color, path):
    plt.figure(figsize=(10, 6))
    plt.plot(history, label=title, color=color, linewidth=2)
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def save_samples(model, scheduler, device, args, null_label, path):
    """各クラス8枚を生成して1枚のグリッド画像に保存（上段: bedroom, 下段: cat）"""
    was_training = model.training
    model.eval()
    samples = LSUNfunc.generate_samples_with_cfg(
        model, scheduler, device, num_samples_per_class=8,
        guidance_scale=args.cfg, null_label=null_label, num_inference_steps=args.sample_steps,
        noise_mean_scale=args.noise_mean_scale,
    )
    grid = torchvision.utils.make_grid(torch.stack(samples).cpu(), nrow=8, normalize=True, value_range=(-1, 1))
    torchvision.utils.save_image(grid, path)
    model.train(was_training)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp  # UNetのforwardだけbf16（loss・透かし計算はfp32）
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    LSUNfunc.limit_gpu_memory(args.max_mem_gb)
    now = datetime.datetime.now().strftime("%Y-%m-%d")

    LSUNembedding.lambda_ = args.lambda_
    args.select = args.select or ("top" if args.sort else "bottom")
    resume_state = torch.load(args.resume, map_location="cpu") if args.resume else None
    init_state = torch.load(args.init_from, map_location="cpu") if args.init_from else None
    if init_state is not None:
        if resume_state is not None:
            raise ValueError("--resume と --init-from は同時に使えない")
        if init_state.get("grad_order") is None or init_state["epoch"] != 0:
            raise ValueError("--init-from には 1 エポック目のチェックポイント（grad_order 入り）を指定する")
        args.arch = init_state["arch"]
        args.zero_snr = init_state.get("zero_snr", False)
    if resume_state is not None:
        save_dir = args.save_dir or os.path.dirname(args.resume)
        args.arch = resume_state["arch"]
        args.zero_snr = resume_state.get("zero_snr", False)  # 再開時はチェックポイントの設定に合わせる
    else:
        save_dir = args.save_dir or f"./content/runs/{now}"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(f"{save_dir}/samples", exist_ok=True)

    # wandb: --resume のときはチェックポイントに保存した run id で同じ run に続けて記録する
    wandb_run = None
    if args.wandb:
        import wandb
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or os.path.basename(os.path.normpath(save_dir)),
            id=resume_state.get("wandb_id") if resume_state is not None else None,
            resume="allow",
            config={**vars(args), "save_dir": save_dir, "lambda_": LSUNembedding.lambda_,
                    "wmark_m": LSUNembedding.wmark_m, "wmark_dim": LSUNembedding.wmark_dim},
        )

    def wandb_log(data, step):
        if wandb_run is not None:
            wandb_run.log(data, step=step)

    num_epochs = args.epochs
    lr = args.lr
    SORT = args.select  # 表示・ログ用
    # CFG
    guidance_scale = args.cfg
    null_label = 2
    cfg_dropout_prob = args.cfg_dropout

    key = LSUNembedding.generate_secret_key(LSUNembedding.wmark_m, LSUNembedding.wmark_dim, LSUNembedding.w_key_seed, device).to(device)
    wmark = LSUNembedding.generate_watermark_pattern(LSUNembedding.wmark_dim, LSUNembedding.wmark_seed, device).to(device)

    print("LSUN Diffusion Model Training (cat & bedroom)")
    print(f"  save_dir={save_dir}  epochs={num_epochs}  arch={args.arch}  lambda_={LSUNembedding.lambda_}  SORT={SORT}")
    # データとモデルの準備
    train_loader = LSUNfunc.load_data(batch_size=args.batch_size, data_dir=args.data_dir, hflip=not args.no_hflip)
    class_names = train_loader.dataset.classes  # 1 次: bedroom, cat / 2 次: church_outdoor, dog
    # FID 参照画像をフラットにしたフォルダ（既定のものは今までと同じ名前）
    fid_ref_dir = (LSUNfunc.FID_REF_DIR if os.path.normpath(args.fid_ref_src) == os.path.normpath(LSUNfunc.FID_REF_SRC)
                   else f"./{os.path.basename(os.path.normpath(args.fid_ref_src))}_flat")
    LSUNfunc.build_fid_reference(args.fid_ref_src, fid_ref_dir)
    LSUNfunc.verify_data_normalization(train_loader)

    model, loss_fn, optimizer, scheduler = LSUNfunc.create_model(lr, arch=args.arch, zero_snr=args.zero_snr)
    model.to(device)
    loss_fn.to(device)
    # 学習率スケジュール: warmup → cosine減衰（全epochの最後で0）
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=num_epochs * len(train_loader))
    # EMA重み（重みの移動平均）: 生成画像がより綺麗・安定になる。生成・FIDにはこちらを使う
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    # σ と BCE をまとめて計算する（数式は σ → BCELoss と同じ）。分けて計算すると、WX が約 17 を超えたビットは
    # float32 で σ が 1.0 ちょうどになり、勾配 σ(1−σ) が 0 になって、間違ったまま直せない（12/7、2 次学習で 1 ビット発生）
    bce_loss = torch.nn.BCEWithLogitsLoss()
    #============ 透かし埋め込み層 =============
    layer_path = LSUNfunc.watermark_layer_path(model)  # 最後のup blockの最後のconv2（v1: up_blocks.3, v2: up_blocks.5）
    #=========================================
    target_layer = model.get_submodule(layer_path)
    print(f"layer was found: {layer_path}")
    num_weights = target_layer.weight.numel()

    # 学習状態
    start_epoch = 0
    accumulated_grad = {}
    top_indices = None
    grad_order = None  # 1 エポック目の |勾配| の大きい順の並び（--init-from で共有する）
    wm_history = {"acc_raw": [], "acc_ema": [], "bce_raw": [], "bce_ema": []}
    total_loss_history, normal_loss_history, w_loss_history = [], [], []
    best_loss = float("inf")
    current_steps = 0

    if resume_state is not None:
        model.load_state_dict(resume_state["model_state_dict"])
        ema_model.load_state_dict(resume_state["ema_state_dict"])
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        lr_scheduler.load_state_dict(resume_state["lr_scheduler_state_dict"])
        start_epoch = resume_state["epoch"] + 1
        top_indices = resume_state["watermark_indices"]
        top_indices = top_indices.to(device) if top_indices is not None else None
        total_loss_history = resume_state["total_loss_history"]
        normal_loss_history = resume_state["normal_loss_history"]
        w_loss_history = resume_state["w_loss_history"]
        best_loss = resume_state["best_loss"]
        current_steps = resume_state["steps"]
        grad_order = resume_state.get("grad_order")
        wm_history = resume_state.get("wm_history", wm_history)
        print(f"Resumed from {args.resume} (next epoch: {start_epoch + 1})")

    if init_state is not None:
        # 1 エポック目（λ=0 ＋ 勾配の蓄積）を共有し、ここから透かしの位置を選び直す
        model.load_state_dict(init_state["model_state_dict"])
        ema_model.load_state_dict(init_state["ema_state_dict"])
        optimizer.load_state_dict(init_state["optimizer_state_dict"])
        lr_scheduler.load_state_dict(init_state["lr_scheduler_state_dict"])
        start_epoch = 1
        grad_order = init_state["grad_order"]
        top_indices = LSUNembedding.select_indices(grad_order, args.select, LSUNembedding.wmark_m).to(device)
        total_loss_history = init_state["total_loss_history"]
        normal_loss_history = init_state["normal_loss_history"]
        w_loss_history = init_state["w_loss_history"]
        best_loss = init_state["best_loss"]
        current_steps = init_state["steps"]
        print(f"Initialized from epoch 1 of {args.init_from}: select={args.select}, m={len(top_indices)}")

    # ===== 2 次学習（--finetune-from）=====
    # key / wmark / top_indices を 2 次透かしのものに置き換える（学習ループはそのまま 2 次透かしを埋め込む）。
    # 1 次透かしは key1 / wmark1 / idx1 で、正解率と BCE を記録するだけ
    finetune_from = args.finetune_from or (resume_state.get("finetune_from") if resume_state is not None else None)
    key1 = wmark1 = idx1 = None
    if finetune_from:
        if init_state is not None:
            raise ValueError("--init-from と --finetune-from は同時に使えない")
        key1, wmark1 = key, wmark  # 1 次学習と同じ seed で作ったもの
        if resume_state is None:
            ft = torch.load(finetune_from, map_location="cpu")
            # 公開・生成・FID に使うのは EMA 重みなので、2 次学習は EMA 重みから始める（生の重みと EMA の両方をそれで初期化）
            w = ft["ema_state_dict"] if ft.get("ema_state_dict") is not None else ft["model_state_dict"]
            model.load_state_dict(w)
            ema_model.load_state_dict(w)
            idx1 = ft["watermark_indices"]
            if ft.get("secret_key") is not None and not torch.equal(ft["secret_key"][:4].to(device), key1[:4]):
                raise ValueError("1 次学習の鍵が今の設定（w_key_seed, wmark_m）と違う")
            del ft, w
        else:
            idx1 = resume_state["watermark_indices_1st"]
        idx1 = idx1.to(device)
        mask = torch.ones(num_weights, dtype=torch.bool, device=device)
        mask[idx1] = False
        top_indices = mask.nonzero().flatten()  # 2 次透かし: 同じ層の 1 次透かし以外のすべて
        key = LSUNembedding.generate_secret_key(len(top_indices), LSUNembedding.wmark_dim, LSUNembedding.w_key_seed_2nd, device).to(device)
        wmark = LSUNembedding.generate_watermark_pattern(LSUNembedding.wmark_dim, LSUNembedding.wmark_seed_2nd, device).to(device)
        for k in ("acc1_raw", "acc1_ema", "bce1_raw", "bce1_ema"):
            wm_history.setdefault(k, [])
        if resume_state is None:
            a1, b1 = LSUNembedding.watermark_stats(target_layer, idx1, key1, wmark1)
            wm_history["acc1_raw"].append((0, a1)); wm_history["bce1_raw"].append((0, b1))
            wm_history["acc1_ema"].append((0, a1)); wm_history["bce1_ema"].append((0, b1))
            print(f"  1st watermark before 2nd training: acc {a1:.4%}, BCE {b1:.3e}")
        print(f"Fine-tune from {finetune_from}: 1st m={len(idx1)}, 2nd m={len(top_indices)} (of {num_weights}), classes={class_names}")

    def checkpoint(epoch):
        return {
            "epoch": epoch,
            "arch": args.arch,
            "zero_snr": args.zero_snr,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "lr_scheduler_state_dict": lr_scheduler.state_dict(),
            "watermark_indices": top_indices.cpu() if top_indices is not None else None,
            "grad_order": grad_order.cpu() if grad_order is not None else None,
            "select": args.select,
            "finetune_from": finetune_from,
            "watermark_indices_1st": idx1.cpu() if idx1 is not None else None,
            "lambda_": LSUNembedding.lambda_,
            "wm_history": wm_history,
            "secret_key": key.cpu(),
            "target_layer_name": layer_path,
            "total_loss_history": total_loss_history,
            "normal_loss_history": normal_loss_history,
            "w_loss_history": w_loss_history,
            "best_loss": best_loss,
            "steps": current_steps,
            "guidance_scale": guidance_scale,
            "null_label": null_label,
            "args": vars(args),
            "wandb_id": wandb_run.id if wandb_run is not None else None,
        }

    trainingstart_time = time.time()
    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()
        print(f"\n{'='*60}")
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"{'='*60}")

        model.train()
        epoch_loss = 0
        epoch_normal_loss = 0
        epoch_wmark_loss = 0
        # epoch 0: 通常学習 + 勾配の蓄積（透かし位置の決定用）
        # epoch 1以降: 通常学習 + 透かしloss (lambda_ * BCE)
        embed_wmark = top_indices is not None

        with tqdm(total=len(train_loader), desc="Training") as pbar:
            for batch_idx, (data, labels) in enumerate(train_loader):
                data = data.to(device)
                labels = labels.to(device)
                # LSUN: DatasetFolder already gives bedroom=0, cat=1 (no remap needed)

                # ★ CFG用: ランダムにnull labelを適用
                cfg_mask = torch.rand(labels.shape[0], device=device) < cfg_dropout_prob
                labels = torch.where(cfg_mask, torch.tensor(null_label, device=device), labels)

                optimizer.zero_grad()

                # Forward pass
                noise = torch.randn_like(data)
                bs = data.shape[0]
                timestep = torch.randint(0, scheduler.config.num_train_timesteps, (bs,), device=device).long()
                noisy_images = scheduler.add_noise(data, noise, timestep)

                # モデルの予測（bf16 autocast）
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    output = model(noisy_images, timestep, class_labels=labels).sample
                target = LSUNfunc.training_target(scheduler, data, noise, timestep)  # ε（通常）または v（zero_snr）
                normal_loss = loss_fn(output.float(), target)

                if embed_wmark:
                    #=========透かし埋め込みlossの計算======================
                    selected_weights = target_layer.weight.view(-1)[top_indices].view(1, -1)
                    wmark_logits = torch.matmul(selected_weights, key)  # σ を掛ける前の WX
                    wmark_bce = bce_loss(wmark_logits, wmark)
                    wmark_loss = LSUNembedding.lambda_ * wmark_bce
                    total_loss = normal_loss + wmark_loss
                    epoch_wmark_loss += wmark_loss.item()
                else:
                    total_loss = normal_loss

                # Backward pass
                total_loss.backward()

                if not embed_wmark:
                    # 勾配の絶対値を蓄積（透かし位置の決定用）
                    for name, param in target_layer.named_parameters():
                        if param.grad is not None:
                            if name not in accumulated_grad:
                                accumulated_grad[name] = torch.zeros_like(param.grad)
                            accumulated_grad[name] += param.grad.abs()

                optimizer.step()
                lr_scheduler.step()
                LSUNfunc.update_ema(ema_model, model, args.ema_decay, current_steps)

                epoch_normal_loss += normal_loss.item()
                epoch_loss += total_loss.item()
                current_steps += 1
                if current_steps % 10 == 0:  # 10ステップごと（毎ステップだと記録が多すぎる）
                    wandb_log({"train/loss": total_loss.item(), "train/normal_loss": normal_loss.item(),
                               "train/lr": lr_scheduler.get_last_lr()[0], "epoch": epoch + 1}, current_steps)

                pbar.update(1)
                pbar.set_postfix({
                    "total_avg_loss": f"{epoch_loss/(batch_idx+1):.7f}",
                    "normal_avg_loss": f"{epoch_normal_loss/(batch_idx+1):.7f}",
                    "w_avg_loss": f"{epoch_wmark_loss/(batch_idx+1):.7f}",
                    "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}",
                })

        # 透かし埋め込み位置の決定（最初のepochの後に1回だけ）
        if top_indices is None:
            flat_grad = accumulated_grad["weight"].flatten()
            if num_weights < LSUNembedding.wmark_m:
                raise ValueError(f"層のパラメータ数({num_weights})が wmark_m({LSUNembedding.wmark_m}) より少ない")
            # |勾配| の大きい順の並びを残し（--init-from で共有）、--select の方法で m 個選ぶ
            grad_order = torch.argsort(flat_grad, descending=True).cpu()
            top_indices = LSUNembedding.select_indices(grad_order, args.select, LSUNembedding.wmark_m).to(device)
            accumulated_grad = {}
            print("weights was selected for watermarking")
            # モデルの重みと一緒に、透かし情報も1つのファイルにパッキングする
            torch.save({
                "model_state_dict": model.state_dict(),  # 通常のAIの重み
                "arch": args.arch,
                "zero_snr": args.zero_snr,
                "watermark_indices": top_indices.cpu(),  # 透かしの場所
                "secret_key": key.cpu(),                 # 秘密鍵
                "target_layer_name": layer_path,
            }, f"{save_dir}/watermarked_model.pth")

        # 1 次透かしの正解率と BCE（λ を掛ける前）。生の重みと EMA 重みの両方
        if top_indices is not None:
            ema_layer = ema_model.get_submodule(layer_path)
            acc_raw, bce_raw = LSUNembedding.watermark_stats(target_layer, top_indices, key, wmark)
            acc_ema, bce_ema = LSUNembedding.watermark_stats(ema_layer, top_indices, key, wmark)
            for k, v in (("acc_raw", acc_raw), ("acc_ema", acc_ema), ("bce_raw", bce_raw), ("bce_ema", bce_ema)):
                wm_history[k].append((epoch + 1, v))
            print(f"  Watermark ({args.select}, λ={LSUNembedding.lambda_}): acc raw {acc_raw:.4%} / EMA {acc_ema:.4%}, "
                  f"BCE raw {bce_raw:.3e} / EMA {bce_ema:.3e}")
            wandb_log({"wm/acc_raw": acc_raw, "wm/acc_ema": acc_ema, "wm/bce_raw": bce_raw, "wm/bce_ema": bce_ema,
                       "epoch": epoch + 1}, current_steps)
            if idx1 is not None:  # 2 次学習: 上は 2 次透かし。1 次透かしがどれだけ残っているか
                a1r, b1r = LSUNembedding.watermark_stats(target_layer, idx1, key1, wmark1)
                a1e, b1e = LSUNembedding.watermark_stats(ema_layer, idx1, key1, wmark1)
                for k, v in (("acc1_raw", a1r), ("acc1_ema", a1e), ("bce1_raw", b1r), ("bce1_ema", b1e)):
                    wm_history[k].append((epoch + 1, v))
                print(f"  1st watermark: acc raw {a1r:.4%} / EMA {a1e:.4%}, BCE raw {b1r:.3e} / EMA {b1e:.3e}")
                wandb_log({"wm1/acc_raw": a1r, "wm1/acc_ema": a1e, "wm1/bce_raw": b1r, "wm1/bce_ema": b1e,
                           "epoch": epoch + 1}, current_steps)

        # エポック統計
        avg_epoch_loss = epoch_loss / len(train_loader)
        avg_normal_loss = epoch_normal_loss / len(train_loader)
        avg_w_loss = epoch_wmark_loss / len(train_loader)
        total_loss_history.append(avg_epoch_loss)
        normal_loss_history.append(avg_normal_loss)
        w_loss_history.append(avg_w_loss)

        epoch_time = time.time() - epoch_start_time
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Average Loss: {avg_epoch_loss:.4f}")
        print(f"  Average normal loss {avg_normal_loss:.4f}")
        print(f"  Average wmark loss {avg_w_loss:.4f}")
        print(f"  Epoch Time: {epoch_time:.2f}s")
        wandb_log({"epoch/avg_loss": avg_epoch_loss, "epoch/avg_normal_loss": avg_normal_loss,
                   "epoch/avg_wmark_loss": avg_w_loss, "epoch/time_s": epoch_time, "epoch": epoch + 1}, current_steps)

        # ベストモデルの保存（学習lossが最小のもの）
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save(checkpoint(epoch), f"{save_dir}/best_model.pt")
            print(f"  ✓ Best model saved (loss: {best_loss:.4f})")

        # Loss graphの保存
        save_loss_graph(total_loss_history, "Training Total Loss", "green", f"{save_dir}/total_loss_graph.png")
        save_loss_graph(normal_loss_history, "Training Normal Loss", "red", f"{save_dir}/normal_loss_graph.png")
        save_loss_graph(w_loss_history, "Training wmark Loss", "blue", f"{save_dir}/wmark_loss_graph.png")

        # 再開用チェックポイント（毎epoch上書き）と N epochごとの保存
        torch.save(checkpoint(epoch), f"{save_dir}/checkpoint_latest.pt")
        if (epoch + 1) % args.save_every == 0 or epoch == 0:  # 1 エポック目は --init-from 用に必ず残す
            torch.save(checkpoint(epoch), f"{save_dir}/checkpoint_ep{epoch+1:04d}.pt")
            print(f"  ✓ Checkpoint saved (epoch {epoch+1})")

        # N epochごとのサンプル画像（品質の確認用）
        if (epoch + 1) % args.sample_every == 0 or epoch + 1 == num_epochs:
            path = f"{save_dir}/samples/epoch_{epoch+1:04d}.png"
            save_samples(ema_model, scheduler, device, args, null_label, path)
            print(f"  ✓ Samples saved to {path}")
            if wandb_run is not None:
                wandb_log({"samples": wandb.Image(path, caption=f"epoch {epoch+1} (上: {class_names[0]}, 下: {class_names[1]}, CFG {args.cfg})"),
                           "epoch": epoch + 1}, current_steps)

        if args.stop_after and epoch + 1 >= args.stop_after:
            print(f"--stop-after {args.stop_after}: ここで止める")
            break

    # ========== 学習完了 ==========
    total_training_time = time.time() - trainingstart_time
    hours = int(total_training_time // 3600)
    minutes = int((total_training_time % 3600) // 60)
    seconds = int(total_training_time % 60)

    print("\n" + "=" * 60)
    print("Training Completed!")
    print("=" * 60)
    print(f"Total training time: {hours:02d}h {minutes:02d}m {seconds:02d}s")
    print(f"Final loss: {total_loss_history[-1]:.4f}")
    print(f"Best loss: {best_loss:.4f}")

    # 最終モデルの保存
    model_path = f"{save_dir}/{num_epochs}ep_{lr}lr_cfg{guidance_scale}_wdim{LSUNembedding.wmark_dim}.pt"
    torch.save(checkpoint(num_epochs - 1), model_path)
    print(f"✓ Final model saved to {model_path}")

    # ========== 評価 & FID計算（pytorch-fid使用） ==========
    fid_score, inception_score = None, 0.0
    if args.fid_samples > 0:
        fid_score, inception_score = LSUNfunc.evaluate_and_calculate_fid(
            model=ema_model,
            scheduler=scheduler,
            device=device,
            save_dir=save_dir,
            original_folder_path=fid_ref_dir,
            guidance_scale=guidance_scale,
            null_label=null_label,
            num_samples=args.fid_samples,
            num_inference_steps=args.sample_steps,
            noise_mean_scale=args.noise_mean_scale,
            class_names=class_names,
        )

    # 記録したいファイル名
    log_file_path = f"{save_dir}/training_log.txt"
    log_content = f"""
==========================================================
[Experiment Date] {now}
==========================================================
[Hyperparameters]
Epochs       : {num_epochs}
Batch Size   : {args.batch_size}
Learning Rate: {lr} (warmup {args.warmup_steps} steps + cosine)
Arch         : {args.arch}
Zero SNR     : {args.zero_snr}  (True = zero terminal SNR + v-prediction)
bf16 autocast: {use_amp}
H-flip       : {not args.no_hflip}
GPU mem limit: {args.max_mem_gb} GiB
CFG scale    : {guidance_scale}
Noise mean   : {args.noise_mean_scale}  (生成の最初のノイズの平均の倍率)
Data dir     : {args.data_dir}  /  FID ref: {args.fid_ref_src}
Finetune from: {finetune_from}  (2 次学習なら上の Watermark は 2 次透かし。1 次: {wm_history.get("acc1_ema", [None])[-1] if wm_history.get("acc1_ema") else None})
EMA decay    : {args.ema_decay}
Select       : {args.select}  (init-from: {args.init_from})
Watermark acc: raw {wm_history["acc_raw"][-1] if wm_history["acc_raw"] else None} / EMA {wm_history["acc_ema"][-1] if wm_history["acc_ema"] else None}  ((epoch, 正解率))
Watermark M  : {LSUNembedding.wmark_m} (weights)
Watermark Dim: {LSUNembedding.wmark_dim}
Lambda       : {LSUNembedding.lambda_}
Seed (Key)   : {LSUNembedding.w_key_seed}
Seed (position)   : {LSUNembedding.wmark_seed}
embedding position : {layer_path}
number of parameters : {num_weights}
Training time: {hours:02d}h {minutes:02d}m {seconds:02d}s

[Results]
FID          :{fid_score}  (EMA weights, {args.fid_samples} samples, DPM-Solver++ {args.sample_steps} steps, noise mean {args.noise_mean_scale})
IS           :{inception_score}
保存場所      :{save_dir}
[Model File]
Saved Path   : {model_path}
==========================================================
"""
    # ファイルに追記モード('a')で書き込み
    with open(log_file_path, "a", encoding="utf-8") as f:
        f.write(log_content)
    print(f"\nTraining log saved to {log_file_path}")

    if wandb_run is not None:
        # summary だけだと Workspace のグラフに出ないので、log() でも記録する（最後のステップに 1 点）
        if fid_score is not None:
            wandb_log({"eval/fid": fid_score}, current_steps)
        wandb_run.summary["fid"] = fid_score
        wandb_run.summary["training_time_h"] = total_training_time / 3600
        wandb_run.finish()


if __name__ == "__main__":
    main()
