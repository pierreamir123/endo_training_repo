"""Train PRNet on the PRAD dataset, logging to Weights & Biases.

  python segmentation_model/train.py --epochs 100 --name prnet-baseline
  python segmentation_model/train.py --epochs 1 --limit 40 --cache none --wandb disabled  # smoke

If CUDA OOMs on the 6 GB GPU, drop to --batch-size 1.

Weights land in  segmentation_model/runs/<run-name>/{best,last}.pt  and are also
copied to  runs/{best,last}.pt  (latest; skipped for --limit runs). Metrics go to W&B; weights are not uploaded.
Put WANDB_API_KEY in a .env at the repo root
(see wbutil.py). Default batch size 4 fits the 6 GB RTX 4050 (~3 GB peak).
"""
import argparse
import csv
import os
import sys

# Cut allocator fragmentation on small GPUs. setdefault so a user/MIG override wins;
# skip on Windows where expandable_segments is unsupported (noisy warning). Must precede `import torch`.
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import time
from datetime import datetime

import torch
import wandb
from tqdm import tqdm
from monai.data import CacheDataset, Dataset, DataLoader, PersistentDataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete, Compose, EnsureType

from dataset import (NUM_CLASSES, CROP, IN_CHANNELS, PREP_VERSION, class_names, list_pairs,
                     train_transforms, eval_transforms, load_transforms, train_post, eval_post)
from model import PRNet
from wbutil import wandb_init


def wb_sample(img, pred, gt, names):
    """W&B image with toggleable prediction / ground-truth mask layers."""
    img = img.float().cpu().numpy()
    img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype("uint8")
    labels = dict(enumerate(names))
    return wandb.Image(img, masks={
        "prediction": {"mask_data": pred.cpu().numpy().astype("uint8"), "class_labels": labels},
        "ground_truth": {"mask_data": gt.cpu().numpy().astype("uint8"), "class_labels": labels}})


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)  # DiceFocal peaks ~5 GB at bs=2 on the 6 GB RTX 4050; bs=4 OOMs
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=15, help="early stop after N epochs without val-dice improvement (0 = off)")
    p.add_argument("--limit", type=int, default=None, help="cap samples per split (smoke); leaves runs/{best,last}.pt alone")
    p.add_argument("--cache", default="disk", choices=["none", "ram", "disk"],
                   help="disk: PersistentDataset (~21GB in out/<name>/cache); "
                        "ram: CacheDataset (needs ~20GB free RAM at rate 1.0); none: reload each epoch")
    p.add_argument("--cache-rate", type=float, default=1.0, help="fraction cached when --cache ram")
    p.add_argument("--cache-dir", default=None,
                   help="disk cache location (default: <out>/<name>/cache). With --cache ram, "
                        "preprocessed arrays persist here and later runs just reload them")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--name", default=None, help="run name (default: prnet-<timestamp>)")
    p.add_argument("--log-images", type=int, default=8, help="val samples logged to W&B as pred/GT mask overlays")
    p.add_argument("--log-every", type=int, default=5, help="log val samples every N epochs (and on the last)")
    p.add_argument("--wandb", default="online", choices=["online", "offline", "disabled"])
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "runs"))
    return p.parse_args()


def main():
    a = parse()
    a.name = a.name or datetime.now().strftime("prnet-%Y%m%d-%H%M%S")
    out_dir = os.path.join(a.out, a.name)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print("device: cuda |", torch.cuda.get_device_name(0),
              f"| {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB | run:", a.name)
    else:
        print("device: cpu | run:", a.name)

    run = wandb_init(a.name, "train", vars(a), a.wandb)

    tr_pairs, va_pairs = list_pairs("train", a.limit), list_pairs("val", a.limit)
    # caches are keyed by PREP_VERSION -> changing the preprocessing never reuses stale arrays
    cdir = os.path.join(a.cache_dir or os.path.join(out_dir, "cache"), PREP_VERSION)
    if a.cache == "disk":
        tr = PersistentDataset(tr_pairs, train_transforms, cache_dir=cdir)
        va = PersistentDataset(va_pairs, eval_transforms, cache_dir=cdir)
    elif a.cache == "ram":
        if a.cache_dir:  # preprocess once to disk (survives runs), then hold in RAM
            tr_src = PersistentDataset(tr_pairs, load_transforms, cache_dir=cdir)
            va_src = PersistentDataset(va_pairs, load_transforms, cache_dir=cdir)
            tr = CacheDataset(tr_src, train_post, cache_rate=a.cache_rate, num_workers=a.workers)
            va = CacheDataset(va_src, eval_post, num_workers=a.workers)
        else:
            tr = CacheDataset(tr_pairs, train_transforms, cache_rate=a.cache_rate, num_workers=a.workers)
            va = CacheDataset(va_pairs, eval_transforms, num_workers=a.workers)  # val was uncached -> AHE every epoch
    else:
        tr = Dataset(tr_pairs, train_transforms)
        va = Dataset(va_pairs, eval_transforms)
    _pw = a.workers > 0
    tr_dl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                       pin_memory=True, persistent_workers=_pw, prefetch_factor=4 if _pw else None)
    va_dl = DataLoader(va, batch_size=1, num_workers=a.workers,
                       pin_memory=True, persistent_workers=_pw)

    model = PRNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, input_size=CROP).to(device)
    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)
    loss_fn = DiceFocalLoss(softmax=True, to_onehot_y=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    # ponytail: PRNet's Encoder.conv_para/wtconv_para are unbounded per-pixel gain params
    # (init 1.0, no norm after them) -> can drift large early on and overflow fp16 forward
    # (inf logits, not a gradient issue - GradScaler can't catch it). Warm up LR to avoid
    # violent early updates, and hard-clamp those gains every step as a backstop.
    warmup_steps = max(1, len(tr_dl) // 2)  # ~half an epoch
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tr_dl) - warmup_steps)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[warmup_steps])
    gain_params = [p for n, p in model.named_parameters() if n.endswith("conv_para") or n.endswith("wtconv_para")]
    # Ada does bf16 natively -> no GradScaler (no inf/nan stalls), same memory as fp16
    # ponytail: pre-Ampere (T4) has no bf16 -> fp16 + GradScaler
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if bf16 else torch.float16 if device == "cuda" else torch.float32
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    post_pred = Compose([EnsureType(), AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)])
    post_lbl = Compose([EnsureType(), AsDiscrete(to_onehot=NUM_CLASSES)])
    dice = DiceMetric(include_background=False, reduction="mean")
    names = class_names()

    csv_path = os.path.join(out_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_dice", "lr", "sec"])

    best, best_path, stale = -1.0, os.path.join(out_dir, "best.pt"), 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, tot, skipped = time.time(), torch.zeros((), device=device), 0
        pbar = tqdm(tr_dl, desc=f"epoch {epoch}/{a.epochs}", unit="batch")
        for i, batch in enumerate(pbar):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            if device == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=amp_dtype, enabled=device == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y)  # loss in fp32: fp16 overflow -> NaN on T4
            if not torch.isfinite(loss):  # skip a bad batch instead of poisoning the weights
                skipped += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():  # backstop: hard-bound the unbounded per-pixel gain params
                for p in gain_params:
                    p.clamp_(-4.0, 4.0)
            tot += loss.detach() * x.size(0)  # stays on GPU: .item() per step stalls the pipeline
            if i % 20 == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")
        if skipped:
            print(f"  WARN: skipped {skipped} non-finite-loss batches")
            if skipped > len(tr_dl) // 2:
                raise RuntimeError(
                    f"epoch {epoch}: {skipped}/{len(tr_dl)} batches non-finite - "
                    "training has diverged, aborting instead of burning more GPU hours")
        train_loss = tot.item() / len(tr)

        if device == "cuda":
            torch.cuda.empty_cache()  # release train-phase blocks before sliding-window eval
        model.eval()
        dice.reset()
        log_imgs = a.log_images and (epoch % a.log_every == 0 or epoch == a.epochs)
        samples = []
        with torch.no_grad():
            for j, batch in enumerate(tqdm(va_dl, desc="val", unit="img", leave=False)):
                x = batch["image"].to(device, non_blocking=True)
                y = batch["label"].to(device, non_blocking=True)
                if device == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast(device, dtype=amp_dtype, enabled=device == "cuda"):
                    out = sliding_window_inference(x, (CROP, CROP), a.batch_size, model)
                dice(y_pred=[post_pred(o) for o in out], y=[post_lbl(o) for o in y])
                if log_imgs and j < a.log_images:  # val order is fixed -> same images every time
                    samples.append(wb_sample(x[0, 0], out[0].argmax(0), y[0, 0], names))
        pc = dice.aggregate(reduction="mean_batch")  # (NUM_CLASSES-1,)
        per_class = torch.nan_to_num(pc).tolist()
        val_dice = float(pc[~torch.isnan(pc)].mean()) if (~torch.isnan(pc)).any() else 0.0

        dt, lr = time.time() - t0, sched.get_last_lr()[0]
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val_dice {val_dice:.4f}  ({dt:.0f}s)")
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{val_dice:.4f}",
                                    f"{lr:.2e}", f"{dt:.0f}"])
        run.log({"epoch": epoch, "train/loss": train_loss, "val/dice": val_dice, "lr": lr,
                 **{f"val/dice_{names[i + 1]}": v for i, v in enumerate(per_class)},
                 **({"val/samples": samples} if samples else {})})

        ckpt = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                "val_dice": val_dice, "run_name": a.name, "run_id": run.id,
                "num_classes": NUM_CLASSES, "input_size": CROP}
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        if not a.limit:  # a smoke run must not replace the latest real weights
            shutil.copy(os.path.join(out_dir, "last.pt"), os.path.join(a.out, "last.pt"))
        if val_dice > best:
            best = val_dice
            torch.save(ckpt, best_path)
            if not a.limit:
                shutil.copy(best_path, os.path.join(a.out, "best.pt"))
            print(f"  new best {best:.4f}")
            stale = 0
        else:
            stale += 1
            if a.patience and stale >= a.patience:
                print(f"early stop: no val_dice improvement in {a.patience} epochs (best {best:.4f})")
                break

    run.summary["best/val_dice"] = best
    run.finish()

    # TorchScript export of the best model (fixed CROP input) for code-free inference.
    if os.path.exists(best_path):
        ts_path = os.path.join(out_dir, "best.ts.pt")
        try:
            model.load_state_dict(torch.load(best_path, map_location=device)["model"])
            model.eval()
            example = torch.randn(1, IN_CHANNELS, CROP, CROP, device=device)
            with torch.no_grad():
                # check_trace off: model.py channel_shuffle() uses random.shuffle, so two
                # forwards differ. The trace freezes one permutation - fine for inference.
                ts = torch.jit.trace(model, example, check_trace=False)
            torch.jit.save(ts, ts_path)
            if not a.limit:
                shutil.copy(ts_path, os.path.join(a.out, "best.ts.pt"))
            print("traced:", ts_path)
        except Exception as e:  # ponytail: never lose the run over a trace failure
            print("WARN: TorchScript trace failed:", e)

    print("done. best val_dice:", best, "| weights:", best_path)


if __name__ == "__main__":
    main()
