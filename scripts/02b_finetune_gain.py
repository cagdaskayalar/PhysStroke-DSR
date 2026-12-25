"""Warm-start fine-tuning of A4 with expanded log_gain ceiling (3.0 -> 20.1x)."""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.losses.physstroke_loss import PhysStrokeLoss
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR


class InMemoryDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds):
        self.items = [base_ds[i] for i in range(len(base_ds))]
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        return self.items[idx]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    psnrs, ssims, rmses = [], [], []
    for batch in loader:
        x = batch["input"].to(device, non_blocking=True)
        y = batch["target"]
        h, w = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        out = model(x)["pred"][0, :, :h, :w].float().clamp(0, 1).cpu()
        gt = y[0].float().clamp(0, 1)
        m = compute_pair_metrics(out.permute(1, 2, 0).numpy(), gt.permute(1, 2, 0).numpy())
        psnrs.append(m["psnr"])
        ssims.append(m["ssim"])
        rmses.append(m["rmse"])
    return {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)), "rmse": float(np.mean(rmses))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", type=str, default="checkpoints/A4_seed42/best.pt")
    parser.add_argument("--head-scale", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="A4_v4_ft_seed42")
    parser.add_argument("--debug-overfit", type=int, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]

    tag = args.tag + (f"_debug{args.debug_overfit}" if args.debug_overfit else "")
    run_dir = Path(cfg["experiment"]["output_dir"]) / tag
    ckpt_dir = Path(cfg["experiment"]["checkpoint_dir"]) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sd7k_root = Path("data/sd7k_1024") if Path("data/sd7k_1024/train").exists() else Path(cfg["data"]["sd7k_root"])
    train_ds = PairedShadowDataset(
        split_dir=str(sd7k_root / "train"),
        is_train=True,
        crop_size=cfg["data"]["train_crop_size"],
        resize_long_side=cfg["data"].get("eval_max_side", 1024),
        augment=not bool(args.debug_overfit),
        max_samples=args.debug_overfit,
        seed=args.seed,
    )
    val_ds = PairedShadowDataset(
        split_dir=str(sd7k_root / ("train" if args.debug_overfit else "test")),
        is_train=False,
        crop_size=None,
        resize_long_side=cfg["data"].get("eval_max_side", 1024),
        augment=False,
        max_samples=min(16, args.debug_overfit) if args.debug_overfit else None,
        seed=args.seed,
    )
    if args.debug_overfit:
        train_ds = InMemoryDataset(train_ds)
        val_ds = InMemoryDataset(val_ds)

    num_workers = 0 if args.debug_overfit else cfg["hardware"]["num_workers"]
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(num_workers > 0),
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = PhysStrokeDSR(
        base_channels=cfg["model"]["base_channels"],
        num_blocks=tuple(cfg["model"]["num_blocks"]),
        use_illum_field=cfg["model"]["use_illum_field"],
        use_gated_stroke=cfg["model"]["use_gated_stroke"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    with torch.no_grad():
        model.head.weight.mul_(args.head_scale)
        model.head.bias.mul_(args.head_scale)
    print(f"[{tag}] Warm-started from {args.init_from} | head_scale={args.head_scale} | lr={args.lr:.1e} | pure float32")

    criterion = PhysStrokeLoss(
        charbonnier_weight=cfg["loss"]["charbonnier_weight"],
        ssim_weight=cfg["loss"]["ssim_weight"],
        fft_weight=cfg["loss"]["fft_weight"],
        stroke_pol_weight=cfg["loss"]["stroke_pol_weight"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=float(cfg["train"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    csv_f = open(run_dir / "history.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    writer.writerow(["epoch", "lr", "train_loss", "val_psnr", "val_ssim", "val_rmse", "epoch_sec"])

    val_every = 5 if not args.debug_overfit else max(1, args.epochs // 2)
    best_psnr = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_parts = {}
        steps = 0

        for step_idx, batch in enumerate(train_loader):
            x = batch["input"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            loss, parts = criterion(outputs, y)

            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch {epoch} step {step_idx}: {parts}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip_norm"]))
            optimizer.step()

            running_loss += loss.item()
            for k, v in parts.items():
                running_parts[k] = running_parts.get(k, 0.0) + v
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        t_train = time.perf_counter() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        val_psnr = val_ssim = val_rmse = float("nan")
        t_val = 0.0
        if epoch == 1 or epoch % val_every == 0 or epoch == args.epochs:
            tv0 = time.perf_counter()
            metrics = evaluate(model, val_loader, device)
            val_psnr, val_ssim, val_rmse = metrics["psnr"], metrics["ssim"], metrics["rmse"]
            t_val = time.perf_counter() - tv0
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_psnr": best_psnr,
                        "ablation": "A4",
                        "cfg": cfg,
                    },
                    ckpt_dir / "best.pt",
                )

        p_str = " ".join(f"{k}={running_parts[k]/max(1,steps):.3f}" for k in ["charb", "ssim", "fft", "stroke_pol"] if k in running_parts)
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | lr={lr_now:.2e} | loss={avg_loss:.4f} ({p_str}) "
            f"| val_PSNR={val_psnr:.2f} | val_SSIM={val_ssim:.4f} | val_RMSE={val_rmse:.2f} | train={t_train:.1f}s val={t_val:.1f}s"
        )
        writer.writerow([epoch, lr_now, avg_loss, val_psnr, val_ssim, val_rmse, t_train + t_val])
        csv_f.flush()

    csv_f.close()
    print(f"Done! Best val_PSNR={best_psnr:.2f} dB -> {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
