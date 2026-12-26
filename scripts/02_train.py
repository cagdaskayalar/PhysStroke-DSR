"""Unified Training & Ablation Runner (A0-A4) for PhysStroke-DSR."""
import argparse
import csv
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

# Ensure project root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.losses.physstroke_loss import PhysStrokeLoss
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR

ABLATION_PRESETS = {
    "A0": {"use_illum_field": False, "use_gated_stroke": False, "fft_weight": 0.0,  "stroke_pol_weight": 0.0,  "ssim_weight": 0.0},
    "A0_ssim": {"use_illum_field": False, "use_gated_stroke": False, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "ssim_weight": 0.2},
    "A1": {"use_illum_field": True,  "use_gated_stroke": False, "fft_weight": 0.0,  "stroke_pol_weight": 0.0,  "ssim_weight": 0.2},
    "A2": {"use_illum_field": True,  "use_gated_stroke": True,  "fft_weight": 0.0,  "stroke_pol_weight": 0.0,  "ssim_weight": 0.2},
    "A3": {"use_illum_field": True,  "use_gated_stroke": True,  "fft_weight": 0.05, "stroke_pol_weight": 0.0,  "ssim_weight": 0.2},
    "A4": {"use_illum_field": True,  "use_gated_stroke": True,  "fft_weight": 0.05, "stroke_pol_weight": 0.10, "ssim_weight": 0.2},
}



class InMemoryDataset(torch.utils.data.Dataset):
    """Preload small debug subsets into RAM to eliminate disk/resize overhead."""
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


def save_preview_grid(inp: torch.Tensor, pred: torch.Tensor, gt: torch.Tensor, out_path: Path):
    def to_u8(t):
        arr = (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return arr

    trip = np.concatenate([to_u8(inp), to_u8(pred), to_u8(gt)], axis=1)
    Image.fromarray(trip).save(out_path)


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, preview_dir: Path = None, epoch: int = 0):
    model.eval()
    psnrs, ssims, rmses = [], [], []
    saved_preview = False

    for batch in loader:
        x = batch["input"].to(device, non_blocking=True)
        y = batch["target"]  # (1, 3, H, W)
        orig_h = int(batch["orig_h"][0])
        orig_w = int(batch["orig_w"][0])

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=False):
            out = model(x)["pred"]

        pred = out[0, :, :orig_h, :orig_w].float().clamp(0, 1).cpu()
        gt = y[0].float().clamp(0, 1)

        if preview_dir is not None and not saved_preview:
            preview_dir.mkdir(parents=True, exist_ok=True)
            inp_crop = x[0, :, :orig_h, :orig_w].float().cpu()
            save_preview_grid(inp_crop, pred, gt, preview_dir / f"epoch_{epoch:03d}_{batch['stem'][0]}.jpg")
            saved_preview = True

        m = compute_pair_metrics(pred.permute(1, 2, 0).numpy(), gt.permute(1, 2, 0).numpy())
        psnrs.append(m["psnr"])
        ssims.append(m["ssim"])
        rmses.append(m["rmse"])

    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),  
        "rmse": float(np.mean(rmses)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train PhysStroke-DSR on SD7K.")
    parser.add_argument("--config", type=str, default="configs/base_sd7k.yaml")
    parser.add_argument("--ablation", type=str, choices=list(ABLATION_PRESETS.keys()), default="A4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--debug-overfit", type=int, default=None, help="Run fast sanity check on N images")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None, help="Override SD7K root (e.g. data/sd7k_1024)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Apply ablation preset overrides
    preset = ABLATION_PRESETS[args.ablation]
    cfg["model"]["use_illum_field"] = preset["use_illum_field"]
    cfg["model"]["use_gated_stroke"] = preset["use_gated_stroke"]
    cfg["loss"]["fft_weight"] = preset["fft_weight"]
    cfg["loss"]["stroke_pol_weight"] = preset["stroke_pol_weight"]
    cfg["loss"]["ssim_weight"] = preset["ssim_weight"]

    epochs = args.epochs or cfg["train"]["epochs"]
    batch_size = args.batch_size or cfg["train"]["batch_size"]
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if cfg["hardware"].get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16

    tag = f"{args.ablation}_seed{args.seed}" + (f"_debug{args.debug_overfit}" if args.debug_overfit else "")
    run_dir = Path(cfg["experiment"]["output_dir"]) / tag
    ckpt_dir = Path(cfg["experiment"]["checkpoint_dir"]) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sd7k_root = Path(args.data_dir) if args.data_dir else (Path("data/sd7k_1024") if Path("data/sd7k_1024/train").exists() else Path(cfg["data"]["sd7k_root"]))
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
        print("Preloading debug subset into RAM once...")
        train_ds = InMemoryDataset(train_ds)
        val_ds = InMemoryDataset(val_ds)
    num_workers = 0 if args.debug_overfit else cfg["hardware"]["num_workers"]
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = PhysStrokeDSR(
        base_channels=cfg["model"]["base_channels"],
        num_blocks=tuple(cfg["model"]["num_blocks"]),
        use_illum_field=cfg["model"]["use_illum_field"],
        use_gated_stroke=cfg["model"]["use_gated_stroke"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{tag}] Model params: {n_params:.2f}M | Train pairs: {len(train_ds)} | Val pairs: {len(val_ds)} | Device: {device}")

    criterion = PhysStrokeLoss(
        charbonnier_weight=cfg["loss"]["charbonnier_weight"],
        ssim_weight=cfg["loss"]["ssim_weight"],
        fft_weight=cfg["loss"]["fft_weight"],
        stroke_pol_weight=cfg["loss"]["stroke_pol_weight"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(cfg["train"]["min_lr"])
    )

    start_epoch = 1
    best_psnr = -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_psnr = ckpt.get("best_psnr", -1.0)
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_psnr={best_psnr:.2f})")

    csv_path = run_dir / "history.csv"
    write_header = not csv_path.exists()
    csv_f = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    if write_header:
        writer.writerow(["epoch", "lr", "train_loss", "val_psnr", "val_ssim", "val_rmse", "epoch_sec"])

    val_every = 5 if not args.debug_overfit else max(1, epochs // 5)

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_parts = {}
        steps = 0

        for batch in train_loader:
            x = batch["input"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=False):
                outputs = model(x)
                loss, parts = criterion(outputs, y)

            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch {epoch}, step {steps}!")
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
        if epoch == 1 or epoch % val_every == 0 or epoch == epochs:
            tv0 = time.perf_counter()
            metrics = evaluate(model, val_loader, device, amp_dtype, preview_dir=run_dir / "previews", epoch=epoch)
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
                        "ablation": args.ablation,
                        "cfg": cfg,
                    },
                    ckpt_dir / "best.pt",
                )

        p_str = " ".join(f"{k}={running_parts[k]/max(1,steps):.3f}" for k in ["charb", "ssim", "fft", "stroke_pol"] if k in running_parts)
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | lr={lr_now:.2e} | loss={avg_loss:.4f} ({p_str}) "
            f"| val_PSNR={val_psnr:.2f} | val_SSIM={val_ssim:.4f} | val_RMSE={val_rmse:.2f} | train={t_train:.1f}s val={t_val:.1f}s"
        )
        writer.writerow([epoch, f"{lr_now:.6e}", f"{avg_loss:.6f}", f"{val_psnr:.4f}", f"{val_ssim:.5f}", f"{val_rmse:.4f}", f"{t_train + t_val:.2f}"])
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_psnr": best_psnr,
                "ablation": args.ablation,
                "cfg": cfg,
            },
            ckpt_dir / "last.pt",
        )
        csv_f.flush()

    csv_f.close()
    print(f"Done! Best Val PSNR: {best_psnr:.2f} dB | Best checkpoint: {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
