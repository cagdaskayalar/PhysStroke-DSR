"""Unified Leakage-Free Training & Ablation Runner for PhysStroke-DSR (v2.0).

Phase 2.1 + 2.2 + 2.3 + 2.4 upgrades:
  - Enforces leakage-free validation by default via `--val-manifest`
    (`results/eval_v2/sd7k_train_val_split_phash8.json`), partitioning SD7K `train`
    into pHash-disjoint `train_sub` (~90% docs) and `val_sub` (~10% docs).
    SD7K/test is NEVER accessed during training.
  - Saves BOTH `best.pt` (selected strictly on `val_sub` PSNR) and `last.pt`
    (final epoch) with complete model/loss/manifest metadata.
  - Supports full Phase 2.2 component isolation presets (`B1_prior_only`,
    `B2_mult_only`, `B3_mult_tv`, `A1_tv`, `P1_prior_k9`, `P2_prior_ds2`),
    Phase 2.3 Stage-2 presets (`A2`, `A3`, `A2_pol_only`, `A4`), and Phase 2.4
    crop-scale / fine-tuning (`--crop-size 512`, `--grad-accum 2`, `--init-from`,
    `--lr`).
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.losses.physstroke_loss import PhysStrokeLoss
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR

ABLATION_PRESETS = {
    # Core v1.0 variants
    "A0": {
        "use_illum_prior": False, "use_mult_head": False, "use_gated_stroke": False,
        "ssim_weight": 0.0, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "A0_ssim": {
        "use_illum_prior": False, "use_mult_head": False, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "A1": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "A2": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": True,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "A3": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": True,
        "ssim_weight": 0.10, "fft_weight": 0.02, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "A4": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": True,
        "ssim_weight": 0.10, "fft_weight": 0.02, "stroke_pol_weight": 0.03, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    # Phase 2.2: Stage-1 component isolation + prior sensitivity
    "B1_prior_only": {
        "use_illum_prior": True, "use_mult_head": False, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "B2_mult_only": {
        "use_illum_prior": False, "use_mult_head": True, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "B3_mult_tv": {
        "use_illum_prior": False, "use_mult_head": True, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.01,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "A1_tv": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.01,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
    "P1_prior_k9": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 9,
    },
    "P2_prior_ds2": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": False,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.0, "illum_tv_weight": 0.0,
        "prior_ds_stride": 2, "prior_pool_kernel": 5,
    },
    # Phase 2.3: Stage-2 StrokePolarityLoss isolation (no FFT)
    "A2_pol_only": {
        "use_illum_prior": True, "use_mult_head": True, "use_gated_stroke": True,
        "ssim_weight": 0.10, "fft_weight": 0.0, "stroke_pol_weight": 0.03, "illum_tv_weight": 0.0,
        "prior_ds_stride": 4, "prior_pool_kernel": 5,
    },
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
        return (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    trip = np.concatenate([to_u8(inp), to_u8(pred), to_u8(gt)], axis=1)
    Image.fromarray(trip).save(out_path)


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, preview_dir: Path = None, epoch: int = 0):
    model.eval()
    psnrs, ssims, rmses = [], [], []
    saved_preview = False

    for batch in loader:
        x = batch["input"].to(device, non_blocking=True)
        y = batch["target"]
        orig_h = int(batch["orig_h"][0])
        orig_w = int(batch["orig_w"][0])

        with torch.amp.autocast(
            "cuda",
            dtype=(amp_dtype or torch.float16),
            enabled=(amp_dtype is not None and device.type == "cuda"),
        ):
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
    parser = argparse.ArgumentParser(description="Leakage-free PhysStroke-DSR training runner (v2.0).")
    parser.add_argument("--config", type=str, default="configs/v2_phase2_256.yaml")
    parser.add_argument("--ablation", type=str, choices=list(ABLATION_PRESETS.keys()), default="B1_prior_only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=None, help="Override initial learning rate (e.g. for fine-tuning).")
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None, help="Override val_every_epochs.")
    parser.add_argument("--val-manifest", type=str, default=None, help="Path to pHash-disjoint train/val split JSON.")
    parser.add_argument("--debug-overfit", type=int, default=None, help="Run fast sanity check on N images.")
    parser.add_argument("--resume", type=str, default=None, help="Resume full state (model+optimizer+scheduler+epoch).")
    parser.add_argument("--init-from", type=str, default=None, help="Load model weights only for fine-tuning (fresh optimizer/scheduler).")
    parser.add_argument("--data-dir", type=str, default=None, help="Override SD7K root (e.g. data/sd7k_1024).")
    parser.add_argument("--tag-suffix", type=str, default="", help="Optional suffix appended to run/checkpoint tag.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    preset = ABLATION_PRESETS[args.ablation]
    cfg["model"]["use_illum_prior"] = preset["use_illum_prior"]
    cfg["model"]["use_mult_head"] = preset["use_mult_head"]
    cfg["model"]["use_illum_field"] = preset["use_illum_prior"] and preset["use_mult_head"]
    cfg["model"]["use_gated_stroke"] = preset["use_gated_stroke"]
    cfg["model"]["prior_ds_stride"] = preset["prior_ds_stride"]
    cfg["model"]["prior_pool_kernel"] = preset["prior_pool_kernel"]
    cfg["loss"]["ssim_weight"] = preset["ssim_weight"]
    cfg["loss"]["fft_weight"] = preset["fft_weight"]
    cfg["loss"]["stroke_pol_weight"] = preset["stroke_pol_weight"]
    cfg["loss"]["illum_tv_weight"] = preset["illum_tv_weight"]

    if args.crop_size is not None:
        cfg["data"]["train_crop_size"] = int(args.crop_size)
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.grad_accum is not None:
        cfg["train"]["grad_accum_steps"] = int(args.grad_accum)
    if args.val_every is not None:
        cfg["train"]["val_every_epochs"] = int(args.val_every)

    epochs = args.epochs or int(cfg["train"]["epochs"])
    batch_size = args.batch_size or int(cfg["train"]["batch_size"])
    grad_accum = max(1, int(cfg["train"].get("grad_accum_steps", 1)))
    cfg["train"]["epochs"] = epochs
    cfg["train"]["batch_size"] = batch_size
    cfg["train"]["grad_accum_steps"] = grad_accum
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    amp_mode = cfg["hardware"].get("amp_dtype", "float32")
    use_amp = (device.type == "cuda") and (amp_mode in ("float16", "bfloat16"))
    amp_dtype = torch.bfloat16 if amp_mode == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_mode == "float16"))

    suffix = f"_{args.tag_suffix}" if args.tag_suffix else ""
    tag = f"{args.ablation}_seed{args.seed}{suffix}" + (f"_debug{args.debug_overfit}" if args.debug_overfit else "")
    run_dir = Path(cfg["experiment"]["output_dir"]) / tag
    ckpt_dir = Path(cfg["experiment"]["checkpoint_dir"]) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sd7k_root = (
        Path(args.data_dir)
        if args.data_dir
        else (Path("data/sd7k_1024") if Path("data/sd7k_1024/train").exists() else Path(cfg["data"]["sd7k_root"]))
    )

    # STRICT LEAKAGE-FREE SPLIT: train_sub and val_sub come strictly from SD7K/train
    manifest_rel = args.val_manifest or cfg["data"].get(
        "val_manifest", "results/eval_v2/sd7k_train_val_split_phash8.json"
    )
    manifest_path = Path(manifest_rel)
    if not manifest_path.is_absolute():
        manifest_path = ROOT_DIR / manifest_path

    if args.debug_overfit:
        train_stems = None
        val_stems = None
    else:
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Leakage-free validation manifest not found: {manifest_path}. "
                "Run Phase 1.1 (scripts/20_audit_phash_leakage_and_clusters.py) first."
            )
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        train_stems = {Path(x).stem for x in manifest["train_fnames"]}
        val_stems = {Path(x).stem for x in manifest["val_fnames"]}
        assert train_stems.isdisjoint(val_stems), "Train and val stems must be strictly disjoint!"
        cfg["data"]["val_manifest_used"] = str(manifest_path.relative_to(ROOT_DIR)) if manifest_path.is_relative_to(ROOT_DIR) else str(manifest_path)

    train_split_dir = str(sd7k_root / "train")
    train_ds = PairedShadowDataset(
        split_dir=train_split_dir,
        is_train=True,
        crop_size=cfg["data"]["train_crop_size"],
        resize_long_side=cfg["data"].get("eval_max_side", 1024),
        augment=not bool(args.debug_overfit),
        max_samples=args.debug_overfit,
        seed=args.seed,
        allowed_stems=train_stems,
    )
    val_ds = PairedShadowDataset(
        split_dir=train_split_dir,  # NEVER touches SD7K/test
        is_train=False,
        crop_size=None,
        resize_long_side=cfg["data"].get("eval_max_side", 1024),
        augment=False,
        max_samples=min(16, args.debug_overfit) if args.debug_overfit else None,
        seed=args.seed,
        allowed_stems=val_stems,
    )

    if args.debug_overfit:
        print("Preloading debug subset into RAM once...")
        train_ds = InMemoryDataset(train_ds)
        val_ds = InMemoryDataset(val_ds)

    num_workers = 0 if args.debug_overfit else int(cfg["hardware"]["num_workers"])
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
        use_illum_prior=cfg["model"]["use_illum_prior"],
        use_mult_head=cfg["model"]["use_mult_head"],
        prior_ds_stride=cfg["model"]["prior_ds_stride"],
        prior_pool_kernel=cfg["model"]["prior_pool_kernel"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[{tag}] Params={n_params:.2f}M | prior={cfg['model']['use_illum_prior']} "
        f"(ds={cfg['model']['prior_ds_stride']}, k={cfg['model']['prior_pool_kernel']}) | "
        f"mult_head={cfg['model']['use_mult_head']} | tv={cfg['loss']['illum_tv_weight']} | "
        f"gate={cfg['model']['use_gated_stroke']} | fft={cfg['loss']['fft_weight']} | "
        f"pol={cfg['loss']['stroke_pol_weight']} | crop={cfg['data']['train_crop_size']} | "
        f"bs={batch_size}x{grad_accum} | lr={float(cfg['train']['lr']):.1e} | dtype={amp_mode}"
    )
    print(
        f"[LEAKAGE-FREE] Train pairs={len(train_ds)} | Internal pHash-disjoint Val pairs={len(val_ds)} "
        f"(zero SD7K/test access) | Device={device}"
    )

    criterion = PhysStrokeLoss(
        charbonnier_weight=cfg["loss"]["charbonnier_weight"],
        ssim_weight=cfg["loss"]["ssim_weight"],
        fft_weight=cfg["loss"]["fft_weight"],
        stroke_pol_weight=cfg["loss"]["stroke_pol_weight"],
        illum_tv_weight=cfg["loss"].get("illum_tv_weight", 0.0),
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
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model"])
        cfg["train"]["init_from"] = str(args.init_from)
        print(f"[INIT-FROM] Loaded model weights from {args.init_from} (fresh AdamW lr={float(cfg['train']['lr']):.2e})")
    elif args.resume:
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

    val_every = int(cfg["train"].get("val_every_epochs", 5)) if not args.debug_overfit else max(1, epochs // 5)

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_parts = {}
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        num_batches = len(train_loader)
        for b_idx, batch in enumerate(train_loader, start=1):
            x = batch["input"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(x)
                loss, parts = criterion(outputs, y)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()

            if (b_idx % grad_accum == 0) or (b_idx == num_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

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
            metrics = evaluate(
                model,
                val_loader,
                device,
                amp_dtype if use_amp else None,
                preview_dir=run_dir / "previews",
                epoch=epoch,
            )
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
                        "seed": args.seed,
                        "cfg": cfg,
                    },
                    ckpt_dir / "best.pt",
                )

        if epoch == epochs or epoch % val_every == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                    "ablation": args.ablation,
                    "seed": args.seed,
                    "cfg": cfg,
                },
                ckpt_dir / "last.pt",
            )

        p_str = " ".join(
            f"{k}={running_parts[k]/max(1,steps):.3f}"
            for k in ["charb", "ssim", "illum_tv", "fft", "stroke_pol"]
            if k in running_parts
        )
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | lr={lr_now:.2e} | loss={avg_loss:.4f} ({p_str}) "
            f"| val_PSNR={val_psnr:.2f} | val_SSIM={val_ssim:.4f} | val_RMSE={val_rmse:.2f} "
            f"| train={t_train:.1f}s val={t_val:.1f}s"
        )
        writer.writerow(
            [
                epoch,
                f"{lr_now:.6e}",
                f"{avg_loss:.6f}",
                f"{val_psnr:.4f}",
                f"{val_ssim:.5f}",
                f"{val_rmse:.4f}",
                f"{t_train + t_val:.2f}",
            ]
        )
        csv_f.flush()

    csv_f.close()
    print(f"Done! Best Internal Val PSNR: {best_psnr:.2f} dB | Saved: {ckpt_dir / 'best.pt'} & {ckpt_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
