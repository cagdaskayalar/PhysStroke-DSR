"""Phase 2.2 Evaluation: Stage-1 Component Isolation (B1, B2, B3, A1_tv) & Prior Sensitivity (P1, P2).

Evaluates all trained Phase 2.2 checkpoints (`checkpoints_v2/<variant>_seed<S>/last.pt`)
under the identical [0, 1] RGB reflect-pad-to-32 protocol across:
  - SD7K test full (N=760, C=73)
  - SD7K test leakage-free subset (d_min > 8 from train, N=461, C=42)
  - Kligler test (N=28) & Kligler train (N=272)
  - Jung test (N=20) & Jung train (N=67)

Reports PSNR, SSIM (sk_def), AlexNet-LPIPS, and VGG-LPIPS (mean +/- seed std),
and writes `results/eval_v2/phase2_isolation_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lpips
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.models.physstroke_dsr import PhysStrokeDSR


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x


def load_model(ckpt_path: Path, device: torch.device) -> PhysStrokeDSR:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt.get("cfg", {}).get("model", {})
    model = PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", False),
        use_gated_stroke=mcfg.get("use_gated_stroke", False),
        use_illum_prior=mcfg.get("use_illum_prior", None),
        use_mult_head=mcfg.get("use_mult_head", None),
        prior_ds_stride=mcfg.get("prior_ds_stride", 4),
        prior_pool_kernel=mcfg.get("prior_pool_kernel", 5),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_leakage_free_sd7k_stems(audit_npz: Path, test_npz: Path, tau: int = 8) -> set[str] | None:
    if not (audit_npz.exists() and test_npz.exists()):
        return None
    tr_bits = np.load(audit_npz)["gt_phash64"]
    te_data = np.load(test_npz, allow_pickle=True)
    te_bits = te_data["gt_phash64"]
    te_names = [Path(str(n)).stem for n in te_data["fnames"]]
    # Compute min Hamming distance from each test page to all train pages
    tr_u8 = tr_bits.astype(np.uint8)
    te_u8 = te_bits.astype(np.uint8)
    clean_stems = set()
    for i in range(len(te_names)):
        dists = np.count_nonzero(tr_u8 != te_u8[i], axis=1)
        if int(dists.min()) > tau:
            clean_stems.add(te_names[i])
    return clean_stems


@torch.no_grad()
def eval_model_on_split(
    model: PhysStrokeDSR,
    split_dir: str,
    device: torch.device,
    lp_alex,
    lp_vgg,
    clean_stems: set[str] | None = None,
) -> dict:
    ds = PairedShadowDataset(
        split_dir=str(ROOT_DIR / split_dir),
        is_train=False,
        crop_size=None,
        resize_long_side=1024,
        augment=False,
    )
    psnrs, ssims, lpa, lpv = [], [], [], []
    psnrs_c, ssims_c, lpa_c, lpv_c = [], [], [], []

    for i in range(len(ds)):
        item = ds[i]
        stem = item["stem"]
        h, w = int(item["orig_h"]), int(item["orig_w"])
        x = item["input"][:, :h, :w].unsqueeze(0).to(device)
        gt = item["target"][:, :h, :w].numpy().transpose(1, 2, 0).astype(np.float32)

        x_pad = pad_to_multiple(x, 32)
        pred_t = model(x_pad)["pred"][:, :, :h, :w].float().clamp(0.0, 1.0)
        pred = pred_t[0].cpu().numpy().transpose(1, 2, 0).astype(np.float32)

        mse = float(np.mean((pred - gt) ** 2))
        psnr = 100.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))
        ssim = float(skimage_ssim(pred, gt, data_range=1.0, channel_axis=2))

        gt_t = torch.from_numpy(gt.transpose(2, 0, 1)).unsqueeze(0).to(device)
        p_norm = pred_t * 2.0 - 1.0
        g_norm = gt_t * 2.0 - 1.0
        va = float(lp_alex(p_norm, g_norm).item())
        vv = float(lp_vgg(p_norm, g_norm).item())

        psnrs.append(psnr)
        ssims.append(ssim)
        lpa.append(va)
        lpv.append(vv)

        if clean_stems is not None and stem in clean_stems:
            psnrs_c.append(psnr)
            ssims_c.append(ssim)
            lpa_c.append(va)
            lpv_c.append(vv)

    res = {
        "n_pages": len(psnrs),
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "lpips_alex": float(np.mean(lpa)),
        "lpips_vgg": float(np.mean(lpv)),
    }
    if clean_stems is not None and psnrs_c:
        res["leakage_free_tau8"] = {
            "n_pages": len(psnrs_c),
            "psnr": float(np.mean(psnrs_c)),
            "ssim": float(np.mean(ssims_c)),
            "lpips_alex": float(np.mean(lpa_c)),
            "lpips_vgg": float(np.mean(lpv_c)),
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2.2 component isolation checkpoints.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints_v2")
    parser.add_argument("--ckpt-name", type=str, default="last.pt")
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["B1_prior_only", "B2_mult_only", "B3_mult_tv", "A1_tv", "P1_prior_k9", "P2_prior_ds2"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123, 999, 2026])
    parser.add_argument("--out", type=str, default="results/eval_v2/phase2_isolation_summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp_alex = lpips.LPIPS(net="alex").to(device).eval()
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval()

    clean_stems = load_leakage_free_sd7k_stems(
        ROOT_DIR / "results/eval_v2/sd7k_train_gt_phash64.npz",
        (ROOT_DIR / "results/cache_lastpt_npz/cache_sd7k_1024_test.npz" if (ROOT_DIR / "results/cache_lastpt_npz/cache_sd7k_1024_test.npz").exists() else ROOT_DIR / "results/eval_final_lastpt/cache_sd7k_1024_test.npz"),
        tau=8,
    )
    if clean_stems is not None:
        print(f"[INFO] Loaded SD7K leakage-free test subset (d_min > 8): {len(clean_stems)} pages")

    splits = [
        ("sd7k_test", "data/sd7k_1024/test"),
        ("kligler_test", "data/kligler/test"),
        ("kligler_train", "data/kligler/train"),
        ("jung_test", "data/jung/test"),
        ("jung_train", "data/jung/train"),
    ]

    ckpt_root = ROOT_DIR / args.ckpt_dir
    results = {}

    for var in args.variants:
        found_seeds = []
        for sd in args.seeds:
            cp = ckpt_root / f"{var}_seed{sd}" / args.ckpt_name
            if cp.exists():
                found_seeds.append((sd, cp))
        if not found_seeds:
            print(f"[SKIP] No checkpoints found for {var} in {ckpt_root}")
            continue

        var_res = {"seeds": [s for s, _ in found_seeds], "per_seed": {}, "summary": {}}
        for sd, cp in found_seeds:
            print(f"\n[EVAL] {var}_seed{sd} ({cp.name})")
            model = load_model(cp, device)
            sd_res = {}
            for slug, sp_dir in tqdm(splits, desc=f"{var}_s{sd}", leave=False):
                sd_res[slug] = eval_model_on_split(
                    model,
                    sp_dir,
                    device,
                    lp_alex,
                    lp_vgg,
                    clean_stems=(clean_stems if slug == "sd7k_test" else None),
                )
            var_res["per_seed"][str(sd)] = sd_res

        # Aggregate mean +/- std across available seeds
        for slug, _ in splits:
            agg = {}
            for m in ("psnr", "ssim", "lpips_alex", "lpips_vgg"):
                vals = [var_res["per_seed"][str(s)][slug][m] for s, _ in found_seeds]
                agg[m] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }
            if slug == "sd7k_test" and "leakage_free_tau8" in var_res["per_seed"][str(found_seeds[0][0])][slug]:
                agg_c = {}
                for m in ("psnr", "ssim", "lpips_alex", "lpips_vgg"):
                    vals = [var_res["per_seed"][str(s)][slug]["leakage_free_tau8"][m] for s, _ in found_seeds]
                    agg_c[m] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }
                agg["leakage_free_tau8"] = agg_c
            var_res["summary"][slug] = agg

        results[var] = var_res

    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n================ PHASE 2.2 ISOLATION SUMMARY (last.pt) ================")
    for var, vr in results.items():
        k = len(vr["seeds"])
        s7 = vr["summary"]["sd7k_test"]
        jt = vr["summary"]["jung_test"]
        jr = vr["summary"]["jung_train"]
        kr = vr["summary"]["kligler_train"]
        lf = s7.get("leakage_free_tau8")
        lf_str = f" | SD7K-clean PSNR={lf['psnr']['mean']:.2f}, SSIM={lf['ssim']['mean']:.4f}" if lf else ""
        print(
            f"{var:14s} (k={k}) | SD7K: PSNR={s7['psnr']['mean']:.2f}+/-{s7['psnr']['std']:.2f}, "
            f"SSIM={s7['ssim']['mean']:.4f}, LPvgg={s7['lpips_vgg']['mean']:.4f}{lf_str}"
        )
        print(
            f"               | Jung-te: PSNR={jt['psnr']['mean']:.2f}, SSIM={jt['ssim']['mean']:.4f} | "
            f"Jung-tr: PSNR={jr['psnr']['mean']:.2f}, SSIM={jr['ssim']['mean']:.4f} | "
            f"Klig-tr: LPvgg={kr['lpips_vgg']['mean']:.4f}"
        )
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
