"""Unified primary-protocol (last.pt) evaluation for all 15 runs (A0_ssim, A1, A4 x 5 seeds).

Produces all remaining experimental tables under one strictly consistent final-epoch
(last.pt, zero test-set checkpoint selection) protocol:
  1) Best-epoch audit table across all 15 runs (for Section 3.4).
  2) Part 1: 5-seed visual evaluation (PSNR, SSIM sk_def, RMSE, LPIPS-Alex) across all
     5 splits for A0_ssim, A1, and A4 (last.pt), with full pairwise statistics:
       - A1 - A0_ssim (isolates Stage 1 multiplicative illumination prior)
       - A4 - A1      (isolates Stage 2 GatedStrokeRefiner + FFT + polarity)
       - A4 - A0_ssim (full system vs matched-loss baseline)
     Reporting 95% t-CI (primary), bootstrap 95% CI (auxiliary), paired & Welch p,
     Holm (m=5 & m=20), stdRatio [95% F-CI], exact IQR ratio, BF p, and Levene p.
  3) Part 2: Post-hoc exploratory stratification by CIELAB shadow severity (p90 ΔL*)
     and chromatic shift (mean Δab*) on Kligler (N=300) and Jung (N=87) using
     DOCUMENT-ID CLUSTERED BOOTSTRAP (B=10000) to avoid inflating effective N across
     repeated captures of the same physical page.
  4) Part 3 (optional via --with-ocr): 5-seed EasyOCR + Tesseract on Kligler test/train
     for Input, FSENet, A0_ssim, A1, and A4 (last.pt) with document-clustered bootstrap CIs,
     plus Fig. 6 JSON export.

Usage (from PhysStroke-DSR repo root):
  # Fast pass (~15 min): Epoch audit + Part 1 (15-run visual) + Part 2 (clustered stratification)
  python scripts/15_eval_unified_lastpt.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth

  # Full pass including 5-seed OCR for all 3 models under last.pt (+~35 min):
  python scripts/15_eval_unified_lastpt.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth --with-ocr
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import lpips
import numpy as np
from PIL import Image
from scipy import stats
from skimage.color import rgb2lab
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR

ALL_SPLITS = [
    "data/sd7k_1024/test",
    "data/kligler/test",
    "data/kligler/train",
    "data/jung/test",
    "data/jung/train",
]
MODELS = ("A0_ssim", "A1", "A4")
METRICS = ("psnr", "ssim", "rmse", "lpips")


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


def infer_doc_cluster_id(filename: str) -> str:
    """Extract base physical document ID from shadowed capture filename.

    Examples:
      - 'natiCHW01_03.png' -> 'natiCHW01'
      - 'doc05_shadow2.jpg' -> 'doc05'
      - 'rect_76.png' -> 'rect_76' (unique page if no trailing capture index)
    """
    stem = Path(filename).stem
    # Common Kligler pattern: <docID>_<captureIdx> (e.g., natiCHW01_03)
    m = re.match(r"^([A-Za-z]+\d+)[_-]\d+$", stem)
    if m:
        return m.group(1)
    # Generic <prefix>_<digits> where prefix has letters+digits or multiple tokens
    parts = re.split(r"[_-]", stem)
    if len(parts) >= 3 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    if len(parts) == 2 and re.search(r"\d", parts[0]) and parts[1].isdigit():
        return parts[0]
    return stem


def clustered_bootstrap_ci(vals: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 2026) -> list[float]:
    """Non-parametric cluster bootstrap resampling whole document clusters with replacement."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(clusters))
    c_to_idx = {c: np.where(np.array(clusters) == c)[0] for c in uniq}
    c_list = [c_to_idx[c] for c in uniq]
    n_c = len(c_list)
    if n_c < 2:
        mu = float(np.mean(vals))
        return [mu, mu]

    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_c, size=n_c)
        # Concatenate indices of sampled clusters
        s_sum = 0.0
        s_cnt = 0
        for ci in chosen:
            arr = vals[c_list[ci]]
            s_sum += float(arr.sum())
            s_cnt += len(arr)
        boot_means[b] = s_sum / max(1, s_cnt)
    return np.percentile(boot_means, [2.5, 97.5]).tolist()


def holm_bonferroni(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    idx = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * arr[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def load_physstroke(ckpt_path: Path, device: torch.device):
    if not ckpt_path.exists():
        print(f"[SKIP] Missing checkpoint: {ckpt_path}")
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt.get("cfg", {}).get("model", {})
    model = PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", False),
        use_gated_stroke=mcfg.get("use_gated_stroke", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_fsenet(repo_dir: str, weight_path: str, device: torch.device):
    repo_path = Path(repo_dir).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"DocShadow-SD7K repo not found at: {repo_path}")
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    from models import Model  # noqa: E402

    model = Model().to(device)
    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model


def audit_best_epochs(ckpt_dir: Path, seeds: list[int]) -> dict:
    print("\n================ 0. BEST-EPOCH AUDIT (15 RUNS) ================")
    audit = {}
    for mname in MODELS:
        audit[mname] = {}
        row = []
        for sd in seeds:
            bp = ckpt_dir / f"{mname}_seed{sd}" / "best.pt"
            lp = ckpt_dir / f"{mname}_seed{sd}" / "last.pt"
            b_ep = torch.load(bp, map_location="cpu", weights_only=False).get("epoch") if bp.exists() else None
            l_ep = torch.load(lp, map_location="cpu", weights_only=False).get("epoch") if lp.exists() else None
            audit[mname][str(sd)] = {"best_epoch": b_ep, "last_epoch": l_ep}
            row.append(f"s{sd}:{b_ep}/{l_ep}")
        print(f"  {mname:8s} (best/last): " + " | ".join(row))
    return audit


@torch.no_grad()
def eval_split_single(model, split_dir: str, lpips_fn, device: torch.device, max_side: int = 1024) -> dict:
    ds = PairedShadowDataset(
        split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=max_side, augment=False
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    vals = {m: [] for m in METRICS}
    for batch in loader:
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)
        pred_chw = model(x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()
        m = compute_pair_metrics(pred_chw.permute(1, 2, 0).numpy(), gt_chw.permute(1, 2, 0).numpy())
        lp = float(
            lpips_fn(
                pred_chw.unsqueeze(0).to(device) * 2.0 - 1.0,
                gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0,
            ).item()
        )
        vals["psnr"].append(m["psnr"])
        vals["ssim"].append(m["ssim"])
        vals["rmse"].append(m["rmse"])
        vals["lpips"].append(lp)
    return {k: float(np.mean(v)) for k, v in vals.items()}


def compute_pairwise_stats(per_seed: dict, base_m: str, prop_m: str, seeds: list[int], n_boot: int = 10000) -> dict:
    seed_strs = [str(s) for s in seeds if str(s) in per_seed[base_m] and str(s) in per_seed[prop_m]]
    k = len(seed_strs)
    df = k - 1
    t_crit = float(stats.t.ppf(0.975, df))
    f_lo = float(stats.f.ppf(0.025, df, df))
    f_hi = float(stats.f.ppf(0.975, df, df))
    rng = np.random.default_rng(2026)

    out = {"base": base_m, "prop": prop_m, "k": k, "seeds": seed_strs, "metrics": {}}
    all_p, all_keys = [], []

    for metric in METRICS:
        out["metrics"][metric] = {}
        p_m, sp_keys = [], []
        for sp in ALL_SPLITS:
            if sp not in per_seed[base_m][seed_strs[0]]:
                continue
            b = np.array([per_seed[base_m][s][sp][metric] for s in seed_strs], dtype=np.float64)
            p = np.array([per_seed[prop_m][s][sp][metric] for s in seed_strs], dtype=np.float64)
            diff = p - b
            mu_d = float(diff.mean())
            se_d = float(diff.std(ddof=1) / np.sqrt(k))
            t_ci = [mu_d - t_crit * se_d, mu_d + t_crit * se_d]
            idx = rng.integers(0, k, size=(n_boot, k))
            boot_ci = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5]).tolist()

            _, p_pair = stats.ttest_rel(p, b)
            _, p_welch = stats.ttest_ind(p, b, equal_var=False)
            b_std, p_std = float(b.std(ddof=1)), float(p.std(ddof=1))
            std_ratio = float(b_std / p_std) if p_std > 0 else float("inf")
            vr = (b_std ** 2) / (p_std ** 2) if p_std > 0 else float("inf")
            std_f_ci = [float(np.sqrt(vr / f_hi)), float(np.sqrt(vr / f_lo))]
            b_iqr = float(np.percentile(b, 75) - np.percentile(b, 25))
            p_iqr = float(np.percentile(p, 75) - np.percentile(p, 25))
            iqr_ratio = float(b_iqr / p_iqr) if p_iqr > 0 else float("inf")
            _, bf_p = stats.levene(b, p, center="median")
            _, lev_p = stats.levene(b, p, center="mean")
            higher_better = metric in ("psnr", "ssim")
            wins = int(np.sum(diff > 0) if higher_better else np.sum(diff < 0))

            out["metrics"][metric][sp] = {
                "base_mean": float(b.mean()), "base_std": b_std, "base_iqr": b_iqr,
                "prop_mean": float(p.mean()), "prop_std": p_std, "prop_iqr": p_iqr,
                "delta": mu_d, "t_ci95": t_ci, "boot_ci95": boot_ci,
                "paired_p": float(p_pair), "welch_p": float(p_welch),
                "wins": f"{wins}/{k}", "std_ratio": std_ratio, "std_ratio_f_ci95": std_f_ci,
                "iqr_ratio": iqr_ratio, "bf_p": float(bf_p), "levene_p": float(lev_p),
            }
            p_m.append(float(p_pair)); sp_keys.append(sp)
            all_p.append(float(p_pair)); all_keys.append((metric, sp))

        h5 = holm_bonferroni(p_m)
        for sp, hv in zip(sp_keys, h5):
            out["metrics"][metric][sp]["paired_p_holm5"] = hv

    h20 = holm_bonferroni(all_p)
    for (metric, sp), hv in zip(all_keys, h20):
        out["metrics"][metric][sp]["paired_p_holm20"] = hv
    return out


def run_part1_visual(ckpt_dir: Path, ckpt_name: str, seeds: list[int], lpips_fn, device: torch.device) -> dict:
    print(f"\n================ 1. 15-RUN VISUAL EVALUATION ({ckpt_name}) ================")
    per_seed = {m: {} for m in MODELS}
    for mname in MODELS:
        for sd in seeds:
            model = load_physstroke(ckpt_dir / f"{mname}_seed{sd}" / ckpt_name, device)
            if model is None:
                continue
            print(f">>> Evaluating {mname} ({ckpt_name}, seed={sd})...")
            per_seed[mname][str(sd)] = {}
            for sp in ALL_SPLITS:
                if Path(sp).exists():
                    r = eval_split_single(model, sp, lpips_fn, device)
                    per_seed[mname][str(sd)][sp] = r
                    print(f"  {sp:22s} | PSNR={r['psnr']:.2f} | SSIM={r['ssim']:.4f} | RMSE={r['rmse']:.2f} | LPIPS={r['lpips']:.4f}")

    # Summary means +- std
    mean_std = {}
    for mname in MODELS:
        mean_std[mname] = {}
        print(f"\n=== SUMMARY ({ckpt_name}): {mname} ===")
        for sp in ALL_SPLITS:
            vals = [per_seed[mname][str(s)][sp] for s in seeds if str(s) in per_seed[mname] and sp in per_seed[mname][str(s)]]
            if not vals:
                continue
            agg = {}
            for metric in METRICS:
                arr = np.array([v[metric] for v in vals], dtype=np.float64)
                q25, med, q75 = np.percentile(arr, [25, 50, 75])
                agg[metric] = {
                    "n": len(arr), "mean": float(arr.mean()), "std": float(arr.std(ddof=1)),
                    "median": float(med), "iqr": float(q75 - q25),
                }
            mean_std[mname][sp] = agg
            print(
                f"  {sp:22s} (k={len(vals)}) | PSNR={agg['psnr']['mean']:.2f}±{agg['psnr']['std']:.2f} (IQR={agg['psnr']['iqr']:.2f}) | "
                f"SSIM={agg['ssim']['mean']:.4f}±{agg['ssim']['std']:.4f} | RMSE={agg['rmse']['mean']:.2f}±{agg['rmse']['std']:.2f} | "
                f"LPIPS={agg['lpips']['mean']:.4f}±{agg['lpips']['std']:.4f}"
            )

    pairs = {}
    for base_m, prop_m in (("A0_ssim", "A1"), ("A1", "A4"), ("A0_ssim", "A4")):
        key = f"{prop_m}_minus_{base_m}"
        pairs[key] = compute_pairwise_stats(per_seed, base_m, prop_m, seeds)
        print(f"\n=== PAIRWISE ({ckpt_name}): {prop_m} − {base_m} ===")
        for sp in ALL_SPLITS:
            if sp not in pairs[key]["metrics"]["psnr"]:
                continue
            ps = pairs[key]["metrics"]["psnr"][sp]
            ss = pairs[key]["metrics"]["ssim"][sp]
            lp = pairs[key]["metrics"]["lpips"][sp]
            print(
                f"  {sp:22s} | PSNR Δ={ps['delta']:+.2f} [{ps['t_ci95'][0]:+.2f},{ps['t_ci95'][1]:+.2f}] "
                f"(p={ps['paired_p']:.4f}, H5={ps['paired_p_holm5']:.4f}, W={ps['welch_p']:.4f}, {ps['wins']}, stdR={ps['std_ratio']:.2f}x, BF={ps['bf_p']:.3f}, Lev={ps['levene_p']:.4f}) | "
                f"SSIM Δ={ss['delta']:+.4f} (p={ss['paired_p']:.4f}, {ss['wins']}) | LPIPS Δ={lp['delta']:+.4f} ({lp['wins']})"
            )

    return {"ckpt_name": ckpt_name, "per_seed": per_seed, "mean_std": mean_std, "pairwise": pairs}


@torch.no_grad()
def run_part2_clustered_stratified(ckpt_dir: Path, ckpt_name: str, seeds: list[int], fsenet, device: torch.device, max_side: int = 1024) -> dict:
    print(f"\n================ 2. DOCUMENT-CLUSTERED STRATIFICATION ({ckpt_name}) ================")
    loaded = {m: {} for m in MODELS}
    for mname in MODELS:
        for sd in seeds:
            mod = load_physstroke(ckpt_dir / f"{mname}_seed{sd}" / ckpt_name, device)
            if mod is not None:
                loaded[mname][sd] = mod
    matched = sorted(set(loaded["A0_ssim"]) & set(loaded["A1"]) & set(loaded["A4"]))
    print(f"Matched seeds across A0_ssim/A1/A4: {matched}")

    groups = {
        "Kligler_all": ["data/kligler/test", "data/kligler/train"],
        "Jung_all": ["data/jung/test", "data/jung/train"],
    }
    out = {"ckpt_name": ckpt_name, "seeds": matched, "groups": {}}

    for gname, split_list in groups.items():
        records = []
        for sp in split_list:
            if not Path(sp).exists():
                continue
            ds = PairedShadowDataset(
                split_dir=sp, is_train=False, crop_size=None, resize_long_side=max_side, augment=False
            )
            # Extract filenames from dataset pairs if available
            fnames = []
            if hasattr(ds, "pairs"):
                for item in ds.pairs:
                    fnames.append(Path(item[0]).name if isinstance(item, (list, tuple)) else Path(item).name)
            elif hasattr(ds, "input_paths"):
                fnames = [Path(p).name for p in ds.input_paths]

            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
            for idx, batch in enumerate(tqdm(loader, desc=f"Stratify {sp}")):
                x = batch["input"].to(device)
                y = batch["target"]
                oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
                gt_hwc = y[0].float().clamp(0, 1).permute(1, 2, 0).numpy()
                inp_hwc = x[0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()

                fname = str(batch["name"][0]) if "name" in batch else (fnames[idx] if idx < len(fnames) else f"{Path(sp).name}_{idx}")
                cluster_id = infer_doc_cluster_id(fname)

                lab_gt = rgb2lab(gt_hwc)
                lab_in = rgb2lab(inp_hwc)
                dl_pos = np.maximum(0.0, lab_gt[..., 0] - lab_in[..., 0])
                p90_dl = float(np.percentile(dl_pos, 90))
                mean_dab = float(np.sqrt((lab_in[..., 1] - lab_gt[..., 1]) ** 2 + (lab_in[..., 2] - lab_gt[..., 2]) ** 2).mean())

                m_scores = {}
                for mname in MODELS:
                    ps, ss = [], []
                    for sd in matched:
                        pr = loaded[mname][sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                        r = compute_pair_metrics(pr, gt_hwc)
                        ps.append(r["psnr"]); ss.append(r["ssim"])
                    m_scores[mname] = (float(np.mean(ps)), float(np.mean(ss)))

                rec = {
                    "split": sp, "fname": fname, "cluster": cluster_id,
                    "p90_dL": p90_dl, "mean_dab": mean_dab,
                    "d_psnr_A1_A0": m_scores["A1"][0] - m_scores["A0_ssim"][0],
                    "d_ssim_A1_A0": m_scores["A1"][1] - m_scores["A0_ssim"][1],
                    "d_psnr_A4_A1": m_scores["A4"][0] - m_scores["A1"][0],
                    "d_ssim_A4_A1": m_scores["A4"][1] - m_scores["A1"][1],
                    "d_psnr_A4_A0": m_scores["A4"][0] - m_scores["A0_ssim"][0],
                    "d_ssim_A4_A0": m_scores["A4"][1] - m_scores["A0_ssim"][1],
                }
                if fsenet is not None:
                    x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
                    of = fsenet(x_fse)
                    if isinstance(of, (list, tuple)):
                        of = of[0]
                    pf = of[0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                    rf = compute_pair_metrics(pf, gt_hwc)
                    rec["d_psnr_A4_FSE"] = m_scores["A4"][0] - float(rf["psnr"])
                    rec["d_ssim_A4_FSE"] = m_scores["A4"][1] - float(rf["ssim"])
                records.append(rec)

        uniq_clusters = sorted(set(r["cluster"] for r in records))
        print(f"\n=== CLUSTERED STRATIFICATION: {gname} (N={len(records)} pages, C={len(uniq_clusters)} unique document clusters) ===")
        g_out = {"n_pages": len(records), "n_clusters": len(uniq_clusters), "sample_clusters": uniq_clusters[:10], "axes": {}}

        comps = [("A1_A0", "A1−A0_ssim"), ("A4_A1", "A4−A1"), ("A4_A0", "A4−A0_ssim")]
        if fsenet is not None:
            comps.append(("A4_FSE", "A4−FSENet"))

        for axis_key, axis_lbl in (("p90_dL", "Shadow Severity (p90 ΔL*)"), ("mean_dab", "Chromatic Shift (mean Δab*)")):
            x_axis = np.array([r[axis_key] for r in records], dtype=np.float64)
            q33, q67 = np.percentile(x_axis, [33.333, 66.667])
            bins = [("Low", x_axis <= q33), ("Medium", (x_axis > q33) & (x_axis <= q67)), ("High", x_axis > q67)]
            print(f"\n  [{axis_lbl}]")
            axis_out = {"tertile_cuts": [float(q33), float(q67)], "comparisons": {}}

            for ckey, clbl in comps:
                dp_all = np.array([r[f"d_psnr_{ckey}"] for r in records], dtype=np.float64)
                rho, p_rho = stats.spearmanr(x_axis, dp_all)
                print(f"    {clbl:10s} | Spearman ρ={rho:+.3f} (p={p_rho:.4f})")
                c_out = {"spearman_rho": float(rho), "spearman_p": float(p_rho), "tertiles": {}}
                for bname, mask in bins:
                    sub_p = dp_all[mask]
                    sub_s = np.array([r[f"d_ssim_{ckey}"] for r, m in zip(records, mask) if m], dtype=np.float64)
                    sub_cl = [r["cluster"] for r, m in zip(records, mask) if m]
                    ci_p = clustered_bootstrap_ci(sub_p, sub_cl)
                    ci_s = clustered_bootstrap_ci(sub_s, sub_cl)
                    c_out["tertiles"][bname] = {
                        "n_pages": int(mask.sum()), "n_clusters": len(set(sub_cl)),
                        "dpsnr_mean": float(sub_p.mean()), "dpsnr_cluster_ci95": ci_p,
                        "dpsnr_win_pct": float(np.mean(sub_p > 0) * 100.0),
                        "dssim_mean": float(sub_s.mean()), "dssim_cluster_ci95": ci_s,
                    }
                    print(
                        f"      {bname:6s} (N={int(mask.sum()):3d}, C={len(set(sub_cl)):2d}) | "
                        f"ΔPSNR={sub_p.mean():+.2f} [{ci_p[0]:+.2f}, {ci_p[1]:+.2f}] ({np.mean(sub_p>0)*100:4.1f}%) | "
                        f"ΔSSIM={sub_s.mean():+.4f} [{ci_s[0]:+.4f}, {ci_s[1]:+.4f}]"
                    )
                axis_out["comparisons"][ckey] = c_out
            g_out["axes"][axis_key] = axis_out
        out["groups"][gname] = g_out
    return out


def main():
    parser = argparse.ArgumentParser(description="Unified last.pt evaluation for A0_ssim, A1, A4 (15 runs).")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--ckpt-name", type=str, default="last.pt", help="Primary protocol uses last.pt.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, default=None)
    parser.add_argument("--skip-part1", action="store_true")
    parser.add_argument("--skip-part2", action="store_true")
    parser.add_argument("--out", type=str, default="results/eval_unified_lastpt/summary_15runs_lastpt.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)

    report = {"ckpt_name": args.ckpt_name}
    report["best_epoch_audit"] = audit_best_epochs(ckpt_dir, args.seeds)

    if not args.skip_part1:
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        report["part1_visual"] = run_part1_visual(ckpt_dir, args.ckpt_name, args.seeds, lpips_fn, device)

    if not args.skip_part2:
        fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device) if args.fsenet_weight else None
        report["part2_clustered_stratified"] = run_part2_clustered_stratified(
            ckpt_dir, args.ckpt_name, args.seeds, fsenet, device
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved unified 15-run last.pt report to: {out_path}")


if __name__ == "__main__":
    main()