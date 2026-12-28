"""Post-hoc exploratory CIELAB stratification using GT pHash (tau=8) document clusters.

Recomputes the exploratory Kligler (N=300, C=24 pHash docs) and Jung (N=87, C=84 pHash docs)
stratification reported in Section 5.1 and Fig. 5 directly from existing .npz metric caches
(`results/cache_lastpt_npz/cache_*.npz`) and dataset Input/GT pairs, replacing filename
clustering (C=25, C=87) with consistent GT pHash (tau=8) document clusters.

Usage:
    python scripts/19_stratify_phash8.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from skimage.color import rgb2lab

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset


def cluster_by_phash(hashes: np.ndarray, thr: int = 8) -> list[str]:
    """Connected-component clustering of GT 64-bit pHashes with Hamming distance <= thr."""
    n = len(hashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    dist = np.abs(hashes[:, None, :].astype(np.int16) - hashes[None, :, :].astype(np.int16)).sum(axis=-1)
    ii, jj = np.where(np.triu(dist <= thr, k=1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        union(i, j)

    roots = {}
    labels = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = f"ph{len(roots):03d}"
        labels.append(roots[r])
    return labels


def compute_cielab_features(split_dir: str, expected_fnames: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-page p90_dL (shadow severity) and mean_dab (chromatic shift) in cache order."""
    ds = PairedShadowDataset(
        split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=1024, augment=False
    )
    fnames_ds = []
    if hasattr(ds, "pairs"):
        for item in ds.pairs:
            fnames_ds.append(Path(item[0]).name if isinstance(item, (list, tuple)) else Path(item).name)
    elif hasattr(ds, "input_paths"):
        fnames_ds = [Path(p).name for p in ds.input_paths]

    by_name: dict[str, tuple[float, float]] = {}
    for idx in range(len(ds)):
        sample = ds[idx]
        fname = str(sample["name"]) if "name" in sample else (fnames_ds[idx] if idx < len(fnames_ds) else str(idx))
        oh, ow = int(sample["orig_h"]), int(sample["orig_w"])
        inp = sample["input"][:, :oh, :ow].float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        gt = sample["target"][:, :oh, :ow].float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        lab_in = rgb2lab(inp)
        lab_gt = rgb2lab(gt)
        dL = np.maximum(lab_gt[:, :, 0] - lab_in[:, :, 0], 0.0)
        dab = np.sqrt((lab_in[:, :, 1] - lab_gt[:, :, 1]) ** 2 + (lab_in[:, :, 2] - lab_gt[:, :, 2]) ** 2)
        by_name[fname] = (float(np.percentile(dL, 90)), float(np.mean(dab)))

    p90_dL = np.array([by_name[f][0] for f in expected_fnames], dtype=np.float64)
    mean_dab = np.array([by_name[f][1] for f in expected_fnames], dtype=np.float64)
    return p90_dL, mean_dab


def cluster_bootstrap_1lvl(vals_n: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 2026) -> list[float]:
    """Document-clustered bootstrap over 5-seed page means (matching Fig. 5 protocol)."""
    arr_cl = np.asarray(clusters)
    uniq = sorted(set(clusters))
    c_sums = np.array([vals_n[arr_cl == u].sum() for u in uniq], dtype=np.float64)
    c_cnts = np.array([(arr_cl == u).sum() for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def cluster_bootstrap_2lvl(diff_kn: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 2026) -> list[float]:
    """Two-level (cluster x seed) bootstrap over [K, N] difference matrix."""
    k_seeds = diff_kn.shape[0]
    arr_cl = np.asarray(clusters)
    uniq = sorted(set(clusters))
    c_sums = np.stack([diff_kn[:, arr_cl == u].sum(axis=1) for u in uniq], axis=1)  # [K, C]
    c_cnts = np.array([(arr_cl == u).sum() for u in uniq], dtype=np.float64)        # [C]
    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    k_idx = rng.integers(0, k_seeds, size=(n_boot, k_seeds))
    denom = c_cnts[c_idx].sum(axis=1)  # [B]
    boot = np.empty(n_boot, dtype=np.float64)
    step = 1000
    for s in range(0, n_boot, step):
        e = min(s + step, n_boot)
        ci = c_idx[s:e]
        ki = k_idx[s:e]
        sub = c_sums[ki[:, :, None], ci[:, None, :]].sum(axis=2).mean(axis=1)
        boot[s:e] = sub / denom[s:e]
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def load_pooled(cache_dir: Path, splits: list[str]):
    fnames, hashes, a0, a1, a4, dL_all, dab_all = [], [], [], [], [], [], []
    for sp in splits:
        slug = sp.replace("data/", "").replace("/", "_")
        npz_path = cache_dir / f"cache_{slug}.npz"
        d = np.load(npz_path, allow_pickle=False)
        fn = d["fnames"].tolist()
        p90_dL, mean_dab = compute_cielab_features(sp, fn)
        fnames.extend(fn)
        hashes.append(d["gt_phash64"])
        a0.append(d["A0_ssim_psnr"])
        a1.append(d["A1_psnr"])
        a4.append(d["A4_psnr"])
        dL_all.append(p90_dL)
        dab_all.append(mean_dab)
    return {
        "fnames": fnames,
        "gt_phash64": np.concatenate(hashes, axis=0),
        "A0_ssim": np.concatenate(a0, axis=1),
        "A1": np.concatenate(a1, axis=1),
        "A4": np.concatenate(a4, axis=1),
        "p90_dL": np.concatenate(dL_all, axis=0),
        "mean_dab": np.concatenate(dab_all, axis=0),
    }


def analyze_dataset(name: str, data: dict, phash_thr: int, n_boot: int) -> dict:
    clusters = cluster_by_phash(data["gt_phash64"], thr=phash_thr)
    n_pages = len(clusters)
    n_clusters = len(set(clusters))
    print(f"\n================ {name} (N={n_pages}, C_pHash(tau={phash_thr})={n_clusters}) ================")

    out = {"n_pages": n_pages, "n_clusters_phash": n_clusters, "phash_thr": phash_thr, "comparisons": {}}
    comps = {
        "A1_minus_A0_ssim": data["A1"] - data["A0_ssim"],
        "A4_minus_A1": data["A4"] - data["A1"],
    }

    for cname, diff_kn in comps.items():
        diff_mean = diff_kn.mean(axis=0)  # [N] 5-seed page mean
        out["comparisons"][cname] = {}
        for feat_name in ("p90_dL", "mean_dab"):
            feat = data[feat_name]
            rho, p_rho = spearmanr(feat, diff_mean)
            q1, q2 = np.percentile(feat, [33.333333, 66.666667])
            masks = {
                "Low": feat <= q1,
                "Medium": (feat > q1) & (feat <= q2),
                "High": feat > q2,
            }
            tertiles = {}
            print(f"  {cname} vs {feat_name} | Spearman rho = {rho:+.3f} (p={p_rho:.4g})")
            for tname, m in masks.items():
                sub_cl = [c for c, keep in zip(clusters, m) if keep]
                sub_n = int(m.sum())
                sub_c = len(set(sub_cl))
                mean_d = float(diff_mean[m].mean())
                win_pct = float((diff_mean[m] > 0).mean() * 100.0)
                ci_1lvl = cluster_bootstrap_1lvl(diff_mean[m], sub_cl, n_boot=n_boot)
                ci_2lvl = cluster_bootstrap_2lvl(diff_kn[:, m], sub_cl, n_boot=n_boot)
                tertiles[tname] = {
                    "n_pages": sub_n,
                    "n_clusters": sub_c,
                    "mean_delta_psnr": mean_d,
                    "win_rate_pct": win_pct,
                    "ci95_1lvl_phash": ci_1lvl,
                    "ci95_2lvl_phash": ci_2lvl,
                }
                print(
                    f"    {tname:6s} (N={sub_n:3d}, C={sub_c:2d}): "
                    f"delta={mean_d:+.2f} dB | 1lvl CI=[{ci_1lvl[0]:+.2f}, {ci_1lvl[1]:+.2f}] "
                    f"| 2lvl CI=[{ci_2lvl[0]:+.2f}, {ci_2lvl[1]:+.2f}] | wins={win_pct:.1f}%"
                )
            out["comparisons"][cname][feat_name] = {
                "spearman_rho": float(rho),
                "spearman_p": float(p_rho),
                "tertiles": tertiles,
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute exploratory CIELAB stratification with GT pHash (tau=8) clusters.")
    parser.add_argument("--cache-dir", type=str, default="results/cache_lastpt_npz")
    parser.add_argument("--phash-thr", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--out", type=str, default="results/eval_final_lastpt/stratification_phash8.json")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    kligler = load_pooled(cache_dir, ["data/kligler/test", "data/kligler/train"])
    jung = load_pooled(cache_dir, ["data/jung/test", "data/jung/train"])

    report = {
        "Kligler_all": analyze_dataset("Kligler_all", kligler, args.phash_thr, args.n_boot),
        "Jung_all": analyze_dataset("Jung_all", jung, args.phash_thr, args.n_boot),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()