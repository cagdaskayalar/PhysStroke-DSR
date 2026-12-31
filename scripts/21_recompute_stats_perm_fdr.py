"""Phase 1.2: Calibrated statistical inference (paired cluster permutation + H0-centered 2-level bootstrap)
and multi-family Holm-Bonferroni / Benjamini-Hochberg FDR correction.

Addresses:
  - Reviewer 2 (Sec. 4.1, Q4, Priority 3): Replaces uncalibrated `2*min(mean(out<=0), mean(out>=0))`
    with:
      (1) Two-level hierarchical bootstrap 95% CI as primary estimation/inference,
      (2) Paired document-cluster sign-flip permutation test (B=10,000, exact under H0),
      (3) H0-centered two-level (cluster x seed) bootstrap test (B=10,000).
  - Reviewer 1 (Item 9) & Reviewer 2 (Sec. 4.2, Q5, Priority 4): Pre-specifies primary outcome
    family (SSIM across 4 qualifying splits, m=4) and additionally reports within-pair (m=20)
    and global (m=80) Holm-Bonferroni & Benjamini-Hochberg FDR adjusted q-values.
  - Reviewer 2 (Sec. 4.3): Reports per-seed SD7K PSNR diagnostics for A0_ssim, A1, A4 (including
    A1_seed123 leave-one-seed-out spread).

Runs in < 10 seconds directly from existing `results/cache_lastpt_npz/cache_*.npz` files.

Usage:
    python scripts/21_recompute_stats_perm_fdr.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

QUALIFYING_SPLITS = [
    "sd7k_1024_test",
    "kligler_train",
    "jung_test",
    "jung_train",
]
COMPARISONS = [
    ("A1_minus_A0_ssim", "A1", "A0_ssim"),
    ("A4_minus_A1", "A4", "A1"),
    ("A4_minus_A0_ssim", "A4", "A0_ssim"),
    ("A4_minus_FSENet", "A4", "FSENet"),
]
METRICS = ("ssim", "ssim_g11", "psnr", "lpips_alex", "lpips_vgg")
SEEDS = (7, 42, 123, 999, 2026)


def cluster_by_phash(hashes: np.ndarray, thr: int = 8) -> list[str]:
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


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bh_fdr_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        val = min(1.0, pvals[idx] * m / (rev_rank + 1))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj.tolist()


def two_level_inference(diff_kn: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 2026) -> dict:
    """
    Computes:
      1) Observed page-weighted mean delta (identical to standard benchmark mean)
      2) Two-level hierarchical bootstrap 95% CI (cluster x seed)
      3) Calibrated H0-centered two-level bootstrap two-sided p-value: (1 + #{|T*| >= |obs|}) / (B + 1)
      4) Calibrated paired document-cluster sign-flip permutation p-value: (1 + #{|P*| >= |obs|}) / (B + 1)
    """
    k_seeds, n_pages = diff_kn.shape
    arr_cl = np.asarray(clusters)
    uniq = sorted(set(clusters))
    c_count = len(uniq)

    # Cluster sums [K, C] and page counts [C]
    c_sums = np.stack([diff_kn[:, arr_cl == u].sum(axis=1) for u in uniq], axis=1)  # [K, C]
    c_cnts = np.array([(arr_cl == u).sum() for u in uniq], dtype=np.float64)        # [C]
    obs = float(c_sums.sum(axis=1).mean() / c_cnts.sum())

    # H0-centered cluster sums (subtract observed mean per page)
    c_sums_h0 = c_sums - obs * c_cnts[None, :]  # [K, C]

    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, c_count, size=(n_boot, c_count))
    k_idx = rng.integers(0, k_seeds, size=(n_boot, k_seeds))
    denom = c_cnts[c_idx].sum(axis=1)  # [B]

    boot_est = np.empty(n_boot, dtype=np.float64)
    boot_h0 = np.empty(n_boot, dtype=np.float64)
    step = 1000
    for s in range(0, n_boot, step):
        e = min(s + step, n_boot)
        ci = c_idx[s:e]
        ki = k_idx[s:e]
        boot_est[s:e] = c_sums[ki[:, :, None], ci[:, None, :]].sum(axis=2).mean(axis=1) / denom[s:e]
        boot_h0[s:e] = c_sums_h0[ki[:, :, None], ci[:, None, :]].sum(axis=2).mean(axis=1) / denom[s:e]

    ci_lo, ci_hi = float(np.percentile(boot_est, 2.5)), float(np.percentile(boot_est, 97.5))
    p_boot_h0 = float((1 + np.sum(np.abs(boot_h0) >= abs(obs) - 1e-12)) / (n_boot + 1))

    # Paired document-cluster sign-flip permutation test on seed-averaged cluster sums
    c_mean_sums = c_sums.mean(axis=0)  # [C], sum(c_mean_sums) / sum(c_cnts) == obs
    signs = rng.choice([-1.0, 1.0], size=(n_boot, c_count))
    perm_stats = (signs @ c_mean_sums) / c_cnts.sum()
    p_perm = float((1 + np.sum(np.abs(perm_stats) >= abs(obs) - 1e-12)) / (n_boot + 1))

    return {
        "n_pages": int(n_pages),
        "n_clusters": int(c_count),
        "delta": obs,
        "ci95_2lvl": [ci_lo, ci_hi],
        "ci95_excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
        "p_perm_cluster": p_perm,
        "p_boot_h0_centered": p_boot_h0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1.2: Calibrated permutation, H0-centered bootstrap & FDR.")
    parser.add_argument("--cache-dir", type=str, default="results/cache_lastpt_npz")
    parser.add_argument("--phash-thr", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=str, default="results/eval_v2/stats_calibrated_perm_fdr.json")
    args = parser.parse_args()

    cache_dir = ROOT_DIR / args.cache_dir
    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load caches and compute pHash clusters
    caches = {}
    clusters_map = {}
    for sp in QUALIFYING_SPLITS:
        npz_path = cache_dir / f"cache_{sp}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing cache file: {npz_path}")
        d = np.load(npz_path, allow_pickle=False)
        caches[sp] = d
        clusters_map[sp] = cluster_by_phash(d["gt_phash64"], thr=args.phash_thr)

    # Run all 4 pairs x 5 metrics x 4 splits = 80 tests
    records: list[dict] = []
    for comp_name, m_a, m_b in COMPARISONS:
        for metric in METRICS:
            for sp in QUALIFYING_SPLITS:
                d = caches[sp]
                arr_a = d[f"{m_a}_{metric}"]
                arr_b = d[f"{m_b}_{metric}"]
                if arr_a.ndim == 1:
                    arr_a = np.broadcast_to(arr_a[None, :], (len(SEEDS), len(arr_a)))
                if arr_b.ndim == 1:
                    arr_b = np.broadcast_to(arr_b[None, :], (len(SEEDS), len(arr_b)))
                diff_kn = arr_a.astype(np.float64) - arr_b.astype(np.float64)
                res = two_level_inference(diff_kn, clusters_map[sp], n_boot=args.n_boot, seed=args.seed)
                res.update({"comparison": comp_name, "metric": metric, "split": sp})
                records.append(res)

    # Family 1: Within-(comparison, metric) across 4 splits (m=4) — pre-specified primary family for SSIM
    for comp_name, _, _ in COMPARISONS:
        for metric in METRICS:
            idxs = [i for i, r in enumerate(records) if r["comparison"] == comp_name and r["metric"] == metric]
            h4_perm = holm_adjust([records[i]["p_perm_cluster"] for i in idxs])
            h4_boot = holm_adjust([records[i]["p_boot_h0_centered"] for i in idxs])
            for i, hp, hb in zip(idxs, h4_perm, h4_boot):
                records[i]["H4_perm"] = hp
                records[i]["H4_boot_h0"] = hb

    # Family 2: Within-comparison across 5 metrics x 4 splits (m=20)
    for comp_name, _, _ in COMPARISONS:
        idxs = [i for i, r in enumerate(records) if r["comparison"] == comp_name]
        h20_perm = holm_adjust([records[i]["p_perm_cluster"] for i in idxs])
        q20_perm = bh_fdr_adjust([records[i]["p_perm_cluster"] for i in idxs])
        h20_boot = holm_adjust([records[i]["p_boot_h0_centered"] for i in idxs])
        q20_boot = bh_fdr_adjust([records[i]["p_boot_h0_centered"] for i in idxs])
        for i, hp, qp, hb, qb in zip(idxs, h20_perm, q20_perm, h20_boot, q20_boot):
            records[i]["H20_perm"] = hp
            records[i]["q20_bh_perm"] = qp
            records[i]["H20_boot_h0"] = hb
            records[i]["q20_bh_boot_h0"] = qb

    # Family 3: Global across all 80 tests (4 pairs x 5 metrics x 4 splits)
    h80_perm = holm_adjust([r["p_perm_cluster"] for r in records])
    q80_perm = bh_fdr_adjust([r["p_perm_cluster"] for r in records])
    h80_boot = holm_adjust([r["p_boot_h0_centered"] for r in records])
    q80_boot = bh_fdr_adjust([r["p_boot_h0_centered"] for r in records])
    for r, hp, qp, hb, qb in zip(records, h80_perm, q80_perm, h80_boot, q80_boot):
        r["H80_global_perm"] = hp
        r["q80_bh_global_perm"] = qp
        r["H80_global_boot_h0"] = hb
        r["q80_bh_global_boot_h0"] = qb

    # Per-seed SD7K PSNR diagnostic (Reviewer 2 Sec. 4.3: A1 std 0.24 vs A0_ssim 0.02)
    sd7k = caches["sd7k_1024_test"]
    seed_diag = {}
    for model in ("A0_ssim", "A1", "A4"):
        per_seed = sd7k[f"{model}_psnr"].mean(axis=1).tolist()
        per_seed_map = {str(s): float(v) for s, v in zip(SEEDS, per_seed)}
        std_all = float(np.std(per_seed, ddof=1))
        no_123 = [v for s, v in zip(SEEDS, per_seed) if s != 123]
        seed_diag[model] = {
            "per_seed_psnr": per_seed_map,
            "mean_5seed": float(np.mean(per_seed)),
            "std_5seed": std_all,
            "mean_excl_seed123": float(np.mean(no_123)),
            "std_excl_seed123": float(np.std(no_123, ddof=1)),
        }

    # Structure output neatly
    nested = {}
    for r in records:
        nested.setdefault(r["comparison"], {}).setdefault(r["metric"], {})[r["split"]] = r

    out_obj = {
        "protocol": {
            "cluster_mode": f"gt_phash_tau{args.phash_thr}",
            "n_boot": args.n_boot,
            "seed": args.seed,
            "primary_metric": "ssim",
            "primary_family_size": 4,
            "within_pair_family_size": 20,
            "global_family_size": len(records),
            "notes": (
                "Primary inference uses two-level hierarchical bootstrap 95% CIs. "
                "Calibrated p-values use paired document-cluster sign-flip permutation "
                "and H0-centered two-level bootstrap with (1+hits)/(B+1) resolution."
            ),
        },
        "sd7k_seed_stability_diagnostic": seed_diag,
        "results": nested,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    # Print key table (SSIM, PSNR, LPIPS-VGG)
    print("\n================ PHASE 1.2: CALIBRATED STATS SUMMARY (PRIMARY METRICS) ================")
    for comp_name, _, _ in COMPARISONS:
        print(f"\n--- {comp_name} ---")
        for metric in ("ssim", "psnr", "lpips_vgg"):
            for sp in QUALIFYING_SPLITS:
                r = nested[comp_name][metric][sp]
                flag = "*" if r["q80_bh_global_perm"] < 0.05 else " "
                print(
                    f"  {flag} {metric:9s} | {sp:14s} (C={r['n_clusters']:2d}): "
                    f"d={r['delta']:+.4f} [{r['ci95_2lvl'][0]:+.4f}, {r['ci95_2lvl'][1]:+.4f}] | "
                    f"p_perm={r['p_perm_cluster']:.4f} (H4={r['H4_perm']:.4f}, q80={r['q80_bh_global_perm']:.4f}) | "
                    f"p_b0={r['p_boot_h0_centered']:.4f} (q80={r['q80_bh_global_boot_h0']:.4f})"
                )

    print("\n--- SD7K Per-Seed PSNR Stability Diagnostic ---")
    for m, d in seed_diag.items():
        print(f"  {m:8s}: 5-seed={d['mean_5seed']:.2f} +/- {d['std_5seed']:.3f} dB | "
              f"excl seed123={d['mean_excl_seed123']:.2f} +/- {d['std_excl_seed123']:.3f} dB | {d['per_seed_psnr']}")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
