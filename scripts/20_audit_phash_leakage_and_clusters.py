"""Phase 1.1: SD7K train/test cross-split GT pHash leakage audit + intra-cluster chaining verification.

Addresses:
  - Reviewer 2 (Sec. 3.3, Q1, Priority 1): Check whether identical physical documents appear
    across SD7K train (6,478) and test (760) under GT 64-bit DCT pHash, and quantify
    intra-cluster Hamming distance distributions & connected-component chaining rates.
  - Reviewer 1 (Item 4) / Reviewer 2 (Priority 2): Also produces a leakage-free physical-document
    grouped 90/10 train/val split manifest (`results/eval_v2/sd7k_train_val_split_phash8.json`)
    for Phase 2.1 (`scripts/02_train.py`).

Usage (from PhysStroke-DSR repo root):
    python scripts/20_audit_phash_leakage_and_clusters.py
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.fft import dctn
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset

EVAL_SPLITS = [
    ("sd7k_1024_test", "data/sd7k_1024/test"),
    ("kligler_test", "data/kligler/test"),
    ("kligler_train", "data/kligler/train"),
    ("jung_test", "data/jung/test"),
    ("jung_train", "data/jung/train"),
]
THRESHOLDS = (0, 2, 4, 6, 8, 10, 12)


def compute_phash64_from_path(img_path: Path) -> np.ndarray:
    """Exact same 64-bit DCT pHash as scripts/17_cache_and_2level_bootstrap.py."""
    with Image.open(img_path) as im:
        pil_g = im.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
        arr = np.asarray(pil_g, dtype=np.float64)
    dct = dctn(arr, type=2, norm="ortho")
    low = dct[:8, :8].copy()
    med = np.median(low.flatten()[1:])  # exclude DC term
    return (low > med).astype(np.uint8).flatten()


def load_gt_paths_from_split(split_dir: str) -> tuple[list[str], list[Path]]:
    ds = PairedShadowDataset(
        split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=1024, augment=False
    )
    fnames: list[str] = []
    gt_paths: list[Path] = []
    if hasattr(ds, "pairs"):
        for item in ds.pairs:
            inp_p, gt_p = Path(item[0]), Path(item[1])
            fnames.append(inp_p.name)
            gt_paths.append(gt_p)
    elif hasattr(ds, "input_paths") and hasattr(ds, "target_paths"):
        for inp_p, gt_p in zip(ds.input_paths, ds.target_paths):
            fnames.append(Path(inp_p).name)
            gt_paths.append(Path(gt_p))
    else:
        raise RuntimeError(f"Unsupported PairedShadowDataset structure for {split_dir}")
    return fnames, gt_paths


def compute_hashes_parallel(gt_paths: list[Path], desc: str, workers: int = 8) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        hashes = list(tqdm(ex.map(compute_phash64_from_path, gt_paths), total=len(gt_paths), desc=desc))
    return np.stack(hashes, axis=0)


def pack_bits_u64(bits: np.ndarray) -> np.ndarray:
    """Pack [N, 64] uint8 {0,1} into [N, 8] uint8 for fast XOR+popcount."""
    return np.packbits(bits.astype(np.uint8), axis=1)


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pairwise_hamming_block(bits_a: np.ndarray, bits_b: np.ndarray, block: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """For each row in A, returns (min_dist_in_B, argmin_idx_in_B) without O(N*M) RAM blowup."""
    pa = pack_bits_u64(bits_a)  # [Na, 8]
    pb = pack_bits_u64(bits_b)  # [Nb, 8]
    na = pa.shape[0]
    min_d = np.full(na, 64, dtype=np.int32)
    min_j = np.full(na, -1, dtype=np.int32)
    for s in range(0, na, block):
        e = min(s + block, na)
        xor = np.bitwise_xor(pa[s:e, None, :], pb[None, :, :])  # [B, Nb, 8]
        dist = _POPCOUNT_LUT[xor].sum(axis=2)  # [B, Nb]
        idx = dist.argmin(axis=1)
        min_d[s:e] = dist[np.arange(e - s), idx]
        min_j[s:e] = idx
    return min_d, min_j


def cluster_and_audit(hashes: np.ndarray, thr: int = 8) -> dict:
    """Connected-component pHash clustering + intra-cluster distance & chaining audit."""
    n = len(hashes)
    pa = pack_bits_u64(hashes)
    # Build union-find via blocked pairwise checks (handles N=6478 cleanly)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    block = 512
    for s in range(0, n, block):
        e = min(s + block, n)
        xor = np.bitwise_xor(pa[s:e, None, :], pa[None, :, :])
        dist = _POPCOUNT_LUT[xor].sum(axis=2)
        ii, jj = np.where(dist <= thr)
        for loc_i, j in zip(ii.tolist(), jj.tolist()):
            i = s + loc_i
            if j > i:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)

    labels = [""] * n
    sorted_roots = sorted(groups.keys(), key=lambda r: min(groups[r]))
    for cid, r in enumerate(sorted_roots):
        lbl = f"ph{cid:04d}"
        for idx in groups[r]:
            labels[idx] = lbl

    # Intra-cluster pairwise Hamming audit (for multi-page clusters)
    intra_dists: list[int] = []
    cluster_diameters: list[int] = []
    chained_clusters = 0
    severely_chained = 0  # diameter > 2*thr
    total_intra_pairs = 0
    pairs_gt_thr = 0

    for r in sorted_roots:
        idxs = groups[r]
        if len(idxs) < 2:
            continue
        sub = pa[idxs]
        xor = np.bitwise_xor(sub[:, None, :], sub[None, :, :])
        dmat = _POPCOUNT_LUT[xor].sum(axis=2)
        iu = np.triu_indices(len(idxs), k=1)
        vals = dmat[iu]
        intra_dists.extend(vals.tolist())
        diam = int(vals.max())
        cluster_diameters.append(diam)
        total_intra_pairs += len(vals)
        gt = int((vals > thr).sum())
        pairs_gt_thr += gt
        if diam > thr:
            chained_clusters += 1
        if diam > 2 * thr:
            severely_chained += 1

    sizes = [len(groups[r]) for r in sorted_roots]
    multi_c = sum(1 for sz in sizes if sz >= 2)
    arr_d = np.array(intra_dists, dtype=np.int32) if intra_dists else np.array([], dtype=np.int32)
    arr_diam = np.array(cluster_diameters, dtype=np.int32) if cluster_diameters else np.array([], dtype=np.int32)

    return {
        "n_pages": n,
        "n_clusters": len(sorted_roots),
        "n_multi_page_clusters": multi_c,
        "max_cluster_size": int(max(sizes)) if sizes else 0,
        "median_cluster_size": float(np.median(sizes)) if sizes else 0.0,
        "total_intra_pairs": total_intra_pairs,
        "intra_pairs_gt_thr": pairs_gt_thr,
        "chaining_pair_rate_pct": float(100.0 * pairs_gt_thr / total_intra_pairs) if total_intra_pairs else 0.0,
        "chained_clusters_diam_gt_thr": chained_clusters,
        "severely_chained_diam_gt_2thr": severely_chained,
        "intra_hamming_median": float(np.median(arr_d)) if len(arr_d) else 0.0,
        "intra_hamming_mean": float(np.mean(arr_d)) if len(arr_d) else 0.0,
        "intra_hamming_p95": float(np.percentile(arr_d, 95)) if len(arr_d) else 0.0,
        "intra_hamming_max": int(arr_d.max()) if len(arr_d) else 0,
        "cluster_diameter_median": float(np.median(arr_diam)) if len(arr_diam) else 0.0,
        "cluster_diameter_max": int(arr_diam.max()) if len(arr_diam) else 0,
        "labels": labels,
        "intra_dists_sample": intra_dists,
    }


def make_audit_figure(split_audits: dict, cross_min_d: np.ndarray, thr: int, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    # Panel A: Intra-cluster Hamming distance distribution across evaluation splits
    ax = axes[0]
    plot_names = []
    plot_data = []
    for slug, info in split_audits.items():
        if info["intra_dists_sample"]:
            nice = slug.replace("sd7k_1024_", "SD7K ").replace("_", " ").title()
            plot_names.append(f"{nice}\n(C={info['n_clusters']})")
            plot_data.append(info["intra_dists_sample"])
    if plot_data:
        bp = ax.boxplot(plot_data, tick_labels=plot_names, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor("#4C78A8")
            patch.set_alpha(0.75)
    ax.axhline(thr, color="#E45756", linestyle="--", linewidth=1.2, label=f"Threshold τ = {thr}")
    ax.set_ylabel("Intra-cluster GT pHash Hamming distance (bits)")
    ax.set_title("(a) Intra-cluster Hamming distribution & chaining check")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: SD7K test -> train nearest GT pHash distance histogram
    ax2 = axes[1]
    bins = np.arange(-0.5, min(int(cross_min_d.max()) + 2, 42.5), 1.0)
    ax2.hist(cross_min_d, bins=bins, color="#54A24B", alpha=0.8, edgecolor="white", linewidth=0.5)
    ax2.axvline(thr, color="#E45756", linestyle="--", linewidth=1.4, label=f"Threshold τ = {thr}")
    n_le = int((cross_min_d <= thr).sum())
    ax2.set_xlabel("Nearest SD7K train GT pHash Hamming distance (bits)")
    ax2.set_ylabel("Number of SD7K test pages (N = 760)")
    ax2.set_title(f"(b) SD7K test-to-train GT pHash audit (≤{thr}: {n_le}/760)")
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1.1: SD7K train/test pHash leakage & cluster audit.")
    parser.add_argument("--cache-dir", type=str, default="results/cache_lastpt_npz")
    parser.add_argument("--sd7k-train-dir", type=str, default="data/sd7k_1024/train")
    parser.add_argument("--phash-thr", type=int, default=8)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default="results/eval_v2")
    args = parser.parse_args()

    cache_dir = ROOT_DIR / args.cache_dir
    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or compute hashes for the 5 evaluation splits
    split_hashes: dict[str, np.ndarray] = {}
    split_fnames: dict[str, list[str]] = {}
    split_audits: dict[str, dict] = {}

    for slug, sp_dir in EVAL_SPLITS:
        npz_path = cache_dir / f"cache_{slug}.npz"
        if npz_path.exists():
            d = np.load(npz_path, allow_pickle=False)
            hashes = d["gt_phash64"].astype(np.uint8)
            fnames = d["fnames"].tolist()
            print(f"[CACHE] Loaded {slug}: N={len(fnames)}")
        else:
            fnames, gt_paths = load_gt_paths_from_split(sp_dir)
            hashes = compute_hashes_parallel(gt_paths, desc=f"pHash {slug}", workers=args.workers)
        split_hashes[slug] = hashes
        split_fnames[slug] = fnames
        split_audits[slug] = cluster_and_audit(hashes, thr=args.phash_thr)

    # 2. Compute GT pHash for SD7K train (6,478 pages)
    train_cache = out_dir / "sd7k_train_gt_phash64.npz"
    if train_cache.exists():
        td = np.load(train_cache, allow_pickle=False)
        tr_hashes = td["gt_phash64"].astype(np.uint8)
        tr_fnames = td["fnames"].tolist()
        print(f"[CACHE] Loaded SD7K train GT pHashes: N={len(tr_fnames)}")
    else:
        tr_fnames, tr_gt_paths = load_gt_paths_from_split(args.sd7k_train_dir)
        tr_hashes = compute_hashes_parallel(tr_gt_paths, desc="pHash sd7k_train", workers=args.workers)
        np.savez_compressed(train_cache, fnames=np.array(tr_fnames), gt_phash64=tr_hashes)
        print(f"[SAVED] {train_cache} (N={len(tr_fnames)})")

    tr_audit = cluster_and_audit(tr_hashes, thr=args.phash_thr)

    # 3. Cross-split SD7K test -> train leakage audit
    te_hashes = split_hashes["sd7k_1024_test"]
    te_fnames = split_fnames["sd7k_1024_test"]
    te_labels = split_audits["sd7k_1024_test"]["labels"]

    min_d, min_j = pairwise_hamming_block(te_hashes, tr_hashes)
    leakage_by_thr = {}
    for t in THRESHOLDS:
        hit_mask = min_d <= t
        hit_docs = sorted(set(lbl for lbl, h in zip(te_labels, hit_mask) if h))
        leakage_by_thr[str(t)] = {
            "n_test_pages_le_thr": int(hit_mask.sum()),
            "pct_test_pages": float(100.0 * hit_mask.mean()),
            "n_test_doc_clusters_affected": len(hit_docs),
            "total_test_doc_clusters": split_audits["sd7k_1024_test"]["n_clusters"],
        }

    order = np.argsort(min_d)
    closest_pairs = []
    for idx in order[:25].tolist():
        j = int(min_j[idx])
        closest_pairs.append({
            "test_fname": te_fnames[idx],
            "test_cluster": te_labels[idx],
            "nearest_train_fname": tr_fnames[j],
            "nearest_train_cluster": tr_audit["labels"][j],
            "hamming_dist": int(min_d[idx]),
        })

    # 4. Generate leakage-free document-clustered 90/10 train/val manifest for Phase 2.1
    uniq_tr_clusters = sorted(set(tr_audit["labels"]))
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(uniq_tr_clusters))
    n_val_c = max(1, int(round(len(uniq_tr_clusters) * args.val_frac)))
    val_clusters = set(uniq_tr_clusters[i] for i in perm[:n_val_c].tolist())
    train_sub_fnames = [fn for fn, cl in zip(tr_fnames, tr_audit["labels"]) if cl not in val_clusters]
    val_sub_fnames = [fn for fn, cl in zip(tr_fnames, tr_audit["labels"]) if cl in val_clusters]

    split_manifest = {
        "source_split": args.sd7k_train_dir,
        "phash_thr": args.phash_thr,
        "seed": args.seed,
        "n_total_pages": len(tr_fnames),
        "n_total_clusters": len(uniq_tr_clusters),
        "n_train_sub_pages": len(train_sub_fnames),
        "n_train_sub_clusters": len(uniq_tr_clusters) - len(val_clusters),
        "n_val_sub_pages": len(val_sub_fnames),
        "n_val_sub_clusters": len(val_clusters),
        "val_clusters": sorted(val_clusters),
        "val_fnames": val_sub_fnames,
        "train_fnames": train_sub_fnames,
    }
    manifest_path = out_dir / "sd7k_train_val_split_phash8.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    # 5. Plot & save audit summary JSON
    fig_path = out_dir / "fig_supp_phash_audit.png"
    make_audit_figure(split_audits, min_d, args.phash_thr, fig_path)

    def strip_heavy(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in ("labels", "intra_dists_sample")}

    summary = {
        "phash_thr": args.phash_thr,
        "sd7k_train_summary": strip_heavy(tr_audit),
        "eval_splits_intra_cluster_audit": {k: strip_heavy(v) for k, v in split_audits.items()},
        "sd7k_cross_split_leakage": {
            "n_test_pages": len(te_fnames),
            "n_train_pages": len(tr_fnames),
            "min_hamming_overall": int(min_d.min()),
            "median_nearest_hamming": float(np.median(min_d)),
            "p05_nearest_hamming": float(np.percentile(min_d, 5)),
            "by_threshold": leakage_by_thr,
            "closest_25_pairs": closest_pairs,
        },
        "train_val_split_manifest": str(manifest_path.relative_to(ROOT_DIR)),
        "audit_figure": str(fig_path.relative_to(ROOT_DIR)),
    }
    out_json = out_dir / "phash_leakage_and_cluster_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Concise console summary
    print("\n================ PHASE 1.1: SD7K CROSS-SPLIT LEAKAGE AUDIT ================")
    print(f"SD7K train: N={len(tr_fnames)} pages -> C_pHash(tau={args.phash_thr})={tr_audit['n_clusters']} physical docs")
    print(f"SD7K test : N={len(te_fnames)} pages -> C_pHash(tau={args.phash_thr})={split_audits['sd7k_1024_test']['n_clusters']} physical docs")
    print(f"Nearest test->train GT pHash Hamming: min={int(min_d.min())}, p05={np.percentile(min_d, 5):.1f}, median={np.median(min_d):.1f}")
    for t in THRESHOLDS:
        r = leakage_by_thr[str(t)]
        print(f"  tau <= {t:2d}: {r['n_test_pages_le_thr']:3d}/{len(te_fnames)} test pages ({r['pct_test_pages']:5.2f}%) | "
              f"{r['n_test_doc_clusters_affected']:2d}/{r['total_test_doc_clusters']} test doc clusters")
    print("\nClosest 5 test->train GT pairs:")
    for cp in closest_pairs[:5]:
        print(f"  d={cp['hamming_dist']:2d} | test={cp['test_fname']} ({cp['test_cluster']}) <-> train={cp['nearest_train_fname']} ({cp['nearest_train_cluster']})")

    print("\n================ INTRA-CLUSTER CHAINING AUDIT (tau=8) ================")
    for slug, info in split_audits.items():
        print(f"  {slug:16s}: N={info['n_pages']:4d}, C={info['n_clusters']:3d} | "
              f"intra med={info['intra_hamming_median']:.1f}, p95={info['intra_hamming_p95']:.1f}, max={info['intra_hamming_max']:2d} | "
              f"chaining_pairs(>tau)={info['chaining_pair_rate_pct']:.2f}% | diam>2tau={info['severely_chained_diam_gt_2thr']}")

    print(f"\nSaved JSON    : {out_json}")
    print(f"Saved Manifest: {manifest_path}")
    print(f"Saved Figure  : {fig_path}")


if __name__ == "__main__":
    main()
