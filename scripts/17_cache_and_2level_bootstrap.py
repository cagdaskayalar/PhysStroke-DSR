"""Per-page/per-seed .npz metric cache + GT pHash cluster audit + two-level (cluster x seed) bootstrap.

Design:
  Phase A — Inference & Incremental Per-Split .npz Cache (runs once; skipped if cache exists):
    Evaluates Input, FSENet, and all 15 last.pt checkpoints (A0_ssim, A1, A4 x 5 seeds) across
    all 5 splits (sd7k_1024/test, kligler/test, kligler/train, jung/test, jung/train).
    Saves per-split .npz caches under --cache-dir containing:
      - fnames, fname_clusters, gt_phash64 (64-bit DCT perceptual hash of GT)
      - 2D arrays [K_seeds, N_pages] for A0_ssim, A1, A4 and 1D arrays [N_pages] for Input, FSENet
      - Metrics: psnr, ssim (sk_def), ssim_g11 (gr_g11), rmse, lpips_alex, lpips_vgg, grad_cos, sign_agree

  Phase B — Instant Analysis (< 5 seconds from cache; re-runnable with --analyze-only):
    1) Independent GT pHash clustering vs filename clustering (Jung, Kligler, SD7K) across
       Hamming thresholds [4, 6, 8, 10, 12], plus closest GT pairs for visual threshold verification.
    2) Exact vectorized two-level hierarchical bootstrap (resample C document clusters, then K=5 seeds;
       B=10,000) for all primary metrics including LPIPS-Alex & LPIPS-VGG:
         - CI95 = np.percentile(out, [2.5, 97.5])
         - p    = 2 * min((out <= 0).mean(), (out >= 0).mean())
         - Splits with C < 8 (e.g., Kligler test C=3) are strictly marked [DESCRIPTIVE ONLY]
           and excluded from bootstrap CI / Holm inference.
         - Holm-Bonferroni applied per metric family across qualifying splits (and pooled notes).

Usage (from PhysStroke-DSR repo root):
  # Full run (builds per-split .npz cache once, then runs all analyses):
  python scripts/17_cache_and_2level_bootstrap.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth

  # Instant re-analysis from existing .npz cache (e.g. changing --cluster-mode phash --phash-thr 8):
  python scripts/17_cache_and_2level_bootstrap.py --analyze-only --cluster-mode fname
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as skimage_ssim
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

ALL_SPLITS = [
    "data/sd7k_1024/test",
    "data/kligler/test",
    "data/kligler/train",
    "data/jung/test",
    "data/jung/train",
]
MODELS = ("A0_ssim", "A1", "A4")
METRICS = ("psnr", "ssim", "ssim_g11", "rmse", "lpips_alex", "lpips_vgg", "grad_cos", "sign_agree")
HIGHER_BETTER = {"psnr", "ssim", "ssim_g11", "grad_cos", "sign_agree"}


def split_slug(split_dir: str) -> str:
    return split_dir.replace("data/", "").replace("/", "_")


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


def infer_doc_cluster_id(filename: str) -> str:
    stem = Path(filename).stem
    m = re.match(r"^([A-Za-z]+\d+)[_-]\d+$", stem)
    if m:
        return m.group(1)
    parts = re.split(r"[_-]", stem)
    if len(parts) >= 3 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    if len(parts) == 2 and re.search(r"\d", parts[0]) and parts[1].isdigit():
        return parts[0]
    return stem


def compute_phash64(img_hwc_01: np.ndarray) -> np.ndarray:
    """64-bit DCT perceptual hash (pure NumPy/SciPy, no external imagehash dependency)."""
    u8 = np.clip(img_hwc_01 * 255.0, 0, 255).round().astype(np.uint8)
    pil_g = Image.fromarray(u8).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_g, dtype=np.float64)
    dct = dctn(arr, type=2, norm="ortho")
    low = dct[:8, :8].copy()
    med = np.median(low.flatten()[1:])  # exclude DC term
    bits = (low > med).astype(np.uint8).flatten()
    return bits  # shape (64,)


def cluster_by_phash(hashes: np.ndarray, thr: int) -> tuple[list[str], list[tuple[int, int, int]]]:
    """Connected-component clustering of GT images with Hamming distance <= thr."""
    n = len(hashes)
    if n == 0:
        return [], []
    # Pairwise Hamming distance matrix [N, N]
    diff = (hashes[:, None, :] != hashes[None, :, :]).sum(axis=2)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            d = int(diff[i, j])
            pairs.append((d, i, j))
            if d <= thr:
                union(i, j)

    roots = {}
    labels = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = f"ph{len(roots):03d}"
        labels.append(roots[r])
    pairs.sort(key=lambda t: t[0])
    return labels, pairs[:10]


def compute_ssim_gr_g11(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> float:
    return float(
        skimage_ssim(
            rgb2gray(pred_hwc),
            rgb2gray(gt_hwc),
            data_range=1.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            win_size=11,
        )
    )


def compute_stroke_edge_metrics(pred_hwc: np.ndarray, gt_hwc: np.ndarray, top_pct: float = 85.0) -> tuple[float, float]:
    y_gt = 0.299 * gt_hwc[..., 0] + 0.587 * gt_hwc[..., 1] + 0.114 * gt_hwc[..., 2]
    y_pr = 0.299 * pred_hwc[..., 0] + 0.587 * pred_hwc[..., 1] + 0.114 * pred_hwc[..., 2]

    def sobel(img: np.ndarray):
        gx = -img[:-2, :-2] + img[:-2, 2:] - 2.0 * img[1:-1, :-2] + 2.0 * img[1:-1, 2:] - img[2:, :-2] + img[2:, 2:]
        gy = -img[:-2, :-2] - 2.0 * img[:-2, 1:-1] - img[:-2, 2:] + img[2:, :-2] + 2.0 * img[2:, 1:-1] + img[2:, 2:]
        return gx, gy

    gx_gt, gy_gt = sobel(y_gt)
    gx_pr, gy_pr = sobel(y_pr)
    mag_gt = np.hypot(gx_gt, gy_gt)
    mask = mag_gt > max(float(np.percentile(mag_gt, top_pct)), 1e-4)
    if not np.any(mask):
        return 1.0, 1.0
    gxg, gyg = gx_gt[mask], gy_gt[mask]
    gxp, gyp = gx_pr[mask], gy_pr[mask]
    cos_sim = float(np.mean((gxg * gxp + gyg * gyp) / ((np.hypot(gxg, gyg) + 1e-8) * (np.hypot(gxp, gyp) + 1e-8))))
    sign_agree = float(0.5 * (np.mean((gxg * gxp) > 0) + np.mean((gyg * gyp) > 0)))
    return cos_sim, sign_agree


def eval_pair_all_metrics(pred_chw: torch.Tensor, gt_chw: torch.Tensor, lp_alex, lp_vgg, device: torch.device, compute_pair_metrics_fn) -> dict:
    pred_hwc = pred_chw.permute(1, 2, 0).numpy()
    gt_hwc = gt_chw.permute(1, 2, 0).numpy()
    base = compute_pair_metrics_fn(pred_hwc, gt_hwc)
    g11 = compute_ssim_gr_g11(pred_hwc, gt_hwc)
    cs, sg = compute_stroke_edge_metrics(pred_hwc, gt_hwc)

    p_t = pred_chw.unsqueeze(0).to(device) * 2.0 - 1.0
    g_t = gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0
    la = float(lp_alex(p_t, g_t).item())
    lv = float(lp_vgg(p_t, g_t).item())
    return {
        "psnr": float(base["psnr"]),
        "ssim": float(base["ssim"]),
        "ssim_g11": g11,
        "rmse": float(base["rmse"]),
        "lpips_alex": la,
        "lpips_vgg": lv,
        "grad_cos": cs,
        "sign_agree": sg,
    }


def load_physstroke(ckpt_path: Path, device: torch.device):
    from src.models.physstroke_dsr import PhysStrokeDSR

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


@torch.no_grad()
def build_split_cache(
    split_dir: str,
    cache_path: Path,
    fsenet,
    loaded_models: dict,
    seeds: list[int],
    lp_alex,
    lp_vgg,
    device: torch.device,
    max_side: int = 1024,
):
    from src.datasets.paired_dataset import PairedShadowDataset
    from src.metrics.visual_metrics import compute_pair_metrics

    ds = PairedShadowDataset(
        split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=max_side, augment=False
    )
    fnames_ds = []
    if hasattr(ds, "pairs"):
        for item in ds.pairs:
            fnames_ds.append(Path(item[0]).name if isinstance(item, (list, tuple)) else Path(item).name)
    elif hasattr(ds, "input_paths"):
        fnames_ds = [Path(p).name for p in ds.input_paths]

    n = len(ds)
    k = len(seeds)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    arrays = {
        "seeds": np.array(seeds, dtype=np.int64),
        "fnames": np.empty(n, dtype=object),
        "fname_clusters": np.empty(n, dtype=object),
        "gt_phash64": np.zeros((n, 64), dtype=np.uint8),
    }
    for mt in METRICS:
        arrays[f"Input_{mt}"] = np.zeros(n, dtype=np.float64)
        arrays[f"FSENet_{mt}"] = np.zeros(n, dtype=np.float64)
        for mname in MODELS:
            arrays[f"{mname}_{mt}"] = np.zeros((k, n), dtype=np.float64)

    for idx, batch in enumerate(tqdm(loader, desc=f"Cache {split_dir}")):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)
        inp_chw = x[0, :, :oh, :ow].float().clamp(0, 1).cpu()

        fname = str(batch["name"][0]) if "name" in batch else (fnames_ds[idx] if idx < len(fnames_ds) else f"{split_slug(split_dir)}_{idx}")
        arrays["fnames"][idx] = fname
        arrays["fname_clusters"][idx] = infer_doc_cluster_id(fname)
        arrays["gt_phash64"][idx] = compute_phash64(gt_chw.permute(1, 2, 0).numpy())

        # Input
        r_in = eval_pair_all_metrics(inp_chw, gt_chw, lp_alex, lp_vgg, device, compute_pair_metrics)
        for mt in METRICS:
            arrays[f"Input_{mt}"][idx] = r_in[mt]

        # FSENet
        x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        of = fsenet(x_fse)
        if isinstance(of, (list, tuple)):
            of = of[0]
        fse_chw = of[0, :, :oh, :ow].float().clamp(0, 1).cpu()
        r_fse = eval_pair_all_metrics(fse_chw, gt_chw, lp_alex, lp_vgg, device, compute_pair_metrics)
        for mt in METRICS:
            arrays[f"FSENet_{mt}"][idx] = r_fse[mt]

        # A0_ssim, A1, A4 x 5 seeds
        for mname in MODELS:
            for si, sd in enumerate(seeds):
                pr_chw = loaded_models[mname][sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()
                rm = eval_pair_all_metrics(pr_chw, gt_chw, lp_alex, lp_vgg, device, compute_pair_metrics)
                for mt in METRICS:
                    arrays[f"{mname}_{mt}"][si, idx] = rm[mt]

    # Convert object string arrays to fixed unicode for clean np.load(allow_pickle=False)
    arrays["fnames"] = np.asarray(arrays["fnames"].tolist(), dtype=str)
    arrays["fname_clusters"] = np.asarray(arrays["fname_clusters"].tolist(), dtype=str)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)
    print(f"[CACHED] {split_dir} (N={n}, K={k}) -> {cache_path}")


def two_level_bootstrap(
    diff_kn: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 2026
) -> tuple[list[float], float]:
    """Exact vectorized two-level hierarchical bootstrap (resample clusters C, then seeds K).

    Args:
      diff_kn: shape (K, N) matrix of paired differences prop(k, i) - base(k, i).
      clusters: length-N list of document cluster IDs.
    Returns:
      (ci95, p_boot) where p_boot = 2 * min((out <= 0).mean(), (out >= 0).mean()).
    """
    k, _ = diff_kn.shape
    arr_cl = np.asarray(clusters)
    uniq = sorted(set(clusters))
    c = len(uniq)

    c_sum = np.zeros((k, c), dtype=np.float64)
    c_cnt = np.zeros(c, dtype=np.float64)
    for ci, cl in enumerate(uniq):
        m = arr_cl == cl
        c_sum[:, ci] = diff_kn[:, m].sum(axis=1)
        c_cnt[ci] = float(m.sum())

    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    p_c = np.full(c, 1.0 / c)
    p_k = np.full(k, 1.0 / k)

    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        w_cl = rng.multinomial(c, p_c, size=b).astype(np.float64)  # (b, C)
        w_sd = rng.multinomial(k, p_k, size=b).astype(np.float64)  # (b, K)
        numer = ((w_sd @ c_sum) * w_cl).sum(axis=1)
        denom = k * (w_cl @ c_cnt)
        out[start : start + b] = numer / np.maximum(1.0, denom)

    ci95 = np.percentile(out, [2.5, 97.5]).tolist()
    p_boot = float(2.0 * min(np.mean(out <= 0.0), np.mean(out >= 0.0)))
    return ci95, p_boot


def holm_bonferroni(pvals: list[float]) -> list[float]:
    if not pvals:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    idx = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * arr[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def load_scope_data(cache_dir: Path, split_list: list[str]) -> dict | None:
    loaded = []
    for sp in split_list:
        p = cache_dir / f"cache_{split_slug(sp)}.npz"
        if p.exists():
            loaded.append((sp, np.load(p, allow_pickle=False)))
    if not loaded:
        return None
    out = {
        "seeds": loaded[0][1]["seeds"].tolist(),
        "fnames": np.concatenate([d["fnames"] for _, d in loaded]).tolist(),
        "fname_clusters": np.concatenate([d["fname_clusters"] for _, d in loaded]).tolist(),
        "gt_phash64": np.concatenate([d["gt_phash64"] for _, d in loaded], axis=0),
    }
    for mt in METRICS:
        out[f"Input_{mt}"] = np.concatenate([d[f"Input_{mt}"] for _, d in loaded], axis=0)
        out[f"FSENet_{mt}"] = np.concatenate([d[f"FSENet_{mt}"] for _, d in loaded], axis=0)
        for mname in MODELS:
            out[f"{mname}_{mt}"] = np.concatenate([d[f"{mname}_{mt}"] for _, d in loaded], axis=1)
    return out


def run_phase_b_analysis(cache_dir: Path, cluster_mode: str, phash_thr: int, min_clusters: int, n_boot: int) -> dict:
    report = {"cluster_mode": cluster_mode, "phash_thr": phash_thr, "min_clusters": min_clusters, "n_boot": n_boot}

    # 1) Independent GT pHash vs filename cluster audit
    print("\n================ 1. FILENAME vs GT pHash CLUSTER AUDIT ================")
    audit_scopes = [
        ("sd7k_test", ["data/sd7k_1024/test"]),
        ("kligler_test", ["data/kligler/test"]),
        ("kligler_train", ["data/kligler/train"]),
        ("Kligler_all", ["data/kligler/test", "data/kligler/train"]),
        ("jung_test", ["data/jung/test"]),
        ("jung_train", ["data/jung/train"]),
        ("Jung_all", ["data/jung/test", "data/jung/train"]),
    ]
    cluster_audit = {}
    for sname, sp_list in audit_scopes:
        data = load_scope_data(cache_dir, sp_list)
        if data is None:
            continue
        n = len(data["fnames"])
        c_fname = len(set(data["fname_clusters"]))
        sweep = {}
        closest_pairs = []
        for thr in (4, 6, 8, 10, 12):
            ph_labels, top_pairs = cluster_by_phash(data["gt_phash64"], thr=thr)
            sweep[str(thr)] = len(set(ph_labels))
            if thr == phash_thr:
                closest_pairs = [(d, data["fnames"][i], data["fnames"][j]) for d, i, j in top_pairs[:6]]
        cluster_audit[sname] = {
            "n_pages": n,
            "c_fname": c_fname,
            "c_phash_sweep": sweep,
            "sample_fnames": data["fnames"][:8],
            "closest_gt_pairs": closest_pairs,
        }
        sw_str = " | ".join(f"thr<={t}:{c}" for t, c in sweep.items())
        print(f"  {sname:14s} (N={n:3d}) | C_fname={c_fname:3d} | pHash: {sw_str}")
        print(f"    sample fnames : {data['fnames'][:6]}")
        if closest_pairs:
            cp_str = ", ".join(f"({a} ~ {b}: d={d})" for d, a, b in closest_pairs[:4])
            print(f"    closest GT    : {cp_str}")
    report["cluster_audit"] = cluster_audit

    # 2) Two-level hierarchical bootstrap across all 5 splits + pooled Kligler/Jung
    print(f"\n================ 2. TWO-LEVEL BOOTSTRAP (cluster={cluster_mode}, thr={phash_thr}, min_C={min_clusters}) ================")
    eval_scopes = [
        ("data/sd7k_1024/test", ["data/sd7k_1024/test"], True),
        ("data/kligler/test", ["data/kligler/test"], True),
        ("data/kligler/train", ["data/kligler/train"], True),
        ("data/jung/test", ["data/jung/test"], True),
        ("data/jung/train", ["data/jung/train"], True),
        ("Kligler_all", ["data/kligler/test", "data/kligler/train"], False),
        ("Jung_all", ["data/jung/test", "data/jung/train"], False),
    ]
    comparisons = [
        ("A1", "A0_ssim"),
        ("A4", "A1"),
        ("A4", "A0_ssim"),
        ("A4", "FSENet"),
        ("A1", "FSENet"),
        ("A0_ssim", "FSENet"),
        ("A4", "Input"),
        ("A1", "Input"),
    ]

    scopes_out = {}
    for sname, sp_list, is_primary_split in eval_scopes:
        data = load_scope_data(cache_dir, sp_list)
        if data is None:
            continue
        if cluster_mode == "phash":
            clusters, _ = cluster_by_phash(data["gt_phash64"], thr=phash_thr)
        else:
            clusters = data["fname_clusters"]
        n = len(clusters)
        c = len(set(clusters))
        descriptive_only = c < min_clusters

        means = {}
        for mn in ("Input", "FSENet") + MODELS:
            means[mn] = {mt: float(np.mean(data[f"{mn}_{mt}"])) for mt in METRICS}

        comp_out = {}
        for prop, base in comparisons:
            ckey = f"{prop}_minus_{base}"
            comp_out[ckey] = {}
            for mt in METRICS:
                p_arr = data[f"{prop}_{mt}"]  # (K, N)
                b_raw = data[f"{base}_{mt}"]  # (K, N) or (N,)
                b_arr = b_raw if b_raw.ndim == 2 else np.broadcast_to(b_raw[None, :], p_arr.shape)
                diff = p_arr - b_arr
                delta = float(diff.mean())
                if descriptive_only:
                    comp_out[ckey][mt] = {"delta": delta, "status": f"descriptive_only (C={c}<{min_clusters})"}
                else:
                    ci95, p_boot = two_level_bootstrap(diff, clusters, n_boot=n_boot)
                    comp_out[ckey][mt] = {
                        "delta": delta,
                        "ci95_2level": ci95,
                        "p_2level": p_boot,
                        "status": "inferential",
                    }
        scopes_out[sname] = {
            "n_pages": n,
            "n_clusters": c,
            "is_primary_split": is_primary_split,
            "descriptive_only": descriptive_only,
            "means": means,
            "comparisons": comp_out,
        }

    # Apply Holm-Bonferroni per (comparison, metric) across qualifying primary splits (C >= min_clusters)
    qual_primary = [s for s, v in scopes_out.items() if v["is_primary_split"] and not v["descriptive_only"]]
    for prop, base in comparisons:
        ckey = f"{prop}_minus_{base}"
        for mt in METRICS:
            pvals = [scopes_out[s]["comparisons"][ckey][mt]["p_2level"] for s in qual_primary]
            h_adj = holm_bonferroni(pvals)
            for s, hv in zip(qual_primary, h_adj):
                scopes_out[s]["comparisons"][ckey][mt]["p_holm_qual"] = hv
                scopes_out[s]["comparisons"][ckey][mt]["holm_m"] = len(qual_primary)

    # Pretty-print concise summary tables
    for sname, sv in scopes_out.items():
        tag = f" [DESCRIPTIVE ONLY: C={sv['n_clusters']}<{min_clusters}]" if sv["descriptive_only"] else ""
        print(f"\n=== {sname} (N={sv['n_pages']}, C={sv['n_clusters']}){tag} ===")
        for mn in ("Input", "FSENet") + MODELS:
            m = sv["means"][mn]
            print(
                f"  {mn:7s} | PSNR={m['psnr']:5.2f} | SSIM={m['ssim']:.4f} | g11={m['ssim_g11']:.4f} | "
                f"LP-Alex={m['lpips_alex']:.4f} | LP-VGG={m['lpips_vgg']:.4f}"
            )
        for prop, base in comparisons:
            ckey = f"{prop}_minus_{base}"
            bits = []
            for mt in ("psnr", "ssim", "ssim_g11", "lpips_alex", "lpips_vgg"):
                r = sv["comparisons"][ckey][mt]
                fmt = ".2f" if mt == "psnr" else ".4f"
                if sv["descriptive_only"]:
                    bits.append(f"{mt}:{r['delta']:+{fmt}} (desc)")
                else:
                    ci = r["ci95_2level"]
                    p_str = f"p={r['p_2level']:.4f}"
                    if "p_holm_qual" in r:
                        p_str += f"/H{r['holm_m']}={r['p_holm_qual']:.4f}"
                    bits.append(f"{mt}:{r['delta']:+{fmt}} [{ci[0]:+{fmt}},{ci[1]:+{fmt}}] ({p_str})")
            print(f"    {prop:7s}−{base:7s} | " + " | ".join(bits))

    report["scopes"] = scopes_out
    return report


def main():
    parser = argparse.ArgumentParser(description="Build per-page/per-seed .npz cache and run GT pHash + 2-level bootstrap.")
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, default=None, help="Required unless --analyze-only.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--ckpt-name", type=str, default="last.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--cache-dir", type=str, default="results/cache_lastpt_npz")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--cluster-mode", choices=["fname", "phash"], default="fname")
    parser.add_argument("--phash-thr", type=int, default=8)
    parser.add_argument("--min-clusters", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--out", type=str, default="results/eval_final_lastpt/two_level_bootstrap_summary.json")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)

    if not args.analyze_only:
        missing_splits = [
            sp for sp in ALL_SPLITS
            if Path(sp).exists() and (args.rebuild_cache or not (cache_dir / f"cache_{split_slug(sp)}.npz").exists())
        ]
        if missing_splits:
            if not args.fsenet_weight:
                raise ValueError("--fsenet-weight is required when building missing .npz caches.")
            import lpips

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            lp_alex = lpips.LPIPS(net="alex").to(device).eval()
            lp_vgg = lpips.LPIPS(net="vgg").to(device).eval()
            fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device)

            ckpt_dir = Path(args.ckpt_dir)
            loaded = {m: {} for m in MODELS}
            for mname in MODELS:
                for sd in args.seeds:
                    mod = load_physstroke(ckpt_dir / f"{mname}_seed{sd}" / args.ckpt_name, device)
                    if mod is not None:
                        loaded[mname][sd] = mod
            matched = sorted(set(loaded["A0_ssim"]) & set(loaded["A1"]) & set(loaded["A4"]))
            if not matched:
                raise RuntimeError("No matched A0_ssim/A1/A4 checkpoints found.")
            print(f"Building .npz caches for {len(missing_splits)} splits with seeds {matched}...")
            for sp in missing_splits:
                build_split_cache(
                    sp,
                    cache_dir / f"cache_{split_slug(sp)}.npz",
                    fsenet,
                    loaded,
                    matched,
                    lp_alex,
                    lp_vgg,
                    device,
                )

    report = run_phase_b_analysis(cache_dir, args.cluster_mode, args.phash_thr, args.min_clusters, args.n_boot)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved two-level bootstrap & pHash audit summary to: {out_path}")


if __name__ == "__main__":
    main()