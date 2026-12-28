"""Final validation script: A1/A4/A0_ssim last.pt OCR + unstratified document-clustered CIs + stroke-edge agreement.

Completes the remaining four checks under the primary last.pt (epoch 50) protocol:
  0) History audit: prints epochs 40..50 of results/runs/{A1_seed123,A1_seed999,A4_seed7}/history.csv
     to diagnose A1_seed123's epoch-50 SD7K PSNR drop (30.81 dB vs best epoch 45).
  1) Unstratified document-ID clustered bootstrap (B=10000) across Kligler (test, train, pooled)
     and Jung (test, train, pooled) for all 15 last.pt runs (A0_ssim, A1, A4 x 5 seeds) vs FSENet:
       - PSNR, SSIM (sk_def), SSIM (gr_g11 MATLAB-compatible), RMSE
       - Stroke-edge gradient cosine similarity & gradient-sign agreement on top-15% GT edges
         (directly testing Stage 2's stroke-polarity preservation role).
  2) 3-model x 5-seed last.pt Dual-Engine OCR (EasyOCR + Tesseract) on Kligler test & train:
       - Shadowed Input, FSENet, A0_ssim (5 seeds), A1 (5 seeds), A4 (5 seeds)
       - Reports seed-level 95% t-CI, paired & Welch p, page-level bootstrap CI, AND
         document-ID clustered bootstrap 95% CI for A1-A0_ssim, A4-A1, A4-A0_ssim,
         A1-FSENet, A4-FSENet, and A0_ssim-FSENet.
       - Exports updated Fig. 6 JSON with all 5 bars (Input, FSENet, A0_ssim, A1, A4).

Usage (from PhysStroke-DSR repo root):
  python scripts/16_eval_a1_ocr_and_clustered_fsenet.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth

Optional flags:
  --skip-part1          Skip Part 1 (unstratified clustered visual + stroke-edge)
  --skip-ocr            Skip Part 2 (OCR)
  --tesseract-cmd PATH  Explicit path to tesseract.exe on Windows
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as skimage_ssim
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

MODELS = ("A0_ssim", "A1", "A4")
ZERO_SHOT_SPLITS = [
    "data/kligler/test",
    "data/kligler/train",
    "data/jung/test",
    "data/jung/train",
]


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


def tensor_to_uint8_rgb(img_chw: torch.Tensor) -> np.ndarray:
    return (img_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def infer_doc_cluster_id(filename: str) -> str:
    """Extract base physical document ID from shadowed capture filename."""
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


def extract_dataset_filenames(ds, split_dir: str) -> list[str]:
    fnames = []
    if hasattr(ds, "pairs"):
        for item in ds.pairs:
            fnames.append(Path(item[0]).name if isinstance(item, (list, tuple)) else Path(item).name)
    elif hasattr(ds, "input_paths"):
        fnames = [Path(p).name for p in ds.input_paths]
    return fnames


def clustered_bootstrap_ci(vals: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 2026) -> list[float]:
    """Non-parametric cluster bootstrap resampling whole document clusters with replacement."""
    rng = np.random.default_rng(seed)
    arr_cl = np.asarray(clusters)
    uniq = sorted(set(clusters))
    c_list = [vals[arr_cl == c] for c in uniq]
    n_c = len(c_list)
    if n_c < 2:
        mu = float(np.mean(vals))
        return [mu, mu]

    c_sums = np.array([a.sum() for a in c_list], dtype=np.float64)
    c_cnts = np.array([len(a) for a in c_list], dtype=np.float64)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = c_sums[idx].sum(axis=1) / np.maximum(1.0, c_cnts[idx].sum(axis=1))
    return np.percentile(boot_means, [2.5, 97.5]).tolist()


def page_bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    if n < 2:
        mu = float(np.mean(vals))
        return [mu, mu]
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.percentile(vals[idx].mean(axis=1), [2.5, 97.5]).tolist()


def compute_ssim_gr_g11(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> float:
    """MATLAB-compatible grayscale Gaussian 11x11 SSIM."""
    pg = rgb2gray(pred_hwc)
    gg = rgb2gray(gt_hwc)
    return float(
        skimage_ssim(
            pg, gg, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, win_size=11
        )
    )


def compute_stroke_edge_metrics(pred_hwc: np.ndarray, gt_hwc: np.ndarray, top_pct: float = 85.0) -> tuple[float, float]:
    """Evaluate stroke-edge gradient direction & polarity sign agreement on top-15% GT edges.

    Returns:
      (grad_cosine, sign_agree):
        - grad_cosine: mean cosine similarity cos(∇Y_pred, ∇Y_gt) on strong GT stroke edges ([-1, 1], ↑).
        - sign_agree:  fraction of matching gradient signs along x and y on strong GT edges ([0, 1], ↑).
    """
    y_gt = 0.299 * gt_hwc[..., 0] + 0.587 * gt_hwc[..., 1] + 0.114 * gt_hwc[..., 2]
    y_pr = 0.299 * pred_hwc[..., 0] + 0.587 * pred_hwc[..., 1] + 0.114 * pred_hwc[..., 2]

    # Sobel 3x3 kernels via vectorized slices (fast, no extra deps)
    def sobel(img: np.ndarray):
        gx = (
            -img[:-2, :-2] + img[:-2, 2:]
            - 2.0 * img[1:-1, :-2] + 2.0 * img[1:-1, 2:]
            - img[2:, :-2] + img[2:, 2:]
        )
        gy = (
            -img[:-2, :-2] - 2.0 * img[:-2, 1:-1] - img[:-2, 2:]
            + img[2:, :-2] + 2.0 * img[2:, 1:-1] + img[2:, 2:]
        )
        return gx, gy

    gx_gt, gy_gt = sobel(y_gt)
    gx_pr, gy_pr = sobel(y_pr)

    mag_gt = np.hypot(gx_gt, gy_gt)
    thr = float(np.percentile(mag_gt, top_pct))
    mask = mag_gt > max(thr, 1e-4)
    if not np.any(mask):
        return 1.0, 1.0

    gxg, gyg = gx_gt[mask], gy_gt[mask]
    gxp, gyp = gx_pr[mask], gy_pr[mask]
    mag_g = np.hypot(gxg, gyg) + 1e-8
    mag_p = np.hypot(gxp, gyp) + 1e-8

    cos_sim = float(np.mean((gxg * gxp + gyg * gyp) / (mag_g * mag_p)))
    sign_x = np.mean((gxg * gxp) > 0)
    sign_y = np.mean((gyg * gyp) > 0)
    sign_agree = float(0.5 * (sign_x + sign_y))
    return cos_sim, sign_agree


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


# ---------------------------------------------------------------------------
# PART 0: history.csv audit for runs where best_epoch != 50
# ---------------------------------------------------------------------------
def run_part0_history_audit(runs_dir: Path) -> dict:
    print("\n================ 0. HISTORY.CSV AUDIT (NON-50 BEST EPOCHS) ================")
    targets = ["A1_seed123", "A1_seed999", "A4_seed7"]
    out = {}
    for run_name in targets:
        hp = runs_dir / run_name / "history.csv"
        if not hp.exists():
            print(f"  [MISS] {hp}")
            continue
        rows = []
        with hp.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
        tail = [r for r in rows if int(float(r.get("epoch", 0))) >= 40]
        out[run_name] = tail
        print(f"\n  --- {run_name} (epochs 40..50) ---")
        for r in tail:
            ep = r.get("epoch", "?")
            lr = r.get("lr", "?")
            loss = r.get("train_loss", r.get("loss", "?"))
            vpsnr = r.get("val_psnr", r.get("val_PSNR", "?"))
            vssim = r.get("val_ssim", r.get("val_SSIM", "?"))
            print(f"    ep={ep:>2s} | lr={lr} | loss={loss} | val_psnr={vpsnr} | val_ssim={vssim}")
    return out


# ---------------------------------------------------------------------------
# PART 1: Unstratified document-clustered bootstrap vs FSENet + Stroke-edge
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_part1_unstratified_clustered(
    ckpt_dir: Path, ckpt_name: str, seeds: list[int], fsenet, device: torch.device, max_side: int = 1024
) -> dict:
    print(f"\n================ 1. UNSTRATIFIED DOCUMENT-CLUSTERED CIs & STROKE-EDGE ({ckpt_name}) ================")
    loaded = {m: {} for m in MODELS}
    for mname in MODELS:
        for sd in seeds:
            mod = load_physstroke(ckpt_dir / f"{mname}_seed{sd}" / ckpt_name, device)
            if mod is not None:
                loaded[mname][sd] = mod
    matched = sorted(set(loaded["A0_ssim"]) & set(loaded["A1"]) & set(loaded["A4"]))
    print(f"Loaded matched seeds for A0_ssim/A1/A4 ({ckpt_name}): {matched}")

    # Collect per-page records for each split
    split_records = {}
    for sp in ZERO_SHOT_SPLITS:
        if not Path(sp).exists():
            continue
        ds = PairedShadowDataset(
            split_dir=sp, is_train=False, crop_size=None, resize_long_side=max_side, augment=False
        )
        fnames = extract_dataset_filenames(ds, sp)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

        recs = []
        for idx, batch in enumerate(tqdm(loader, desc=f"Clustered {sp}")):
            x = batch["input"].to(device)
            y = batch["target"]
            oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
            gt_hwc = y[0].float().clamp(0, 1).permute(1, 2, 0).numpy()
            fname = str(batch["name"][0]) if "name" in batch else (fnames[idx] if idx < len(fnames) else f"{Path(sp).name}_{idx}")
            cluster_id = infer_doc_cluster_id(fname)

            page_m = {"split": sp, "fname": fname, "cluster": cluster_id, "models": {}}

            # FSENet (deterministic)
            x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
            of = fsenet(x_fse)
            if isinstance(of, (list, tuple)):
                of = of[0]
            pf = of[0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
            rf = compute_pair_metrics(pf, gt_hwc)
            g11_f = compute_ssim_gr_g11(pf, gt_hwc)
            cos_f, sgn_f = compute_stroke_edge_metrics(pf, gt_hwc)
            page_m["models"]["FSENet"] = {
                "psnr": float(rf["psnr"]),
                "ssim": float(rf["ssim"]),
                "ssim_g11": g11_f,
                "rmse": float(rf["rmse"]),
                "grad_cos": cos_f,
                "sign_agree": sgn_f,
            }

            # PhysStroke models averaged across k=5 seeds per page
            for mname in MODELS:
                acc = {k: [] for k in ("psnr", "ssim", "ssim_g11", "rmse", "grad_cos", "sign_agree")}
                for sd in matched:
                    pr = loaded[mname][sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                    rm = compute_pair_metrics(pr, gt_hwc)
                    g11 = compute_ssim_gr_g11(pr, gt_hwc)
                    cs, sg = compute_stroke_edge_metrics(pr, gt_hwc)
                    acc["psnr"].append(float(rm["psnr"]))
                    acc["ssim"].append(float(rm["ssim"]))
                    acc["ssim_g11"].append(g11)
                    acc["rmse"].append(float(rm["rmse"]))
                    acc["grad_cos"].append(cs)
                    acc["sign_agree"].append(sg)
                page_m["models"][mname] = {k: float(np.mean(v)) for k, v in acc.items()}
                page_m["models"][f"{mname}_per_seed"] = acc

            recs.append(page_m)
        split_records[sp] = recs

    # Build evaluation scopes: individual splits + pooled Kligler & Jung
    scopes = [
        ("data/kligler/test", split_records.get("data/kligler/test", [])),
        ("data/kligler/train", split_records.get("data/kligler/train", [])),
        ("Kligler_all", split_records.get("data/kligler/test", []) + split_records.get("data/kligler/train", [])),
        ("data/jung/test", split_records.get("data/jung/test", [])),
        ("data/jung/train", split_records.get("data/jung/train", [])),
        ("Jung_all", split_records.get("data/jung/test", []) + split_records.get("data/jung/train", [])),
    ]

    comparisons = [
        ("A4", "FSENet"),
        ("A1", "FSENet"),
        ("A0_ssim", "FSENet"),
        ("A4", "A1"),
        ("A1", "A0_ssim"),
        ("A4", "A0_ssim"),
    ]
    metric_list = ("psnr", "ssim", "ssim_g11", "rmse", "grad_cos", "sign_agree")

    out = {"ckpt_name": ckpt_name, "seeds": matched, "scopes": {}}
    for scope_name, recs in scopes:
        if not recs:
            continue
        clusters = [r["cluster"] for r in recs]
        n_pages = len(recs)
        n_clusters = len(set(clusters))
        print(f"\n=== UNSTRATIFIED CLUSTERED: {scope_name} (N={n_pages} pages, C={n_clusters} document clusters) ===")

        # Raw model means
        means = {}
        for mn in ("FSENet",) + MODELS:
            means[mn] = {mt: float(np.mean([r["models"][mn][mt] for r in recs])) for mt in metric_list}
            print(
                f"  {mn:8s} | PSNR={means[mn]['psnr']:.2f} | SSIM={means[mn]['ssim']:.4f} | "
                f"gr_g11={means[mn]['ssim_g11']:.4f} | RMSE={means[mn]['rmse']:.2f} | "
                f"GradCos={means[mn]['grad_cos']:.4f} | SignAgr={means[mn]['sign_agree']:.4f}"
            )

        scope_out = {"n_pages": n_pages, "n_clusters": n_clusters, "means": means, "comparisons": {}}
        for prop, base in comparisons:
            ckey = f"{prop}_minus_{base}"
            scope_out["comparisons"][ckey] = {}
            parts_str = []
            for mt in metric_list:
                diffs = np.array([r["models"][prop][mt] - r["models"][base][mt] for r in recs], dtype=np.float64)
                ci_cl = clustered_bootstrap_ci(diffs, clusters)
                ci_pg = page_bootstrap_ci(diffs)
                higher_better = mt != "rmse"
                win_pct = float(np.mean(diffs > 0) * 100.0 if higher_better else np.mean(diffs < 0) * 100.0)
                scope_out["comparisons"][ckey][mt] = {
                    "delta": float(diffs.mean()),
                    "cluster_ci95": ci_cl,
                    "page_ci95": ci_pg,
                    "win_pct": win_pct,
                }
                if mt in ("psnr", "ssim", "ssim_g11", "grad_cos", "sign_agree"):
                    fmt = ".2f" if mt == "psnr" else ".4f"
                    parts_str.append(
                        f"{mt}:{diffs.mean():+{fmt}} [{ci_cl[0]:+{fmt}},{ci_cl[1]:+{fmt}}]"
                    )
            print(f"    {prop:7s} − {base:7s} | " + " | ".join(parts_str))
        out["scopes"][scope_name] = scope_out
    return out


# ---------------------------------------------------------------------------
# PART 2: 3-model x 5-seed last.pt Dual-Engine OCR with document-clustered CIs
# ---------------------------------------------------------------------------
def levenshtein_distance(seq1, seq2) -> int:
    if len(seq1) < len(seq2):
        seq1, seq2 = seq2, seq1
    prev = list(range(len(seq2) + 1))
    for i, c1 in enumerate(seq1, 1):
        curr = [i]
        for j, c2 in enumerate(seq2, 1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_ocr_rates(pred_text: str, gt_text: str) -> tuple[float, float]:
    gt_chars = " ".join(gt_text.split())
    pr_chars = " ".join(pred_text.split())
    cer = levenshtein_distance(pr_chars, gt_chars) / max(1, len(gt_chars))
    gt_words = gt_chars.split()
    pr_words = pr_chars.split()
    wer = levenshtein_distance(pr_words, gt_words) / max(1, len(gt_words))
    return float(cer), float(wer)


def run_ocr(img_rgb: np.ndarray, engine: str, easyocr_reader=None, tess_lang: str = "eng") -> str:
    if engine == "tesseract":
        import pytesseract
        return pytesseract.image_to_string(Image.fromarray(img_rgb), lang=tess_lang)
    elif engine == "easyocr":
        res = easyocr_reader.readtext(img_rgb, detail=0, paragraph=False)
        return " ".join(res)
    raise ValueError(f"Unknown engine: {engine}")


def summarize_ocr_pair(
    prop_seeds: np.ndarray,
    base_seeds: np.ndarray | None,
    prop_pages: np.ndarray,
    base_pages: np.ndarray,
    clusters: list[str],
) -> dict:
    """Compare prop (k seeds) vs base (k seeds or deterministic scalar when base_seeds is None)."""
    k = len(prop_seeds)
    t_crit = float(stats.t.ppf(0.975, k - 1)) if k > 1 else 0.0
    diff_pages = prop_pages - base_pages
    cl_ci = clustered_bootstrap_ci(diff_pages, clusters)
    pg_ci = page_bootstrap_ci(diff_pages)

    if base_seeds is not None:
        diff_s = prop_seeds - base_seeds
        delta = float(diff_s.mean())
        se = float(diff_s.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0
        _, p_pair = stats.ttest_rel(prop_seeds, base_seeds) if k > 1 else (0.0, 1.0)
        _, p_welch = stats.ttest_ind(prop_seeds, base_seeds, equal_var=False) if k > 1 else (0.0, 1.0)
        wins = int(np.sum(diff_s < 0))
        return {
            "delta": delta,
            "seed_t_ci95": [delta - t_crit * se, delta + t_crit * se],
            "cluster_boot_ci95": cl_ci,
            "page_boot_ci95": pg_ci,
            "paired_p": float(p_pair),
            "welch_p": float(p_welch),
            "wins": f"{wins}/{k}",
        }
    else:
        base_val = float(base_pages.mean())
        diff_s = prop_seeds - base_val
        delta = float(diff_s.mean())
        se = float(prop_seeds.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0
        _, p_1samp = stats.ttest_1samp(prop_seeds, base_val) if k > 1 else (0.0, 1.0)
        wins = int(np.sum(prop_seeds < base_val))
        return {
            "delta": delta,
            "seed_t_ci95": [delta - t_crit * se, delta + t_crit * se],
            "cluster_boot_ci95": cl_ci,
            "page_boot_ci95": pg_ci,
            "one_sample_p": float(p_1samp),
            "wins": f"{wins}/{k}",
        }


@torch.no_grad()
def evaluate_split_ocr_3models(
    split_dir: str,
    fsenet,
    loaded_models: dict,
    seeds: list[int],
    engines: list[str],
    min_chars_map: dict[str, int],
    easyocr_reader,
    device: torch.device,
    max_side: int = 1024,
) -> dict:
    ds = PairedShadowDataset(
        split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=max_side, augment=False
    )
    fnames = extract_dataset_filenames(ds, split_dir)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    model_keys = ["Input", "FSENet"] + [f"{m}_s{s}" for m in MODELS for s in seeds]
    pages = {eng: {mk: {"cer": [], "wer": []} for mk in model_keys} for eng in engines}
    page_clusters = {eng: [] for eng in engines}

    for idx, batch in enumerate(tqdm(loader, desc=f"OCR {split_dir}")):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_rgb = tensor_to_uint8_rgb(y[0].float().clamp(0, 1))
        fname = str(batch["name"][0]) if "name" in batch else (fnames[idx] if idx < len(fnames) else f"{Path(split_dir).name}_{idx}")
        cl_id = infer_doc_cluster_id(fname)

        gt_texts = {}
        for eng in engines:
            txt = run_ocr(gt_rgb, eng, easyocr_reader=easyocr_reader)
            if len(" ".join(txt.split())) >= min_chars_map[eng]:
                gt_texts[eng] = txt
        if not gt_texts:
            continue

        imgs = {"Input": tensor_to_uint8_rgb(x[0, :, :oh, :ow].float().clamp(0, 1).cpu())}
        x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        out_fse = fsenet(x_fse)
        if isinstance(out_fse, (list, tuple)):
            out_fse = out_fse[0]
        imgs["FSENet"] = tensor_to_uint8_rgb(out_fse[0, :, :oh, :ow].float().clamp(0, 1).cpu())

        for mname in MODELS:
            for sd in seeds:
                imgs[f"{mname}_s{sd}"] = tensor_to_uint8_rgb(
                    loaded_models[mname][sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()
                )

        for eng, gt_txt in gt_texts.items():
            page_clusters[eng].append(cl_id)
            for mk in model_keys:
                pr_txt = run_ocr(imgs[mk], eng, easyocr_reader=easyocr_reader)
                c, w = compute_ocr_rates(pr_txt, gt_txt)
                pages[eng][mk]["cer"].append(c)
                pages[eng][mk]["wer"].append(w)

    out = {}
    for eng in engines:
        n_pages = len(pages[eng]["Input"]["cer"])
        if n_pages == 0:
            continue
        clusters = page_clusters[eng]
        n_cl = len(set(clusters))
        eng_res = {
            "n_pages": n_pages,
            "n_clusters": n_cl,
            "min_chars": min_chars_map[eng],
            "seeds": seeds,
            "per_seed": {},
        }

        print(f"\n=== {eng.upper()} (last.pt) | {split_dir} (N={n_pages} pages, C={n_cl} clusters, min_chars={min_chars_map[eng]}, k={len(seeds)} seeds) ===")
        for metric in ("cer", "wer"):
            inp_pages = np.asarray(pages[eng]["Input"][metric], dtype=np.float64)
            fse_pages = np.asarray(pages[eng]["FSENet"][metric], dtype=np.float64)
            seed_means = {}
            page_means = {}
            for mname in MODELS:
                seed_means[mname] = np.array([np.mean(pages[eng][f"{mname}_s{s}"][metric]) for s in seeds], dtype=np.float64)
                page_means[mname] = np.mean(np.stack([pages[eng][f"{mname}_s{s}"][metric] for s in seeds], axis=0), axis=0)

            eng_res["per_seed"][metric] = {
                "Input": float(inp_pages.mean()),
                "FSENet": float(fse_pages.mean()),
                **{mname: {str(s): float(v) for s, v in zip(seeds, seed_means[mname])} for mname in MODELS},
            }
            m_res = {
                "input": float(inp_pages.mean()),
                "fsenet": float(fse_pages.mean()),
                "A0_ssim_mean": float(seed_means["A0_ssim"].mean()),
                "A0_ssim_std": float(seed_means["A0_ssim"].std(ddof=1)),
                "A1_mean": float(seed_means["A1"].mean()),
                "A1_std": float(seed_means["A1"].std(ddof=1)),
                "A4_mean": float(seed_means["A4"].mean()),
                "A4_std": float(seed_means["A4"].std(ddof=1)),
                "comparisons": {
                    "A1_minus_A0_ssim": summarize_ocr_pair(seed_means["A1"], seed_means["A0_ssim"], page_means["A1"], page_means["A0_ssim"], clusters),
                    "A4_minus_A1": summarize_ocr_pair(seed_means["A4"], seed_means["A1"], page_means["A4"], page_means["A1"], clusters),
                    "A4_minus_A0_ssim": summarize_ocr_pair(seed_means["A4"], seed_means["A0_ssim"], page_means["A4"], page_means["A0_ssim"], clusters),
                    "A1_minus_FSENet": summarize_ocr_pair(seed_means["A1"], None, page_means["A1"], fse_pages, clusters),
                    "A4_minus_FSENet": summarize_ocr_pair(seed_means["A4"], None, page_means["A4"], fse_pages, clusters),
                    "A0_ssim_minus_FSENet": summarize_ocr_pair(seed_means["A0_ssim"], None, page_means["A0_ssim"], fse_pages, clusters),
                },
            }
            eng_res[metric] = m_res
            print(
                f"  {metric.upper()} (↓) | Input={m_res['input']:.4f} | FSENet={m_res['fsenet']:.4f} | "
                f"A0_ssim={m_res['A0_ssim_mean']:.4f}±{m_res['A0_ssim_std']:.4f} | "
                f"A1={m_res['A1_mean']:.4f}±{m_res['A1_std']:.4f} | "
                f"A4={m_res['A4_mean']:.4f}±{m_res['A4_std']:.4f}"
            )
            for cname, cr in m_res["comparisons"].items():
                p_str = f"pair p={cr['paired_p']:.4f}, W={cr['welch_p']:.4f}" if "paired_p" in cr else f"1-samp p={cr['one_sample_p']:.4f}"
                print(
                    f"    {cname:20s}: Δ={cr['delta']:+.4f} | seed t-CI [{cr['seed_t_ci95'][0]:+.4f},{cr['seed_t_ci95'][1]:+.4f}] | "
                    f"cluster CI [{cr['cluster_boot_ci95'][0]:+.4f},{cr['cluster_boot_ci95'][1]:+.4f}] | "
                    f"page CI [{cr['page_boot_ci95'][0]:+.4f},{cr['page_boot_ci95'][1]:+.4f}] ({p_str}, wins={cr['wins']})"
                )
        out[eng] = eng_res
    return out


def build_fig6_export(ocr_report: dict) -> dict:
    panels = []
    order = [
        ("easyocr", "data/kligler/test", "EasyOCR — Kligler test"),
        ("easyocr", "data/kligler/train", "EasyOCR — Kligler train"),
        ("tesseract", "data/kligler/test", "Tesseract — Kligler test"),
        ("tesseract", "data/kligler/train", "Tesseract — Kligler train"),
    ]
    for eng, sp, title_base in order:
        if sp not in ocr_report or eng not in ocr_report[sp]:
            continue
        r = ocr_report[sp][eng]
        c, w = r["cer"], r["wer"]
        panels.append({
            "title": f"{title_base} (N={r['n_pages']}, C={r['n_clusters']})",
            "models": ["Input", "FSENet", "A0_ssim", "A1", "A4"],
            "cer_mean": [c["input"], c["fsenet"], c["A0_ssim_mean"], c["A1_mean"], c["A4_mean"]],
            "cer_std": [0.0, 0.0, c["A0_ssim_std"], c["A1_std"], c["A4_std"]],
            "wer_mean": [w["input"], w["fsenet"], w["A0_ssim_mean"], w["A1_mean"], w["A4_mean"]],
            "wer_std": [0.0, 0.0, w["A0_ssim_std"], w["A1_std"], w["A4_std"]],
        })
    return {"is_multiseed": True, "ckpt_name": "last.pt", "panels": panels}


def main():
    parser = argparse.ArgumentParser(description="Final last.pt validation: history audit + unstratified clustered CIs + 3-model OCR.")
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--ckpt-name", type=str, default="last.pt")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--min-chars-easyocr", type=int, default=20)
    parser.add_argument("--min-chars-tesseract", type=int, default=80)
    parser.add_argument("--tesseract-cmd", type=str, default=None)
    parser.add_argument("--skip-part1", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/eval_final_lastpt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "final_validation_lastpt.json"

    report = {"ckpt_name": args.ckpt_name}
    report["part0_history_audit"] = run_part0_history_audit(Path(args.runs_dir))

    fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device)

    if not args.skip_part1:
        report["part1_unstratified_clustered"] = run_part1_unstratified_clustered(
            ckpt_dir, args.ckpt_name, args.seeds, fsenet, device
        )
        # Save checkpoint immediately before starting long OCR pass
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[CHECKPOINT SAVED] Part 0 + Part 1 saved to: {summary_path}")

    if not args.skip_ocr:
        print(f"\n================ 2. 3-MODEL x 5-SEED DUAL-ENGINE OCR ({args.ckpt_name}) ================")
        import easyocr
        import pytesseract

        if args.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
        elif shutil.which("tesseract") is None:
            candidates = [
                Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
                Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
            ]
            for cand in candidates:
                if cand.exists():
                    pytesseract.pytesseract.tesseract_cmd = str(cand)
                    print(f"[INFO] Auto-detected Tesseract at: {cand}")
                    break

        easyocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
        loaded = {m: {} for m in MODELS}
        for mname in MODELS:
            for sd in args.seeds:
                mod = load_physstroke(ckpt_dir / f"{mname}_seed{sd}" / args.ckpt_name, device)
                if mod is not None:
                    loaded[mname][sd] = mod
        matched = sorted(set(loaded["A0_ssim"]) & set(loaded["A1"]) & set(loaded["A4"]))
        print(f"Loaded {len(matched)}/{len(args.seeds)} matched seeds for OCR ({args.ckpt_name}): {matched}")

        min_chars_map = {"easyocr": args.min_chars_easyocr, "tesseract": args.min_chars_tesseract}
        ocr_report = {}
        for sp in ("data/kligler/test", "data/kligler/train"):
            if Path(sp).exists():
                ocr_report[sp] = evaluate_split_ocr_3models(
                    sp, fsenet, loaded, matched, ["easyocr", "tesseract"], min_chars_map, easyocr_reader, device
                )
        report["part2_ocr_3models"] = ocr_report
        fig6_path = out_dir / "ocr_for_fig6_3models_lastpt.json"
        fig6_path.write_text(json.dumps(build_fig6_export(ocr_report), indent=2), encoding="utf-8")
        print(f"Saved 3-model Fig. 6 JSON to: {fig6_path}")

    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete final validation report to: {summary_path}")


if __name__ == "__main__":
    main()