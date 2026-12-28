"""Multi-seed (k=5) zero-shot OCR evaluation (EasyOCR + Tesseract) on Kligler test & train.

Evaluates:
  - Shadowed Input
  - Deterministic FSENet/DocShadow (SD7K.pth)
  - A0_ssim (5 seeds: 42, 123, 2026, 7, 999)
  - PhysStroke-DSR A4 (5 seeds: 42, 123, 2026, 7, 999)

Protocol:
  - Identical GT-based min_chars filter applied per engine across all models and seeds.
  - Per-page CER and WER are averaged across qualifying pages to yield one scalar per seed (k=5).
  - Computes seed-level mean +- std, paired A4 - A0_ssim (95% t-CI, paired & Welch p, wins/5),
    A4 (5-seed) vs deterministic FSENet (95% t-CI, 1-sample t p, wins/5), and page-level
    bootstrap 95% CI (B=10000) capturing test-set page variance.
  - Exports both full JSON and a Fig. 6 JSON directly compatible with:
      python scripts/10_generate_paper_assets.py --ocr-json results/eval_ocr_multiseed/ocr_for_fig6.json

Usage (from PhysStroke-DSR repo root):
  python scripts/13_eval_ocr_multiseed.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.models.physstroke_dsr import PhysStrokeDSR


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


def compute_ocr_rates(pred_text: str, gt_text: str):
    gt_chars = " ".join(gt_text.split())
    pr_chars = " ".join(pred_text.split())
    cer = levenshtein_distance(pr_chars, gt_chars) / max(1, len(gt_chars))
    gt_words = gt_chars.split()
    pr_words = pr_chars.split()
    wer = levenshtein_distance(pr_words, gt_words) / max(1, len(gt_words))
    return float(cer), float(wer)


def tensor_to_uint8_rgb(img_chw: torch.Tensor) -> np.ndarray:
    return (img_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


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


def run_ocr(img_rgb: np.ndarray, engine: str, easyocr_reader=None, tess_lang: str = "eng") -> str:
    if engine == "tesseract":
        import pytesseract
        return pytesseract.image_to_string(Image.fromarray(img_rgb), lang=tess_lang)
    elif engine == "easyocr":
        res = easyocr_reader.readtext(img_rgb, detail=0, paragraph=False)
        return " ".join(res)
    raise ValueError(f"Unknown engine: {engine}")


def page_bootstrap_ci(diff_pages: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(diff_pages)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff_pages[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def summarize_seed_comparison(a4_seeds: np.ndarray, a0_seeds: np.ndarray, fse_val: float, a4_page_mean: np.ndarray, fse_pages: np.ndarray) -> dict:
    k = len(a4_seeds)
    t_crit = float(stats.t.ppf(0.975, k - 1)) if k > 1 else 0.0

    # A4 - A0_ssim (paired across seeds; lower CER/WER is better)
    diff_a0 = a4_seeds - a0_seeds
    d_a0 = float(diff_a0.mean())
    se_a0 = float(diff_a0.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0
    ci_a0 = [d_a0 - t_crit * se_a0, d_a0 + t_crit * se_a0]
    _, p_pair = stats.ttest_rel(a4_seeds, a0_seeds) if k > 1 else (0.0, 1.0)
    _, p_welch = stats.ttest_ind(a4_seeds, a0_seeds, equal_var=False) if k > 1 else (0.0, 1.0)
    wins_a0 = int(np.sum(diff_a0 < 0))

    # A4 (k seeds) vs deterministic FSENet
    diff_fse = a4_seeds - fse_val
    d_fse = float(diff_fse.mean())
    se_fse = float(a4_seeds.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0
    ci_fse = [d_fse - t_crit * se_fse, d_fse + t_crit * se_fse]
    _, p_1samp = stats.ttest_1samp(a4_seeds, fse_val) if k > 1 else (0.0, 1.0)
    wins_fse = int(np.sum(a4_seeds < fse_val))

    # Page-level bootstrap CI for (mean-across-seeds A4 - FSENet)
    page_ci_fse = page_bootstrap_ci(a4_page_mean - fse_pages)

    return {
        "a0_mean": float(a0_seeds.mean()),
        "a0_std": float(a0_seeds.std(ddof=1)) if k > 1 else 0.0,
        "a4_mean": float(a4_seeds.mean()),
        "a4_std": float(a4_seeds.std(ddof=1)) if k > 1 else 0.0,
        "fsenet": float(fse_val),
        "a4_minus_a0": {
            "delta": d_a0,
            "t_ci95": ci_a0,
            "paired_p": float(p_pair),
            "welch_p": float(p_welch),
            "wins": f"{wins_a0}/{k}",
        },
        "a4_minus_fsenet": {
            "delta": d_fse,
            "seed_t_ci95": ci_fse,
            "page_boot_ci95": page_ci_fse,
            "one_sample_p": float(p_1samp),
            "wins": f"{wins_fse}/{k}",
        },
    }


@torch.no_grad()
def evaluate_split_ocr(
    split_dir: str,
    fsenet,
    a0_models: dict,
    a4_models: dict,
    engines: list[str],
    min_chars_map: dict[str, int],
    easyocr_reader,
    device: torch.device,
    max_side: int = 1024,
) -> dict:
    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    seeds = sorted(set(a0_models.keys()) & set(a4_models.keys()))
    model_keys = ["Input", "FSENet"] + [f"A0_ssim_s{s}" for s in seeds] + [f"A4_s{s}" for s in seeds]

    # Store per-page CER/WER for each engine & model
    pages = {eng: {mk: {"cer": [], "wer": []} for mk in model_keys} for eng in engines}

    for batch in tqdm(loader, desc=f"OCR {split_dir}"):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_rgb = tensor_to_uint8_rgb(y[0].float().clamp(0, 1))

        # Check GT qualification per engine BEFORE running inference if neither engine qualifies
        gt_texts = {}
        for eng in engines:
            txt = run_ocr(gt_rgb, eng, easyocr_reader=easyocr_reader)
            if len(" ".join(txt.split())) >= min_chars_map[eng]:
                gt_texts[eng] = txt
        if not gt_texts:
            continue

        # Run model inference once for this page
        imgs = {"Input": tensor_to_uint8_rgb(x[0, :, :oh, :ow].float().clamp(0, 1).cpu())}

        x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        out_fse = fsenet(x_fse)
        if isinstance(out_fse, (list, tuple)):
            out_fse = out_fse[0]
        imgs["FSENet"] = tensor_to_uint8_rgb(out_fse[0, :, :oh, :ow].float().clamp(0, 1).cpu())

        for sd in seeds:
            imgs[f"A0_ssim_s{sd}"] = tensor_to_uint8_rgb(a0_models[sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu())
            imgs[f"A4_s{sd}"] = tensor_to_uint8_rgb(a4_models[sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu())

        for eng, gt_txt in gt_texts.items():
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
        eng_res = {"n_pages": n_pages, "min_chars": min_chars_map[eng], "seeds": seeds, "per_seed": {}}
        for metric in ("cer", "wer"):
            inp_mean = float(np.mean(pages[eng]["Input"][metric]))
            fse_pages = np.asarray(pages[eng]["FSENet"][metric], dtype=np.float64)
            fse_mean = float(fse_pages.mean())

            a0_seed_means = np.array([np.mean(pages[eng][f"A0_ssim_s{s}"][metric]) for s in seeds], dtype=np.float64)
            a4_seed_means = np.array([np.mean(pages[eng][f"A4_s{s}"][metric]) for s in seeds], dtype=np.float64)
            a4_page_mean = np.mean(
                np.stack([pages[eng][f"A4_s{s}"][metric] for s in seeds], axis=0),
                axis=0,
            )

            eng_res["per_seed"][metric] = {
                "Input": inp_mean,
                "FSENet": fse_mean,
                "A0_ssim": {str(s): float(v) for s, v in zip(seeds, a0_seed_means)},
                "A4": {str(s): float(v) for s, v in zip(seeds, a4_seed_means)},
            }
            eng_res[metric] = summarize_seed_comparison(a4_seed_means, a0_seed_means, fse_mean, a4_page_mean, fse_pages)
            eng_res[metric]["input"] = inp_mean

        out[eng] = eng_res

        print(f"\n=== {eng.upper()} | {split_dir} (N={n_pages} pages, min_chars={min_chars_map[eng]}, k={len(seeds)} seeds) ===")
        for metric in ("cer", "wer"):
            r = eng_res[metric]
            c0 = r["a4_minus_a0"]
            cf = r["a4_minus_fsenet"]
            print(
                f"  {metric.upper()} (↓) | Input={r['input']:.4f} | FSENet={r['fsenet']:.4f} | "
                f"A0_ssim={r['a0_mean']:.4f}±{r['a0_std']:.4f} | A4={r['a4_mean']:.4f}±{r['a4_std']:.4f}"
            )
            print(
                f"    A4 - A0_ssim : Δ={c0['delta']:+.4f} [95% t-CI: {c0['t_ci95'][0]:+.4f}, {c0['t_ci95'][1]:+.4f}] "
                f"(pair p={c0['paired_p']:.4f}, Welch p={c0['welch_p']:.4f}, wins={c0['wins']})"
            )
            print(
                f"    A4 - FSENet  : Δ={cf['delta']:+.4f} [seed t-CI: {cf['seed_t_ci95'][0]:+.4f}, {cf['seed_t_ci95'][1]:+.4f}] "
                f"[page boot-CI: {cf['page_boot_ci95'][0]:+.4f}, {cf['page_boot_ci95'][1]:+.4f}] "
                f"(1-samp p={cf['one_sample_p']:.4f}, wins={cf['wins']})"
            )
    return out


def build_fig6_export(report: dict) -> dict:
    panels = []
    order = [
        ("easyocr", "data/kligler/test", "EasyOCR — Kligler test"),
        ("easyocr", "data/kligler/train", "EasyOCR — Kligler train"),
        ("tesseract", "data/kligler/test", "Tesseract — Kligler test"),
        ("tesseract", "data/kligler/train", "Tesseract — Kligler train"),
    ]
    for eng, sp, title_base in order:
        if sp not in report or eng not in report[sp]:
            continue
        r = report[sp][eng]
        c, w = r["cer"], r["wer"]
        panels.append({
            "title": f"{title_base} (N={r['n_pages']})",
            "models": ["Input", "FSENet", "A0_ssim", "A4"],
            "cer_mean": [c["input"], c["fsenet"], c["a0_mean"], c["a4_mean"]],
            "cer_std": [0.0, 0.0, c["a0_std"], c["a4_std"]],
            "wer_mean": [w["input"], w["fsenet"], w["a0_mean"], w["a4_mean"]],
            "wer_std": [0.0, 0.0, w["a0_std"], w["a4_std"]],
        })
    return {"is_multiseed": True, "panels": panels}


def main():
    parser = argparse.ArgumentParser(description="5-seed Kligler EasyOCR + Tesseract evaluation.")
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--min-chars-easyocr", type=int, default=20)
    parser.add_argument("--min-chars-tesseract", type=int, default=80)
    parser.add_argument("--skip-easyocr", action="store_true")
    parser.add_argument("--skip-tesseract", action="store_true")
    parser.add_argument("--tesseract-cmd", type=str, default=None, help="Optional explicit path to tesseract.exe")
    parser.add_argument("--out-dir", type=str, default="results/eval_ocr_multiseed")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engines = []
    easyocr_reader = None
    if not args.skip_easyocr:
        import easyocr
        engines.append("easyocr")
        easyocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    if not args.skip_tesseract:
        import os
        import shutil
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
        engines.append("tesseract")
    if not engines:
        raise ValueError("At least one OCR engine must be enabled.")

    fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device)
    a0_models, a4_models = {}, {}
    for sd in args.seeds:
        m0 = load_physstroke(Path(args.ckpt_dir) / f"A0_ssim_seed{sd}" / "best.pt", device)
        m4 = load_physstroke(Path(args.ckpt_dir) / f"A4_seed{sd}" / "best.pt", device)
        if m0 is not None and m4 is not None:
            a0_models[sd] = m0
            a4_models[sd] = m4
    if not a4_models:
        raise RuntimeError("No matched A0_ssim / A4 seed checkpoints found.")
    print(f"Loaded {len(a4_models)}/{len(args.seeds)} matched seed pairs: {sorted(a4_models.keys())}")

    min_chars_map = {"easyocr": args.min_chars_easyocr, "tesseract": args.min_chars_tesseract}
    report = {}
    for sp in ("data/kligler/test", "data/kligler/train"):
        if Path(sp).exists():
            report[sp] = evaluate_split_ocr(
                sp, fsenet, a0_models, a4_models, engines, min_chars_map, easyocr_reader, device
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / "ocr_multiseed_summary.json"
    fig6_path = out_dir / "ocr_for_fig6.json"
    full_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    fig6_path.write_text(json.dumps(build_fig6_export(report), indent=2), encoding="utf-8")
    print(f"\nSaved full 5-seed OCR summary to: {full_path}")
    print(f"Saved Fig. 6 JSON to:             {fig6_path}")


if __name__ == "__main__":
    main()