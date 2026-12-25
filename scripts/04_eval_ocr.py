"""Downstream OCR Evaluation (CER / WER + Paired Wilcoxon) for PhysStroke-DSR."""
import argparse
import os
import shutil
import sys
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
from PIL import Image
import pytesseract
from scipy.stats import wilcoxon
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.models.physstroke_dsr import PhysStrokeDSR


def configure_tesseract():
    if shutil.which("tesseract"):
        return
    for cand in [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]:
        if os.path.exists(cand):
            pytesseract.pytesseract.tesseract_cmd = cand
            return
    raise RuntimeError("Tesseract CLI bulunamadi!")


def ocr_text(img_u8: np.ndarray, lang: str = "eng") -> str:
    txt = pytesseract.image_to_string(Image.fromarray(img_u8), lang=lang, config="--psm 3")
    return " ".join(txt.split())


def to_u8(t: torch.Tensor) -> np.ndarray:
    return (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    m = PhysStrokeDSR(
        base_channels=cfg["model"]["base_channels"],
        num_blocks=tuple(cfg["model"]["num_blocks"]),
        use_illum_field=cfg["model"]["use_illum_field"],
        use_gated_stroke=cfg["model"]["use_gated_stroke"],
    ).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m


def bootstrap_ci(diff: np.ndarray, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str, required=True)
    parser.add_argument("--proposed", type=str, required=True)
    parser.add_argument("--split-dir", type=str, default="data/kligler/test")
    parser.add_argument("--lang", type=str, default="eng")
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--out-dir", type=str, default="results/eval_ocr")
    args = parser.parse_args()

    configure_tesseract()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_base = load_model(Path(args.baseline), device)
    m_prop = load_model(Path(args.proposed), device)

    ds = PairedShadowDataset(args.split_dir, is_train=False, crop_size=None, resize_long_side=args.max_side, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    rows = []
    for batch in tqdm(loader, desc=f"OCR {Path(args.split_dir).parent.name}"):
        x = batch["input"].to(device)
        y = batch["target"]
        h, w = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        stem = batch["stem"][0]

        ref = ocr_text(to_u8(y[0]), lang=args.lang)
        if len(ref) < args.min_chars or len(ref.split()) < 15:
            continue

        t_inp = ocr_text(to_u8(x[0, :, :h, :w]), lang=args.lang)
        t_base = ocr_text(to_u8(m_base(x)["pred"][0, :, :h, :w]), lang=args.lang)
        t_prop = ocr_text(to_u8(m_prop(x)["pred"][0, :, :h, :w]), lang=args.lang)

        rows.append({
            "stem": stem,
            "ref_chars": len(ref),
            "cer_input": jiwer.cer(ref, t_inp),
            "cer_base": jiwer.cer(ref, t_base),
            "cer_prop": jiwer.cer(ref, t_prop),
            "wer_input": jiwer.wer(ref, t_inp),
            "wer_base": jiwer.wer(ref, t_base),
            "wer_prop": jiwer.wer(ref, t_prop),
        })

    df = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_tag = Path(args.split_dir).parent.name + "_" + Path(args.split_dir).name
    csv_p = out_dir / f"ocr_{split_tag}.csv"
    df.to_csv(csv_p, index=False)

    print("\n" + "=" * 82)
    print(f"OCR Evaluation on {args.split_dir} (N={len(df)} text pages, min_chars={args.min_chars})")
    print(f"  Baseline : {Path(args.baseline).parent.name}")
    print(f"  Proposed : {Path(args.proposed).parent.name}")
    print("=" * 82)
    for m in ["cer", "wer"]:
        inp = df[f"{m}_input"].to_numpy()
        b = df[f"{m}_base"].to_numpy()
        p = df[f"{m}_prop"].to_numpy()
        diff = p - b
        lo, hi = bootstrap_ci(diff)
        nonzero = diff[diff != 0]
        pval = float(wilcoxon(p, b, alternative="two-sided")[1]) if len(nonzero) > 0 else 1.0
        wins = int(np.sum(p < b))
        ties = int(np.sum(p == b))
        print(
            f"{m.upper()} (↓) | Input={inp.mean():.4f} | Base={b.mean():.4f} | Prop={p.mean():.4f} "
            f"| Δ(Prop-Base)={diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | Wins={wins}/{len(df)} (ties={ties}) | p={pval:.2e}"
        )
    print(f"CSV kaydedildi: {csv_p}")
    print("=" * 82)


if __name__ == "__main__":
    main()
