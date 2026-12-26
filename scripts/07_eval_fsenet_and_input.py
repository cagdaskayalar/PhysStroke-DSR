"""Evaluate Shadowed Input and Official FSENet/DocShadow (ICCV 2023) vs PhysStroke-DSR (A4).

Measures:
  1) Shadowed Input metrics on SD7K test, Kligler (test/train), Jung (test/train)
  2) FSENet/DocShadow same-GPU (RTX 5080) speed, peak VRAM, Params, and GFLOPs/GMACs
  3) FSENet/DocShadow vs A4 paired visual metrics (PSNR, SSIM, RMSE, LPIPS + Wilcoxon)
  4) FSENet/DocShadow vs A4 zero-shot Tesseract OCR on Kligler train & test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lpips
import numpy as np
from PIL import Image
import pytesseract
from scipy.stats import wilcoxon
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.metrics.visual_metrics import compute_pair_metrics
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
    return cer, wer, len(gt_chars)


def ocr_tensor(img_chw: torch.Tensor, lang: str = "eng") -> str:
    arr = (img_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return pytesseract.image_to_string(Image.fromarray(arr), lang=lang)


def pad_to_multiple(x: torch.Tensor, mult: int = 32):
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


def load_a4_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})
    mcfg = cfg.get("model", {})
    model = PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", True),
        use_gated_stroke=mcfg.get("use_gated_stroke", True),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_fsenet_model(repo_dir: str, weight_path: str, device: torch.device):
    repo_path = Path(repo_dir).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"DocShadow-SD7K repo not found at: {repo_path}")
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    from models import Model  # noqa: E402

    model = Model().to(device)
    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        state = ckpt.get("state_dict", ckpt.get("model", ckpt))
    else:
        state = ckpt
    cleaned = {}
    for k, v in state.items():
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model


@torch.no_grad()
def benchmark_model(model, name: str, device: torch.device, warmup: int = 5, runs: int = 20):
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    res = {"name": name, "params_m": round(params_m, 2)}

    for sz in (512, 1024):
        x = torch.randn(1, 3, sz, sz, device=device, dtype=torch.float32)
        with FlopCounterMode(display=False) as fc:
            _ = model(x)
        flops = fc.get_total_flops()
        res[f"gflops_{sz}"] = round(flops / 1e9, 2)
        res[f"gmacs_{sz}"] = round(flops / 2e9, 2)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(x)
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / runs
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res[f"ms_{sz}"] = round(ms, 2)
        res[f"vram_mb_{sz}"] = round(vram_mb, 1)

    print(
        f"[BENCH] {name}: Params={res['params_m']:.2f}M | "
        f"512px={res['ms_512']:.2f}ms ({res['gflops_512']:.2f} GFLOPs) | "
        f"1024px={res['ms_1024']:.2f}ms ({res['gflops_1024']:.2f} GFLOPs, {res['gmacs_1024']:.2f} GMACs) | "
        f"PeakVRAM@1024={res['vram_mb_1024']:.1f} MB"
    )
    return res


def paired_summary(base_vals, prop_vals, higher_is_better: bool):
    b = np.asarray(base_vals, dtype=np.float64)
    p = np.asarray(prop_vals, dtype=np.float64)
    diff = p - b
    wins = int(np.sum(diff > 0) if higher_is_better else np.sum(diff < 0))
    try:
        pval = float(wilcoxon(diff).pvalue)
    except Exception:
        pval = 1.0
    return {
        "base": float(np.mean(b)),
        "prop": float(np.mean(p)),
        "delta": float(np.mean(diff)),
        "wins": f"{wins}/{len(b)}",
        "p": pval,
    }


@torch.no_grad()
def evaluate_split(split_dir: str, fsenet, a4, lpips_fn, device: torch.device, max_side: int = 1024):
    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    metrics = {k: {"psnr": [], "ssim": [], "rmse": [], "lpips": []} for k in ("input", "fsenet", "a4")}

    for batch in tqdm(loader, desc=f"Eval {split_dir}"):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)
        gt_hwc = gt_chw.permute(1, 2, 0).numpy()
        gt_lp = (gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0)

        inp_chw = x[0, :, :oh, :ow].float().clamp(0, 1).cpu()

        # FSENet/DocShadow forward (pad to multiple of 32)
        x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        out_fse = fsenet(x_fse)
        if isinstance(out_fse, (list, tuple)):
            out_fse = out_fse[0]
        fse_chw = out_fse[0, :, :oh, :ow].float().clamp(0, 1).cpu()

        # PhysStroke-DSR (A4) forward
        out_a4 = a4(x)["pred"]
        a4_chw = out_a4[0, :, :oh, :ow].float().clamp(0, 1).cpu()

        for key, pred_chw in (("input", inp_chw), ("fsenet", fse_chw), ("a4", a4_chw)):
            m = compute_pair_metrics(pred_chw.permute(1, 2, 0).numpy(), gt_hwc)
            lp = float(lpips_fn(pred_chw.unsqueeze(0).to(device) * 2.0 - 1.0, gt_lp).item())
            metrics[key]["psnr"].append(m["psnr"])
            metrics[key]["ssim"].append(m["ssim"])
            metrics[key]["rmse"].append(m["rmse"])
            metrics[key]["lpips"].append(lp)

    n = len(ds)
    print(f"\n==================== {split_dir} (N={n}) ====================")
    for key, label in (("input", "Shadowed Input"), ("fsenet", "FSENet/DocShadow"), ("a4", "PhysStroke-DSR (A4)")):
        print(
            f"  {label:20s} | PSNR={np.mean(metrics[key]['psnr']):6.2f} | "
            f"SSIM={np.mean(metrics[key]['ssim']):.4f} | "
            f"RMSE={np.mean(metrics[key]['rmse']):6.2f} | "
            f"LPIPS={np.mean(metrics[key]['lpips']):.4f}"
        )

    cmp = {
        "psnr": paired_summary(metrics["fsenet"]["psnr"], metrics["a4"]["psnr"], True),
        "ssim": paired_summary(metrics["fsenet"]["ssim"], metrics["a4"]["ssim"], True),
        "rmse": paired_summary(metrics["fsenet"]["rmse"], metrics["a4"]["rmse"], False),
        "lpips": paired_summary(metrics["fsenet"]["lpips"], metrics["a4"]["lpips"], False),
    }
    print(
        f"  A4 vs FSENet         | dPSNR={cmp['psnr']['delta']:+.2f} ({cmp['psnr']['wins']}, p={cmp['psnr']['p']:.2e}) | "
        f"dSSIM={cmp['ssim']['delta']:+.4f} ({cmp['ssim']['wins']}, p={cmp['ssim']['p']:.2e}) | "
        f"dLPIPS={cmp['lpips']['delta']:+.4f} ({cmp['lpips']['wins']}, p={cmp['lpips']['p']:.2e})"
    )
    return {
        "n": n,
        "means": {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in metrics.items()},
        "a4_vs_fsenet": cmp,
    }


@torch.no_grad()
def evaluate_ocr_split(split_dir: str, fsenet, a4, device: torch.device, min_chars: int = 80, max_side: int = 1024):
    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    cer_in, wer_in, cer_fse, wer_fse, cer_a4, wer_a4 = [], [], [], [], [], []
    for batch in tqdm(loader, desc=f"OCR {split_dir}"):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)

        gt_txt = ocr_tensor(gt_chw)
        if len(" ".join(gt_txt.split())) < min_chars:
            continue

        inp_chw = x[0, :, :oh, :ow].float().clamp(0, 1).cpu()
        x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        out_fse = fsenet(x_fse)
        if isinstance(out_fse, (list, tuple)):
            out_fse = out_fse[0]
        fse_chw = out_fse[0, :, :oh, :ow].float().clamp(0, 1).cpu()
        a4_chw = a4(x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()

        ci, wi, _ = compute_ocr_rates(ocr_tensor(inp_chw), gt_txt)
        cf, wf, _ = compute_ocr_rates(ocr_tensor(fse_chw), gt_txt)
        ca, wa, _ = compute_ocr_rates(ocr_tensor(a4_chw), gt_txt)
        cer_in.append(ci); wer_in.append(wi)
        cer_fse.append(cf); wer_fse.append(wf)
        cer_a4.append(ca); wer_a4.append(wa)

    cer_cmp = paired_summary(cer_fse, cer_a4, False)
    wer_cmp = paired_summary(wer_fse, wer_a4, False)
    print(f"\n==================== OCR {split_dir} (N={len(cer_a4)}) ====================")
    print(f"  CER (↓) | Input={np.mean(cer_in):.4f} | FSENet={cer_cmp['base']:.4f} | A4={cer_cmp['prop']:.4f} | Δ={cer_cmp['delta']:+.4f} | Wins={cer_cmp['wins']} | p={cer_cmp['p']:.2e}")
    print(f"  WER (↓) | Input={np.mean(wer_in):.4f} | FSENet={wer_cmp['base']:.4f} | A4={wer_cmp['prop']:.4f} | Δ={wer_cmp['delta']:+.4f} | Wins={wer_cmp['wins']} | p={wer_cmp['p']:.2e}")
    return {"n": len(cer_a4), "input_cer": float(np.mean(cer_in)), "input_wer": float(np.mean(wer_in)), "cer": cer_cmp, "wer": wer_cmp}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Shadowed Input & Official FSENet/DocShadow vs A4.")
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, required=True, help="Path to downloaded FSENet/DocShadow SD7K .pth weight")
    parser.add_argument("--a4-ckpt", type=str, default="checkpoints/A4_seed42/best.pt")
    parser.add_argument("--out-dir", type=str, default="results/eval_fsenet_sota")
    parser.add_argument("--skip-ocr", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fsenet = load_fsenet_model(args.fsenet_repo, args.fsenet_weight, device)
    a4 = load_a4_model(args.a4_ckpt, device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    summary = {}
    summary["bench_fsenet"] = benchmark_model(fsenet, "FSENet/DocShadow", device)
    summary["bench_a4"] = benchmark_model(a4, "PhysStroke-DSR (A4)", device)

    splits = [
        "data/sd7k_1024/test",
        "data/kligler/test",
        "data/kligler/train",
        "data/jung/test",
        "data/jung/train",
    ]
    summary["visual"] = {}
    for sp in splits:
        if Path(sp).exists():
            summary["visual"][sp] = evaluate_split(sp, fsenet, a4, lpips_fn, device)

    if not args.skip_ocr:
        summary["ocr"] = {}
        for sp in ("data/kligler/test", "data/kligler/train"):
            if Path(sp).exists():
                summary["ocr"][sp] = evaluate_ocr_split(sp, fsenet, a4, device)

    out_json = out_dir / "fsenet_vs_a4_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON summary to: {out_json}")


if __name__ == "__main__":
    main()
