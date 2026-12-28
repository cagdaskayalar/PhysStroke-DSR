"""Two-level hierarchical bootstrap (document clusters x seeds) for Kligler train OCR (last.pt).

Runs ONLY data/kligler/train (since Kligler test has C=3 / C=2 clusters and stays descriptive-only).
Caches raw per-page, per-seed [K, N] CER & WER matrices to results/cache_lastpt_npz/cache_ocr_kligler_train.npz
so all downstream bootstrap/Holm/cluster-mode analyses run in <1 second with --analyze-only.

Uses the exact same GT 64-bit pHash clustering (thr=8) as 17_cache_and_2level_bootstrap.py
(reusing gt_phash64 from cache_kligler_train.npz when present, or computing on the fly).

Usage (from PhysStroke-DSR repo root):
  # Step 1: Run Kligler train OCR cache + two-level bootstrap (~35 min once):
  python scripts/18_eval_ocr_2level_train.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth

  # Step 2 (optional): Instant re-analysis from cache (<1 sec):
  python scripts/18_eval_ocr_2level_train.py --analyze-only --cluster-mode phash --phash-thr 8
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

MODELS = ("A0_ssim", "A1", "A4")
SPLIT_DIR = "data/kligler/train"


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
    u8 = np.clip(img_hwc_01 * 255.0, 0, 255).round().astype(np.uint8)
    pil_g = Image.fromarray(u8).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    dct = dctn(np.asarray(pil_g, dtype=np.float64), type=2, norm="ortho")
    low = dct[:8, :8].copy()
    med = np.median(low.flatten()[1:])
    return (low > med).astype(np.uint8).flatten()


def cluster_by_phash(hashes: np.ndarray, thr: int) -> list[str]:
    n = len(hashes)
    if n == 0:
        return []
    diff = (hashes[:, None, :] != hashes[None, :, :]).sum(axis=2)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if int(diff[i, j]) <= thr:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    roots, labels = {}, []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = f"ph{len(roots):03d}"
        labels.append(roots[r])
    return labels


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


def two_level_bootstrap(diff_kn: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 2026) -> tuple[list[float], float]:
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
        w_cl = rng.multinomial(c, p_c, size=b).astype(np.float64)
        w_sd = rng.multinomial(k, p_k, size=b).astype(np.float64)
        out[start : start + b] = ((w_sd @ c_sum) * w_cl).sum(axis=1) / np.maximum(1.0, k * (w_cl @ c_cnt))

    ci95 = np.percentile(out, [2.5, 97.5]).tolist()
    p_boot = float(2.0 * min(np.mean(out <= 0.0), np.mean(out >= 0.0)))
    return ci95, p_boot


@torch.no_grad()
def build_ocr_train_cache(args, cache_path: Path):
    import easyocr
    import pytesseract
    from src.datasets.paired_dataset import PairedShadowDataset

    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
    elif shutil.which("tesseract") is None:
        for cand in (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        ):
            if cand.exists():
                pytesseract.pytesseract.tesseract_cmd = str(cand)
                print(f"[INFO] Auto-detected Tesseract at: {cand}")
                break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    easyocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device)

    ckpt_dir = Path(args.ckpt_dir)
    loaded = {m: {} for m in MODELS}
    for mname in MODELS:
        for sd in args.seeds:
            mod = load_physstroke(ckpt_dir / f"{mname}_seed{sd}" / args.ckpt_name, device)
            if mod is not None:
                loaded[mname][sd] = mod
    matched = sorted(set(loaded["A0_ssim"]) & set(loaded["A1"]) & set(loaded["A4"]))
    print(f"Loaded {len(matched)} matched seeds ({args.ckpt_name}): {matched}")

    ds = PairedShadowDataset(
        split_dir=SPLIT_DIR, is_train=False, crop_size=None, resize_long_side=1024, augment=False
    )
    fnames_ds = []
    if hasattr(ds, "pairs"):
        for item in ds.pairs:
            fnames_ds.append(Path(item[0]).name if isinstance(item, (list, tuple)) else Path(item).name)
    elif hasattr(ds, "input_paths"):
        fnames_ds = [Path(p).name for p in ds.input_paths]

    min_chars_map = {"easyocr": args.min_chars_easyocr, "tesseract": args.min_chars_tesseract}
    engines = ("easyocr", "tesseract")
    buf = {
        eng: {
            "fnames": [], "fname_clusters": [], "gt_phash64": [],
            "Input_cer": [], "Input_wer": [], "FSENet_cer": [], "FSENet_wer": [],
            **{f"{m}_cer": [[] for _ in matched] for m in MODELS},
            **{f"{m}_wer": [[] for _ in matched] for m in MODELS},
        }
        for eng in engines
    }

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    for idx, batch in enumerate(tqdm(loader, desc=f"OCR-Cache {SPLIT_DIR}")):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_hwc = y[0].float().clamp(0, 1).permute(1, 2, 0).numpy()
        gt_rgb = tensor_to_uint8_rgb(y[0].float().clamp(0, 1))
        fname = str(batch["name"][0]) if "name" in batch else (fnames_ds[idx] if idx < len(fnames_ds) else f"kligler_train_{idx}")

        gt_texts = {}
        for eng in engines:
            txt = run_ocr(gt_rgb, eng, easyocr_reader=easyocr_reader)
            if len(" ".join(txt.split())) >= min_chars_map[eng]:
                gt_texts[eng] = txt
        if not gt_texts:
            continue

        ph64 = compute_phash64(gt_hwc)
        fcl = infer_doc_cluster_id(fname)

        inp_rgb = tensor_to_uint8_rgb(x[0, :, :oh, :ow].float().clamp(0, 1).cpu())
        x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        of = fsenet(x_fse)
        if isinstance(of, (list, tuple)):
            of = of[0]
        fse_rgb = tensor_to_uint8_rgb(of[0, :, :oh, :ow].float().clamp(0, 1).cpu())

        pred_rgbs = {m: [] for m in MODELS}
        for m in MODELS:
            for sd in matched:
                pred_rgbs[m].append(
                    tensor_to_uint8_rgb(loaded[m][sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu())
                )

        for eng, gt_txt in gt_texts.items():
            b = buf[eng]
            b["fnames"].append(fname)
            b["fname_clusters"].append(fcl)
            b["gt_phash64"].append(ph64)
            ci, wi = compute_ocr_rates(run_ocr(inp_rgb, eng, easyocr_reader), gt_txt)
            b["Input_cer"].append(ci); b["Input_wer"].append(wi)
            cf, wf = compute_ocr_rates(run_ocr(fse_rgb, eng, easyocr_reader), gt_txt)
            b["FSENet_cer"].append(cf); b["FSENet_wer"].append(wf)
            for m in MODELS:
                for si in range(len(matched)):
                    cm, wm = compute_ocr_rates(run_ocr(pred_rgbs[m][si], eng, easyocr_reader), gt_txt)
                    b[f"{m}_cer"][si].append(cm)
                    b[f"{m}_wer"][si].append(wm)

    save_dict = {"seeds": np.array(matched, dtype=np.int64)}
    for eng in engines:
        b = buf[eng]
        save_dict[f"{eng}_fnames"] = np.asarray(b["fnames"], dtype=str)
        save_dict[f"{eng}_fname_clusters"] = np.asarray(b["fname_clusters"], dtype=str)
        save_dict[f"{eng}_gt_phash64"] = np.asarray(b["gt_phash64"], dtype=np.uint8)
        for mk in ("Input", "FSENet"):
            save_dict[f"{eng}_{mk}_cer"] = np.asarray(b[f"{mk}_cer"], dtype=np.float64)
            save_dict[f"{eng}_{mk}_wer"] = np.asarray(b[f"{mk}_wer"], dtype=np.float64)
        for m in MODELS:
            save_dict[f"{eng}_{m}_cer"] = np.asarray(b[f"{m}_cer"], dtype=np.float64)
            save_dict[f"{eng}_{m}_wer"] = np.asarray(b[f"{m}_wer"], dtype=np.float64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **save_dict)
    print(f"[CACHED OCR] Saved raw [K, N] Kligler train OCR cache to: {cache_path}")


def analyze_ocr_2level(cache_path: Path, cluster_mode: str, phash_thr: int, min_clusters: int, n_boot: int) -> dict:
    data = np.load(cache_path, allow_pickle=False)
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
    report = {"cluster_mode": cluster_mode, "phash_thr": phash_thr, "min_clusters": min_clusters, "engines": {}}

    for eng in ("easyocr", "tesseract"):
        fnames = data[f"{eng}_fnames"].tolist()
        fname_cl = data[f"{eng}_fname_clusters"].tolist()
        phash_cl = cluster_by_phash(data[f"{eng}_gt_phash64"], thr=phash_thr)
        clusters = phash_cl if cluster_mode == "phash" else fname_cl
        n_pages = len(fnames)
        c_used = len(set(clusters))
        c_fname = len(set(fname_cl))
        c_phash = len(set(phash_cl))
        desc_only = c_used < min_clusters

        tag = f" [DESCRIPTIVE ONLY: C={c_used}<{min_clusters}]" if desc_only else ""
        print(f"\n=== 2-LEVEL OCR ({eng.upper()}, {SPLIT_DIR}, cluster={cluster_mode}) | N={n_pages}, C_used={c_used} (C_fname={c_fname}, C_phash{phash_thr}={c_phash}){tag} ===")
        eng_out = {
            "n_pages": n_pages, "c_used": c_used, "c_fname": c_fname, "c_phash": c_phash,
            "descriptive_only": desc_only, "metrics": {},
        }
        for mt in ("cer", "wer"):
            means = {mn: float(np.mean(data[f"{eng}_{mn}_{mt}"])) for mn in ("Input", "FSENet") + MODELS}
            print(
                f"  {mt.upper()} (↓) | Input={means['Input']:.4f} | FSENet={means['FSENet']:.4f} | "
                f"A0_ssim={means['A0_ssim']:.4f} | A1={means['A1']:.4f} | A4={means['A4']:.4f}"
            )
            comps_out = {}
            for prop, base in comparisons:
                p_arr = data[f"{eng}_{prop}_{mt}"]
                b_raw = data[f"{eng}_{base}_{mt}"]
                b_arr = b_raw if b_raw.ndim == 2 else np.broadcast_to(b_raw[None, :], p_arr.shape)
                diff = p_arr - b_arr
                delta = float(diff.mean())
                if desc_only:
                    comps_out[f"{prop}_minus_{base}"] = {"delta": delta, "status": "descriptive_only"}
                    print(f"    {prop:7s}−{base:7s} | Δ={delta:+.4f} (desc)")
                else:
                    ci95, p_boot = two_level_bootstrap(diff, clusters, n_boot=n_boot)
                    comps_out[f"{prop}_minus_{base}"] = {
                        "delta": delta, "ci95_2level": ci95, "p_2level": p_boot, "status": "inferential"
                    }
                    print(f"    {prop:7s}−{base:7s} | Δ={delta:+.4f} [{ci95[0]:+.4f}, {ci95[1]:+.4f}] (p_2lvl={p_boot:.4f})")
            eng_out["metrics"][mt] = {"means": means, "comparisons": comps_out}
        report["engines"][eng] = eng_out
    return report


def main():
    parser = argparse.ArgumentParser(description="Two-level bootstrap for Kligler train OCR (last.pt).")
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--ckpt-name", type=str, default="last.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--min-chars-easyocr", type=int, default=20)
    parser.add_argument("--min-chars-tesseract", type=int, default=80)
    parser.add_argument("--tesseract-cmd", type=str, default=None)
    parser.add_argument("--cache-path", type=str, default="results/cache_lastpt_npz/cache_ocr_kligler_train.npz")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--cluster-mode", choices=["phash", "fname"], default="phash")
    parser.add_argument("--phash-thr", type=int, default=8)
    parser.add_argument("--min-clusters", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--out", type=str, default="results/eval_final_lastpt/two_level_ocr_kligler_train.json")
    args = parser.parse_args()

    cache_path = Path(args.cache_path)
    if not args.analyze_only and (args.rebuild_cache or not cache_path.exists()):
        if not args.fsenet_weight:
            raise ValueError("--fsenet-weight is required when building OCR cache.")
        build_ocr_train_cache(args, cache_path)

    rep = analyze_ocr_2level(cache_path, args.cluster_mode, args.phash_thr, args.min_clusters, args.n_boot)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved two-level OCR summary to: {out_path}")


if __name__ == "__main__":
    main()