import importlib.util, json
from pathlib import Path
import easyocr
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

spec = importlib.util.spec_from_file_location("ev", "scripts/07_eval_fsenet_and_input.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

def load_any_ours(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt.get("cfg", {}).get("model", {})
    m = ev.PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", False),
        use_gated_stroke=mcfg.get("use_gated_stroke", False),
    ).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m

def run_easyocr(reader, img_chw):
    arr = (img_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    lines = reader.readtext(arr, detail=0, paragraph=False)
    return " ".join(lines)

@torch.no_grad()
def eval_split(split_dir, reader, models, device, min_chars=80):
    ds = ev.PairedShadowDataset(split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=1024, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    names = ["input", "A0", "A0_ssim", "FSENet", "A4"]
    cer = {k: [] for k in names}
    wer = {k: [] for k in names}

    for batch in tqdm(loader, desc=f"EasyOCR {split_dir}"):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_txt = run_easyocr(reader, y[0].float().clamp(0, 1))
        if len(" ".join(gt_txt.split())) < min_chars:
            continue

        preds = {"input": x[0, :, :oh, :ow].float().clamp(0, 1).cpu()}
        x_fse = ev.pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        out_fse = models["FSENet"](x_fse)
        if isinstance(out_fse, (list, tuple)):
            out_fse = out_fse[0]
        preds["FSENet"] = out_fse[0, :, :oh, :ow].float().clamp(0, 1).cpu()

        for k in ("A0", "A0_ssim", "A4"):
            preds[k] = models[k](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()

        for k in names:
            c, w, _ = ev.compute_ocr_rates(run_easyocr(reader, preds[k]), gt_txt)
            cer[k].append(c)
            wer[k].append(w)

    n = len(cer["A4"])
    print(f"\n==================== EasyOCR {split_dir} (N={n}) ====================")
    for k in names:
        print(f"  {k:8s} | CER={np.mean(cer[k]):.4f} | WER={np.mean(wer[k]):.4f}")
    out = {"n": n, "means": {k: {"cer": float(np.mean(cer[k])), "wer": float(np.mean(wer[k]))} for k in names}, "a4_vs": {}}
    for k in ("A0", "A0_ssim", "FSENet"):
        cc = ev.paired_summary(cer[k], cer["A4"], False)
        wc = ev.paired_summary(wer[k], wer["A4"], False)
        out["a4_vs"][k] = {"cer": cc, "wer": wc}
        print(f"  A4 vs {k:7s} | dCER={cc['delta']:+.4f} ({cc['wins']}, p={cc['p']:.2e}) | dWER={wc['delta']:+.4f} ({wc['wins']}, p={wc['p']:.2e})")
    return out

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = easyocr.Reader(["en"], gpu=(dev.type == "cuda"))
    models = {
        "A0": load_any_ours("checkpoints/A0_seed42/best.pt", dev),
        "A0_ssim": load_any_ours("checkpoints/A0_ssim_seed42/best.pt", dev),
        "A4": load_any_ours("checkpoints/A4_seed42/best.pt", dev),
        "FSENet": ev.load_fsenet_model("external/DocShadow-SD7K", "external/DocShadow-SD7K/weights/SD7K.pth", dev),
    }
    res = {sp: eval_split(sp, reader, models, dev) for sp in ("data/kligler/test", "data/kligler/train")}
    out_path = Path("results/eval_fsenet_sota/easyocr_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    main()
