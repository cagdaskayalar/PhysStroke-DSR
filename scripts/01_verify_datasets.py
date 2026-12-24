"""Verify SD7K, Kligler, and Jung paired document shadow removal datasets."""
import argparse
import json
from pathlib import Path
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Common paired subfolder naming conventions across SD7K / Kligler / Jung releases
INPUT_CANDIDATES = ["input", "shadow", "shadowed", "images", "src", "A"]
TARGET_CANDIDATES = ["target", "gt", "shadow_free", "clean", "free", "B"]


def find_pair_dirs(base_dir: Path):
    if not base_dir.exists():
        return None, None
    subdirs = {d.name.lower(): d for d in base_dir.iterdir() if d.is_dir()}
    in_dir = next((subdirs[k] for k in INPUT_CANDIDATES if k in subdirs), None)
    gt_dir = next((subdirs[k] for k in TARGET_CANDIDATES if k in subdirs), None)
    return in_dir, gt_dir


def list_images(folder: Path):
    return {
        p.stem: p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


def verify_split(name: str, split_dir: Path, check_decode: bool = True):
    in_dir, gt_dir = find_pair_dirs(split_dir)
    if in_dir is None or gt_dir is None:
        return {"split": name, "status": "NOT_FOUND_OR_UNKNOWN_LAYOUT", "path": str(split_dir)}

    in_imgs = list_images(in_dir)
    gt_imgs = list_images(gt_dir)

    common = sorted(set(in_imgs.keys()) & set(gt_imgs.keys()))
    only_in = sorted(set(in_imgs.keys()) - set(gt_imgs.keys()))
    only_gt = sorted(set(gt_imgs.keys()) - set(in_imgs.keys()))

    corrupt = []
    size_mismatch = []
    widths, heights = [], []

    if check_decode:
        for stem in common:
            try:
                with Image.open(in_imgs[stem]) as im_in, Image.open(gt_imgs[stem]) as im_gt:
                    w1, h1 = im_in.size
                    w2, h2 = im_gt.size
                    widths.append(w1)
                    heights.append(h1)
                    if (w1, h1) != (w2, h2):
                        size_mismatch.append((stem, (w1, h1), (w2, h2)))
            except Exception as e:
                corrupt.append((stem, str(e)))

    return {
        "split": name,
        "status": "OK" if (len(common) > 0 and not corrupt and not size_mismatch) else "WARNING",
        "input_dir": str(in_dir),
        "target_dir": str(gt_dir),
        "paired_count": len(common),
        "unmatched_input": len(only_in),
        "unmatched_target": len(only_gt),
        "corrupt_count": len(corrupt),
        "size_mismatch_count": len(size_mismatch),
        "resolution_range": (
            f"{min(widths)}x{min(heights)} .. {max(widths)}x{max(heights)}"
            if widths else "N/A"
        ),
        "stems": common,
    }


def main():
    parser = argparse.ArgumentParser(description="Verify paired document shadow datasets.")
    parser.add_argument("--data-root", type=str, default="data", help="Root data directory")
    parser.add_argument("--no-decode", action="store_true", help="Skip image header/size checks")
    parser.add_argument("--out-json", type=str, default="results/dataset_verification.json")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    checks = [
        ("sd7k_train", data_root / "sd7k" / "train"),
        ("sd7k_test", data_root / "sd7k" / "test"),
        ("kligler", data_root / "kligler"),
        ("jung", data_root / "jung"),
    ]

    report = []
    sd7k_train_stems, sd7k_test_stems = set(), set()

    print("=" * 72)
    print("PhysStroke-DSR — Dataset Verification Report")
    print("=" * 72)

    for name, path in checks:
        res = verify_split(name, path, check_decode=not args.no_decode)
        if name == "sd7k_train":
            sd7k_train_stems = set(res.pop("stems", []))
        elif name == "sd7k_test":
            sd7k_test_stems = set(res.pop("stems", []))
        else:
            res.pop("stems", None)
        report.append(res)
        print(
            f"[{res['status']:^27}] {name:<12} | pairs={res.get('paired_count', 0):<5} "
            f"| corrupt={res.get('corrupt_count', 0)} | mismatch={res.get('size_mismatch_count', 0)} "
            f"| res={res.get('resolution_range', 'N/A')}"
        )

    overlap = sd7k_train_stems & sd7k_test_stems
    print("-" * 72)
    print(f"SD7K train/test filename overlap (leakage check): {len(overlap)}")
    print("=" * 72)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"splits": report, "sd7k_train_test_overlap": len(overlap)}, f, indent=2)
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
