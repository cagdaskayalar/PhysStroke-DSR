"""One-time multi-core pre-resizer for SD7K (2K -> max_side 1024) for 20x faster training I/O."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
INPUT_CANDIDATES = ["input", "shadow", "shadowed", "images", "src", "a"]
TARGET_CANDIDATES = ["target", "gt", "shadow_free", "clean", "free", "b"]


def find_pair_dirs(base_dir: Path):
    subdirs = {d.name.lower(): d for d in base_dir.iterdir() if d.is_dir()}
    in_dir = next((subdirs[k] for k in INPUT_CANDIDATES if k in subdirs), None)
    gt_dir = next((subdirs[k] for k in TARGET_CANDIDATES if k in subdirs), None)
    return in_dir, gt_dir


def _resize_save(task):
    in_path, gt_path, out_in, out_gt, max_side, quality = task
    if out_in.exists() and out_gt.exists():
        return 0
    with Image.open(in_path) as im_in, Image.open(gt_path) as im_gt:
        im_in = im_in.convert("RGB")
        im_gt = im_gt.convert("RGB")
        w, h = im_in.size
        long_side = max(w, h)
        if long_side > max_side:
            scale = max_side / float(long_side)
            new_w = max(16, int(round(w * scale / 16.0)) * 16)
            new_h = max(16, int(round(h * scale / 16.0)) * 16)
            im_in = im_in.resize((new_w, new_h), Image.BICUBIC)
            im_gt = im_gt.resize((new_w, new_h), Image.BICUBIC)
        im_in.save(out_in, quality=quality)
        im_gt.save(out_gt, quality=quality)
    return 1


def process_split(src_split: Path, dst_split: Path, max_side: int, workers: int, ext: str, quality: int):
    in_dir, gt_dir = find_pair_dirs(src_split)
    if in_dir is None or gt_dir is None:
        print(f"[SKIP] Could not find input/target in {src_split}")
        return
    out_in_dir = dst_split / "input"
    out_gt_dir = dst_split / "target"
    out_in_dir.mkdir(parents=True, exist_ok=True)
    out_gt_dir.mkdir(parents=True, exist_ok=True)

    in_map = {p.stem: p for p in sorted(in_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    gt_map = {p.stem: p for p in sorted(gt_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    common = sorted(set(in_map.keys()) & set(gt_map.keys()))

    tasks = [
        (in_map[s], gt_map[s], out_in_dir / f"{s}{ext}", out_gt_dir / f"{s}{ext}", max_side, quality)
        for s in common
    ]
    print(f"Caching {len(tasks)} pairs: {src_split} -> {dst_split} (max_side={max_side}, workers={workers})")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(tqdm(ex.map(_resize_save, tasks, chunksize=8), total=len(tasks)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default="data/sd7k")
    parser.add_argument("--dst", type=str, default="data/sd7k_1024")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ext", type=str, default=".jpg", choices=[".jpg", ".png"])
    parser.add_argument("--quality", type=int, default=96)
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    for split in ["train", "test"]:
        process_split(src / split, dst / split, args.max_side, args.workers, args.ext, args.quality)
    print("Cache preparation complete!")


if __name__ == "__main__":
    main()
