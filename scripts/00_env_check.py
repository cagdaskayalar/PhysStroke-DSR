"""Environment & Hardware Verification Script for PhysStroke-DSR."""
import platform
import shutil
import sys
import torch


def main():
    print("=" * 60)
    print("PhysStroke-DSR — Environment & Hardware Check")
    print("=" * 60)
    print(f"OS           : {platform.platform()}")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA (torch) : {torch.version.cuda}")
    print(f"CUDA avail   : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU Name     : {props.name}")
        print(f"VRAM (GB)    : {props.total_memory / (1024**3):.2f} GB")
        print(f"Compute Cap  : {props.major}.{props.minor}")
        print(f"BF16 Support : {torch.cuda.is_bf16_supported()}")
        x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        y = (x @ x).mean().item()
        print(f"BF16 Matmul  : OK ({y:.6f})")

    pkgs = ["cv2", "skimage", "scipy", "pandas", "matplotlib", "yaml", "tqdm", "einops", "lpips", "timm", "pytesseract", "jiwer"]
    print("\nPackage Checks:")
    for pkg in pkgs:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg:<12}: {ver}")
        except ImportError:
            print(f"  [MISSING] {pkg}")

    tess = shutil.which("tesseract")
    print(f"\nTesseract CLI: {tess if tess else 'NOT FOUND IN PATH (needed for Faz 4 OCR eval)'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
