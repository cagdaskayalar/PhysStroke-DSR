"""Inference Latency, Peak VRAM, and Parameter Benchmark (512px & 1024px)."""
import sys, time
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.physstroke_dsr import PhysStrokeDSR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
configs = [
    ("A0 (NAF-UNet Baseline)", False, False),
    ("A1 (+ Illum Field)",     True,  False),
    ("A4 (PhysStroke-DSR)",    True,  True),
]

print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
print("=" * 84)
print(f"{'Model':<26} | {'Params(M)':>9} | {'512px (ms)':>10} | {'1024px (ms)':>11} | {'VRAM 1024 (MB)':>14}")
print("-" * 84)

for name, use_illum, use_stroke in configs:
    m = PhysStrokeDSR(base_channels=32, num_blocks=(2,2,4,2), use_illum_field=use_illum, use_gated_stroke=use_stroke).to(device).eval()
    params_m = sum(p.numel() for p in m.parameters()) / 1e6

    res = {}
    vram_1024 = 0.0
    for sz in (512, 1024):
        x = torch.rand(1, 3, sz, sz, device=device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(5):
                _ = m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_runs = 20
            for _ in range(n_runs):
                _ = m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / n_runs
            if sz == 1024 and device.type == "cuda":
                vram_1024 = torch.cuda.max_memory_allocated() / (1024 ** 2)
        res[sz] = ms

    print(f"{name:<26} | {params_m:9.2f} | {res[512]:10.2f} | {res[1024]:11.2f} | {vram_1024:14.1f}")
print("=" * 84)
