"""Standard Document Shadow Removal Visual Metrics (PSNR, SSIM, RMSE)."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_pair_metrics(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> dict:
    """
    Args:
        pred_rgb: HxWx3 float32 in [0, 1]
        gt_rgb:   HxWx3 float32 in [0, 1]
    Returns:
        dict with PSNR (dB), SSIM, and RMSE (0-255 scale, standard in SD7K papers)
    """
    pred_c = np.clip(pred_rgb, 0.0, 1.0)
    gt_c = np.clip(gt_rgb, 0.0, 1.0)
    psnr = float(peak_signal_noise_ratio(gt_c, pred_c, data_range=1.0))
    ssim = float(structural_similarity(gt_c, pred_c, channel_axis=2, data_range=1.0))
    rmse_255 = float(np.sqrt(np.mean(((pred_c - gt_c) * 255.0) ** 2)))
    return {"psnr": psnr, "ssim": ssim, "rmse": rmse_255}
