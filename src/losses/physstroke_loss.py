"""Composite Mask-Free Loss Suite for PhysStroke-DSR."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target).pow(2) + self.eps2))


class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords.pow(2)) / (2 * sigma * sigma))
        g = g / g.sum()
        w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer("window", w2d.repeat(3, 1, 1, 1))
        self.pad = window_size // 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        w = self.window.to(device=pred.device, dtype=torch.float32)
        mu1 = F.conv2d(pred, w, padding=self.pad, groups=3)
        mu2 = F.conv2d(target, w, padding=self.pad, groups=3)
        mu1_sq, mu2_sq, mu12 = mu1.pow(2), mu2.pow(2), mu1 * mu2
        s1 = F.conv2d(pred * pred, w, padding=self.pad, groups=3) - mu1_sq
        s2 = F.conv2d(target * target, w, padding=self.pad, groups=3) - mu2_sq
        s12 = F.conv2d(pred * target, w, padding=self.pad, groups=3) - mu12
        c1, c2 = 0.01**2, 0.03**2
        ssim = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2) + 1e-8)
        return 1.0 - ssim.mean()


class FFTFrequencyLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p_fft = torch.fft.rfft2(pred.float(), norm="ortho")
        t_fft = torch.fft.rfft2(target.float(), norm="ortho")
        return F.l1_loss(torch.abs(p_fft), torch.abs(t_fft)) + 0.5 * F.l1_loss(
            torch.view_as_real(p_fft), torch.view_as_real(t_fft)
        )


class StrokePolarityLoss(nn.Module):
    """
    Mask-Free Signed Stroke-Polarity Loss:
    Preserves ink-vs-paper gradient polarity (dark strokes on bright paper)
    and penalizes stroke erosion or shadow-edge halos without external masks.
    """

    def __init__(self, edge_boost: float = 2.0):
        super().__init__()
        self.edge_boost = edge_boost
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
        sobel_y = sobel_x.t()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
        self.register_buffer("kx", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("ky", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("kl", lap.view(1, 1, 3, 3))

    def _luma(self, rgb: torch.Tensor) -> torch.Tensor:
        return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = self._luma(pred.float())
        t = self._luma(target.float())
        kx, ky, kl = self.kx.to(p.device), self.ky.to(p.device), self.kl.to(p.device)

        pgx, pgy, plap = F.conv2d(p, kx, padding=1), F.conv2d(p, ky, padding=1), F.conv2d(p, kl, padding=1)
        tgx, tgy, tlap = F.conv2d(t, kx, padding=1), F.conv2d(t, ky, padding=1), F.conv2d(t, kl, padding=1)

        # Automatic mask-free ink-boundary weighting from target gradients
        t_mag = torch.sqrt(tgx.pow(2) + tgy.pow(2) + 1e-6)
        w = 1.0 + self.edge_boost * (t_mag / (t_mag.mean(dim=(2, 3), keepdim=True) + 1e-4)).clamp(0.0, 3.0)

        # Signed gradient + Laplacian matching
        signed_err = (w * (torch.abs(pgx - tgx) + torch.abs(pgy - tgy) + 0.5 * torch.abs(plap - tlap))).mean()

        # Explicit polarity-flip penalty when predicted gradient opposes target ink polarity
        flip_x = F.relu(-(pgx * tgx))
        flip_y = F.relu(-(pgy * tgy))
        polarity_penalty = (w * (flip_x + flip_y)).mean()

        return signed_err + 0.5 * polarity_penalty


class PhysStrokeLoss(nn.Module):
    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ssim_weight: float = 0.2,
        fft_weight: float = 0.05,
        stroke_pol_weight: float = 0.10,
        illum_tv_weight: float = 0.01,
    ):
        super().__init__()
        self.w_charb = charbonnier_weight
        self.w_ssim = ssim_weight
        self.w_fft = fft_weight
        self.w_stroke = stroke_pol_weight
        self.w_tv = illum_tv_weight

        self.charb = CharbonnierLoss()
        self.ssim = SSIMLoss()
        self.fft = FFTFrequencyLoss()
        self.stroke = StrokePolarityLoss()

    def forward(self, outputs: dict, target: torch.Tensor):
        pred = outputs["pred"]
        total = self.w_charb * self.charb(pred.float(), target.float())
        parts = {"charb": total.item()}

        if self.w_ssim > 0:
            l_ssim = self.ssim(pred, target)
            total = total + self.w_ssim * l_ssim
            parts["ssim"] = l_ssim.item()

        if self.w_fft > 0:
            l_fft = self.fft(pred, target)
            total = total + self.w_fft * l_fft
            parts["fft"] = l_fft.item()

        if self.w_stroke > 0:
            l_stroke = self.stroke(pred, target)
            total = total + self.w_stroke * l_stroke
            parts["stroke_pol"] = l_stroke.item()

        log_gain = outputs.get("log_gain", None)
        if log_gain is not None and self.w_tv > 0:
            tv_h = torch.abs(log_gain[:, :, 1:, :] - log_gain[:, :, :-1, :]).mean()
            tv_w = torch.abs(log_gain[:, :, :, 1:] - log_gain[:, :, :, :-1]).mean()
            l_tv = tv_h + tv_w
            total = total + self.w_tv * l_tv
            parts["illum_tv"] = l_tv.item()

        parts["total"] = total.item()
        return total, parts
