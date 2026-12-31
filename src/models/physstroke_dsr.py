"""PhysStroke-DSR: Retinex-Inspired Illumination & Gated Residual Document Shadow Removal.

Phase 2.2 update:
  - Decouples `use_illum_prior` (input reflectance-ratio cue) from `use_mult_head`
    (multiplicative log-illumination output head) so B1 (Prior only, additive head)
    and B2/B3 (Multiplicative head only, no prior) can be isolated cleanly.
  - Both flags default to `use_illum_field` when omitted, preserving 100% backward
    compatibility with all existing v1.0.1 checkpoints (A0_ssim, A1, A4).
  - Parameterizes `MultiScaleIllumPrior(ds_stride=4, pool_kernel=5)` for kernel and
    downsample-stride sensitivity ablations (P1_prior_k9, P2_prior_ds2).
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        mean = x_f.mean(dim=1, keepdim=True)
        var = (x_f - mean).pow(2).mean(dim=1, keepdim=True)
        out = (x_f - mean) / torch.sqrt(var + self.eps)
        return (out * self.weight.float() + self.bias.float()).to(dtype=x.dtype)


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Lightweight Nonlinear Activation Free restoration block (pure PyTorch)."""

    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_ch = channels * dw_expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, 1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, 3, padding=1, groups=dw_ch)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, 1),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, 1)

        ffn_ch = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, 1)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, 1)

        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        x = x + y * self.beta

        y = self.norm2(x)
        y = self.conv4(y)
        y = self.sg(y)
        y = self.conv5(y)
        return x + y * self.gamma


class MultiScaleIllumPrior(nn.Module):
    """Crop-invariant local max-envelope illumination cue (zero global amax shift)."""

    def __init__(self, ds_stride: int = 4, pool_kernel: int = 5):
        super().__init__()
        self.ds_stride = int(ds_stride)
        self.pool_kernel = int(pool_kernel)
        self.pool_pad = self.pool_kernel // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        x_f = x.float()
        x_ds = F.max_pool2d(x_f, kernel_size=self.ds_stride, stride=self.ds_stride)
        p1 = F.max_pool2d(x_ds, kernel_size=self.pool_kernel, stride=1, padding=self.pool_pad)
        p2 = F.avg_pool2d(p1, kernel_size=self.pool_kernel, stride=1, padding=self.pool_pad)
        env = F.interpolate(p2, size=(h, w), mode="bilinear", align_corners=False)
        # Strictly local normalized reflectance cue: identical on 256x256 crops and 1024px pages
        local_ratio = (x_f / (env + 0.05)).clamp(0.0, 1.2)
        return local_ratio.to(dtype=x.dtype)


class HighFreqStrokeCue(nn.Module):
    """Fixed differentiable Sobel + Laplacian high-frequency cue extractor."""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = sobel_x.t()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        kernel = torch.stack([sobel_x, sobel_y, lap], dim=0).unsqueeze(1)  # (3, 1, 3, 3)
        self.register_buffer("kernel", kernel)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        return F.conv2d(luma, self.kernel.to(dtype=rgb.dtype), padding=1)


class GatedStrokeRefiner(nn.Module):
    """Gated high-frequency residual refinement branch."""

    def __init__(self, channels: int = 32):
        super().__init__()
        self.cue = HighFreqStrokeCue()
        self.stem = nn.Conv2d(6, channels, 3, padding=1)  # 3 RGB + 3 HF cues
        self.body = nn.Sequential(NAFBlock(channels), NAFBlock(channels))
        self.gate_head = nn.Conv2d(channels, 1, 3, padding=1)
        self.res_head = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def forward(self, y_illum: torch.Tensor):
        hf = self.cue(y_illum)
        feat = self.body(self.stem(torch.cat([y_illum, hf], dim=1)))
        gate = torch.sigmoid(self.gate_head(feat))
        delta = torch.tanh(self.res_head(feat)) * 0.25
        out = y_illum + gate * delta
        if not self.training:
            out = out.clamp(0.0, 1.0)
        return out, gate, delta


class PhysStrokeDSR(nn.Module):
    """
    PhysStroke-DSR Architecture with decoupled ablation switches:
      - A0 / A0_ssim : use_illum_prior=False, use_mult_head=False, use_gated_stroke=False
      - B1_prior_only: use_illum_prior=True,  use_mult_head=False, use_gated_stroke=False
      - B2_mult_only : use_illum_prior=False, use_mult_head=True,  use_gated_stroke=False
      - B3_mult_tv   : use_illum_prior=False, use_mult_head=True,  use_gated_stroke=False (+ TV loss)
      - A1 / A1_tv   : use_illum_prior=True,  use_mult_head=True,  use_gated_stroke=False
      - A2 / A3 / A4 : use_illum_prior=True,  use_mult_head=True,  use_gated_stroke=True
    """

    def __init__(
        self,
        base_channels: int = 32,
        num_blocks=(2, 2, 4, 2),
        use_illum_field: bool = True,
        use_gated_stroke: bool = True,
        use_illum_prior: Optional[bool] = None,
        use_mult_head: Optional[bool] = None,
        prior_ds_stride: int = 4,
        prior_pool_kernel: int = 5,
    ):
        super().__init__()
        # Backward compatibility: legacy checkpoints only set `use_illum_field`
        self.use_illum_prior = use_illum_field if use_illum_prior is None else bool(use_illum_prior)
        self.use_mult_head = use_illum_field if use_mult_head is None else bool(use_mult_head)
        self.use_illum_field = self.use_illum_prior and self.use_mult_head
        self.use_gated_stroke = bool(use_gated_stroke)
        self.prior_ds_stride = int(prior_ds_stride)
        self.prior_pool_kernel = int(prior_pool_kernel)

        self.prior = (
            MultiScaleIllumPrior(ds_stride=self.prior_ds_stride, pool_kernel=self.prior_pool_kernel)
            if self.use_illum_prior
            else None
        )
        in_ch = 6 if self.use_illum_prior else 3
        c = base_channels

        self.intro = nn.Conv2d(in_ch, c, 3, padding=1)

        # Encoder
        self.enc1 = nn.Sequential(*[NAFBlock(c) for _ in range(num_blocks[0])])
        self.down1 = nn.Conv2d(c, c * 2, 2, stride=2)
        self.enc2 = nn.Sequential(*[NAFBlock(c * 2) for _ in range(num_blocks[1])])
        self.down2 = nn.Conv2d(c * 2, c * 4, 2, stride=2)
        self.enc3 = nn.Sequential(*[NAFBlock(c * 4) for _ in range(num_blocks[2])])
        self.down3 = nn.Conv2d(c * 4, c * 8, 2, stride=2)

        # Bottleneck
        self.mid = nn.Sequential(*[NAFBlock(c * 8) for _ in range(num_blocks[3])])

        # Decoder
        self.up3 = nn.Sequential(nn.Conv2d(c * 8, c * 4 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.dec3 = nn.Sequential(*[NAFBlock(c * 4) for _ in range(num_blocks[1])])
        self.up2 = nn.Sequential(nn.Conv2d(c * 4, c * 2 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.dec2 = nn.Sequential(*[NAFBlock(c * 2) for _ in range(num_blocks[0])])
        self.up1 = nn.Sequential(nn.Conv2d(c * 2, c * 4, 1, bias=False), nn.PixelShuffle(2))
        self.dec1 = nn.Sequential(*[NAFBlock(c) for _ in range(num_blocks[0])])

        self.head = nn.Conv2d(c, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        if self.use_gated_stroke:
            self.stroke_refiner = GatedStrokeRefiner(channels=c)
        else:
            self.stroke_refiner = None

    def forward(self, x: torch.Tensor):
        if self.use_illum_prior and self.prior is not None:
            prior = self.prior(x)
            feat_in = torch.cat([x, prior], dim=1)
        else:
            feat_in = x

        e1 = self.enc1(self.intro(feat_in))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        m = self.mid(self.down3(e3))

        d3 = self.dec3(self.up3(m) + e3)
        d2 = self.dec2(self.up2(d3) + e2)
        d1 = self.dec1(self.up1(d2) + e1)
        raw_out = self.head(d1)

        log_gain = None
        gate = None

        if self.use_mult_head:
            # Black-safe multiplicative log-illumination field: Y_illum = X * exp(g)
            log_gain = torch.tanh(raw_out.float()) * 1.5
            gain = torch.exp(log_gain)
            y_illum = (x.float() * gain).to(dtype=x.dtype)
        else:
            y_illum = x + raw_out
        if not self.training:
            y_illum = y_illum.clamp(0.0, 1.0)

        if self.use_gated_stroke and self.stroke_refiner is not None:
            pred, gate, _ = self.stroke_refiner(y_illum)
        else:
            pred = y_illum

        return {
            "pred": pred,
            "illum_pred": y_illum,
            "log_gain": log_gain,
            "gate": gate,
        }
