"""PhysStroke-DSR: Physics-Guided Illumination & Gated Stroke-Preserving Network."""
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
    """Fast zero-parameter physical illumination ratio prior via 4x downsampled pooling."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        x_ds = F.avg_pool2d(x, kernel_size=4, stride=4)
        p1 = F.avg_pool2d(x_ds, kernel_size=5, stride=1, padding=2)
        p2 = F.avg_pool2d(x_ds, kernel_size=9, stride=1, padding=4)
        bg_ds = 0.5 * (p1 + p2)
        bg = F.interpolate(bg_ds, size=(h, w), mode="bilinear", align_corners=False)
        global_ref = bg.amax(dim=(2, 3), keepdim=True).clamp(min=1e-3)
        ratio = (bg / global_ref).clamp(0.05, 1.0)
        return ratio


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
        # Luminance
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        return F.conv2d(luma, self.kernel.to(dtype=rgb.dtype), padding=1)


class GatedStrokeRefiner(nn.Module):
    """Gated high-frequency stroke-residual branch restricted to ink boundaries."""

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
    PhysStroke-DSR Architecture with explicit ablation switches:
      - A0: use_illum_field=False, use_gated_stroke=False (Standard NAF-UNet RGB residual)
      - A1: use_illum_field=True,  use_gated_stroke=False (+ Multiplicative log-illumination field)
      - A2/A3/A4: use_illum_field=True, use_gated_stroke=True (+ Gated stroke-residual branch)
    """

    def __init__(
        self,
        base_channels: int = 32,
        num_blocks=(2, 2, 4, 2),
        use_illum_field: bool = True,
        use_gated_stroke: bool = True,
    ):
        super().__init__()
        self.use_illum_field = use_illum_field
        self.use_gated_stroke = use_gated_stroke

        self.prior = MultiScaleIllumPrior() if use_illum_field else None
        in_ch = 6 if use_illum_field else 3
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
        if self.use_illum_field:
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

        if self.use_illum_field:
            # Smooth multiplicative illumination field in float32 for numerical stability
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
