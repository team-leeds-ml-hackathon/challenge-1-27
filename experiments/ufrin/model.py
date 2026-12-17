"""U-FRIN model: Fourier residual inpainting with a Gaussian head.

The input observation is already normalised by its observed pixels. A cheap
low-resolution fill is used as a residual base, so the network starts from a
sensible smooth field. FFC blocks at the coarse scales give the encoder and
decoder a global Fourier path while high-resolution features stay local.

Heavy imports (torch) live here, not in the package's data utilities or the
top-level trustfill package.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from trustfill.interface import MASK_KINDS


@dataclass(frozen=True)
class UFRINConfig:
    """Architecture and output-range settings saved with every checkpoint."""

    base_channels: int = 32
    ffc_ratio: float = 0.5
    use_ffc: bool = True
    use_prefill: bool = True
    use_kind: bool = True
    kind_count: int = len(MASK_KINDS)
    logvar_min: float = -8.0
    logvar_max: float = 6.0

    def __post_init__(self) -> None:
        if self.base_channels <= 0:
            raise ValueError("base_channels must be positive")
        if not 0.0 < self.ffc_ratio < 1.0:
            raise ValueError("ffc_ratio must be in (0, 1)")
        if self.kind_count <= 0:
            raise ValueError("kind_count must be positive")
        if self.logvar_min >= self.logvar_max:
            raise ValueError("logvar_min must be below logvar_max")

    @property
    def input_channels(self) -> int:
        """Observation + mask + optional fill + optional one-hot mask kinds."""

        return 2 + int(self.use_prefill) + (self.kind_count if self.use_kind else 0)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "UFRINConfig":
        return cls(**values)


def _as_bchw(tensor: torch.Tensor, *, name: str) -> torch.Tensor:
    if tensor.ndim == 3:
        return tensor.unsqueeze(1)
    if tensor.ndim == 4 and tensor.shape[1] == 1:
        return tensor
    raise ValueError(f"{name} must have shape [B, H, W] or [B, 1, H, W], got {tuple(tensor.shape)}")


def _group_norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


def _gaussian_kernel(sigma: float, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    positions = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    profile = torch.exp(-0.5 * (positions / sigma) ** 2)
    profile = profile / profile.sum()
    return torch.outer(profile, profile)


def _gaussian_blur(tensor: torch.Tensor, *, sigma: float) -> torch.Tensor:
    channels = tensor.shape[1]
    kernel = _gaussian_kernel(sigma, device=tensor.device, dtype=tensor.dtype)
    kernel = kernel.view(1, 1, *kernel.shape).expand(channels, 1, *kernel.shape)
    padding = kernel.shape[-1] // 2
    padded = F.pad(tensor, (padding, padding, padding, padding), mode="replicate")
    return F.conv2d(padded, kernel, groups=channels)


def coarse_fill(observation: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Fill holes with a low-resolution normalised convolution.

    The observation must already be normalised; masked values may be anything
    and are ignored. The result is finite and equals the observation at every
    observed pixel.
    """

    obs = _as_bchw(observation, name="observation").float()
    missing = _as_bchw(mask, name="mask").bool()
    if obs.shape != missing.shape:
        raise ValueError(f"observation {tuple(obs.shape)} and mask {tuple(missing.shape)} differ")

    known = (~missing).to(obs.dtype)
    obs = torch.where(missing, torch.zeros_like(obs), obs)

    height, width = obs.shape[-2:]
    factor = 4 if min(height, width) >= 16 else 1
    if factor > 1:
        numerator = F.avg_pool2d(obs, kernel_size=factor, stride=factor)
        denominator = F.avg_pool2d(known, kernel_size=factor, stride=factor)
    else:
        numerator = obs
        denominator = known

    dims = (2, 3)
    total_known = known.sum(dim=dims, keepdim=True).clamp_min(1.0)
    global_mean = (obs * known).sum(dim=dims, keepdim=True) / total_known
    filled = torch.where(
        denominator > 1e-6,
        numerator / denominator.clamp_min(1e-6),
        global_mean,
    )
    filled = _gaussian_blur(filled, sigma=2.0)
    filled = F.interpolate(filled, size=(height, width), mode="bilinear", align_corners=False)
    return torch.where(missing, filled, obs)


class FFC(nn.Module):
    """Fast Fourier Convolution with a local/global channel split."""

    def __init__(self, channels: int, ratio: float = 0.5, local_kernel: int = 3) -> None:
        super().__init__()
        if channels < 2:
            raise ValueError("FFC needs at least two channels")
        if not 0.0 < ratio < 1.0:
            raise ValueError("ratio must be in (0, 1)")
        local_channels = int(channels * (1.0 - ratio))
        local_channels = max(1, min(channels - 1, local_channels))
        global_channels = channels - local_channels
        self.local_channels = local_channels
        self.global_channels = global_channels
        self.local_conv = nn.Conv2d(
            local_channels, local_channels, local_kernel, padding=local_kernel // 2
        )
        self.global_conv = nn.Conv2d(2 * global_channels, 2 * global_channels, 1)
        self.fusion = nn.Conv2d(channels, channels, 1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        local_input = tensor[:, : self.local_channels]
        global_input = tensor[:, self.local_channels :]
        local = self.local_conv(local_input)

        spectrum = torch.fft.rfft2(global_input, norm="ortho")
        spectrum = torch.cat((spectrum.real, spectrum.imag), dim=1)
        spectrum = self.global_conv(spectrum)
        real, imag = spectrum.chunk(2, dim=1)
        global_features = torch.fft.irfft2(
            torch.complex(real, imag),
            s=global_input.shape[-2:],
            norm="ortho",
        )
        return self.fusion(torch.cat((local, global_features), dim=1))


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            _group_norm(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            _group_norm(channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.activation(tensor + self.body(tensor))


class SpectralResidualBlock(nn.Module):
    """Residual block whose main path is FFC (or a local conv ablation)."""

    def __init__(self, channels: int, *, use_ffc: bool, ffc_ratio: float) -> None:
        super().__init__()
        self.mix: nn.Module = (
            FFC(channels, ratio=ffc_ratio)
            if use_ffc
            else nn.Conv2d(channels, channels, 3, padding=1)
        )
        self.norm = _group_norm(channels)
        self.activation = nn.SiLU(inplace=True)
        self.feed_forward = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            _group_norm(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor + self.activation(self.norm(self.mix(tensor)))
        return tensor + self.feed_forward(tensor)


class _Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)


class _UpsampleCat(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        tensor = F.interpolate(
            tensor, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.block(torch.cat((tensor, skip), dim=1))


class UFRIN(nn.Module):
    """Uncertainty-aware Fourier residual inpainting network."""

    def __init__(self, config: UFRINConfig = UFRINConfig()) -> None:
        super().__init__()
        self.config = config
        channels = config.base_channels

        self.stem = nn.Sequential(
            nn.Conv2d(config.input_channels, channels, 3, padding=1),
            _group_norm(channels),
            nn.SiLU(inplace=True),
        )
        self.enc1 = _ResidualBlock(channels)
        self.down1 = _Downsample(channels, 2 * channels)
        self.enc2 = nn.Sequential(
            SpectralResidualBlock(2 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio),
            SpectralResidualBlock(2 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio),
        )
        self.down2 = _Downsample(2 * channels, 3 * channels)
        self.enc3 = nn.Sequential(
            SpectralResidualBlock(3 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio),
            SpectralResidualBlock(3 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio),
        )
        self.down3 = _Downsample(3 * channels, 4 * channels)
        self.bottleneck = nn.Sequential(
            SpectralResidualBlock(4 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio),
            SpectralResidualBlock(4 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio),
        )

        self.up3 = _UpsampleCat(4 * channels + 3 * channels, 3 * channels)
        self.dec3 = SpectralResidualBlock(
            3 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio
        )
        self.up2 = _UpsampleCat(3 * channels + 2 * channels, 2 * channels)
        self.dec2 = SpectralResidualBlock(
            2 * channels, use_ffc=config.use_ffc, ffc_ratio=config.ffc_ratio
        )
        self.up1 = _UpsampleCat(2 * channels + channels, channels)
        self.dec1 = _ResidualBlock(channels)

        self.head_norm = _group_norm(channels)
        self.head_activation = nn.SiLU(inplace=True)
        self.mean_head = nn.Conv2d(channels, 1, 1)
        self.logvar_head = nn.Conv2d(channels, 1, 1)

        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)

    def forward(
        self,
        observation: torch.Tensor,
        mask: torch.Tensor,
        kind: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalised mean and log-variance, both shaped [B, H, W]."""

        obs = _as_bchw(observation, name="observation").float()
        missing = _as_bchw(mask, name="mask").bool()
        if obs.shape != missing.shape:
            raise ValueError(f"observation {tuple(obs.shape)} and mask {tuple(missing.shape)} differ")
        batch, _, height, width = obs.shape

        observed = torch.where(missing, torch.zeros_like(obs), obs)
        base = coarse_fill(observed, missing) if self.config.use_prefill else torch.zeros_like(obs)

        channels = [observed, missing.to(observed.dtype)]
        if self.config.use_prefill:
            channels.append(base)
        if self.config.use_kind:
            if kind is None:
                kinds = torch.full((batch,), -1, dtype=torch.long, device=obs.device)
            else:
                kinds = kind.to(device=obs.device, dtype=torch.long).reshape(-1)
                if kinds.numel() != batch:
                    raise ValueError(f"expected {batch} mask kinds, got {kinds.numel()}")
            valid = (kinds >= 0) & (kinds < self.config.kind_count)
            safe = kinds.clamp(0, self.config.kind_count - 1)
            one_hot = F.one_hot(safe, num_classes=self.config.kind_count).to(observed.dtype)
            one_hot = one_hot * valid.to(observed.dtype).unsqueeze(1)
            for index in range(self.config.kind_count):
                channels.append(
                    one_hot[:, index].view(batch, 1, 1, 1).expand(batch, 1, height, width)
                )

        features = self.stem(torch.cat(channels, dim=1))
        encoded1 = self.enc1(features)
        encoded2 = self.enc2(self.down1(encoded1))
        encoded3 = self.enc3(self.down2(encoded2))
        bottleneck = self.bottleneck(self.down3(encoded3))
        decoded3 = self.dec3(self.up3(bottleneck, encoded3))
        decoded2 = self.dec2(self.up2(decoded3, encoded2))
        decoded1 = self.dec1(self.up1(decoded2, encoded1))
        head = self.head_activation(self.head_norm(decoded1))

        residual = self.mean_head(head)
        mean = base + residual
        mean = torch.where(missing, mean, observed)
        logvar = self.logvar_head(head).clamp(self.config.logvar_min, self.config.logvar_max)
        return mean.squeeze(1), logvar.squeeze(1)
