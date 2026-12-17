"""
unet_model.py: the UNet that fills in missing pixels and gives a std for each.

    from unet_model import UNet, pick_device, samples_to_batch, crps_loss
    device = pick_device()                              # Apple GPU (mps), else CUDA, else CPU
    model = UNet(base_channels=32, residual=True).to(device)
    x, target, loss_mask, data_range = samples_to_batch(samples, device)   # from training_samples.py
    mean, std = model(x)
    loss = crps_loss(mean, std, target, loss_mask, data_range)
    model, epoch = load_unet("results/unet_main/best_model.pt", device)   # a saved model

From Luke Thomas, https://github.com/Luke-R-Thomas/SimAFM-Unet
(unet/unet_model.py), itself based on uygarkurt/UNet-PyTorch.

Changes:
1. Two input channels: pre-filled image and mask.
2. Two output channels: mean and std = softplus(s) + floor (known pixels kept).
   residual=True: mean = prefill + delta (the UNet learns a correction);
   residual=False: mean = the UNet's output directly (same input, no shortcut).
3. GroupNorm after every convolution.
4. Loss: Gaussian CRPS / data range.
5. base_channels 32 by default.
6. pick_device, samples_to_batch and load_unet added.

Input size: the image is halved 4 times, so H and W must be divisible by
2**4 = 16. The 256 x 256 crops go 256 -> 128 -> 64 -> 32 -> 16.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CONFIG = {
    "base_channels": 32,     # channels at the top level; doubled at each step down
    "norm_groups": 8,        # GroupNorm: channels per level are split into this many groups
    "std_floor": 1e-4,       # smallest std allowed (in 0-1 units), so CRPS never divides by 0
}


# =============================================================================
# Device: Apple GPU if there is one, else an NVIDIA GPU, else the CPU
# =============================================================================
def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# =============================================================================
# Building blocks
# =============================================================================
class DoubleConv(nn.Module):
    """
    Two 3x3 convolutions, each followed by GroupNorm and a ReLU.

    - kernel_size=3: each output pixel looks at a 3x3 patch of the input.
    - padding=1 keeps the image size unchanged (256x256 in, 256x256 out),
      which we need since the output is a pixel-for-pixel image.
    - GroupNorm steadies training (see point 3 at the top).
    - ReLU (max(0, x)) is the non-linearity; without it stacked convolutions
      would collapse into one linear filter.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        groups = CONFIG["norm_groups"]
        self.conv_op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # (B, in_channels, H, W) -> (B, out_channels, H, W)
        return self.conv_op(x)


class DownSample(nn.Module):
    """
    One step down the encoder: DoubleConv, then MaxPool2d(2) halves H and W.
    Returns both the full-size features (kept for the skip connection, which
    carries fine detail across to the decoder) and the pooled half-size ones.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)   # (B, out, H, W)
        p = self.pool(down)   # (B, out, H/2, W/2)
        return down, p


class UpSample(nn.Module):
    """
    One step up the decoder:
    1. ConvTranspose2d doubles H and W and halves the channels (learned upsampling).
    2. torch.cat joins it with the skip connection from the matching encoder level.
    3. DoubleConv mixes the coarse 'what is here' with the fine 'exactly where'.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        # x1: features coming up from the level below (coarse)
        # x2: skip connection from the encoder at this level (fine)
        x1 = self.up(x1)                 # (B, in/2, 2H, 2W)
        x = torch.cat([x1, x2], dim=1)   # (B, in, 2H, 2W)
        return self.conv(x)              # (B, out, 2H, 2W)


# =============================================================================
# The U-Net
# =============================================================================
class UNet(nn.Module):
    def __init__(self, base_channels=CONFIG["base_channels"], residual=True):
        super().__init__()
        c = base_channels
        self.residual = residual        # True: mean = prefill + delta; False: mean = output

        # ---- Encoder: double the channels, halve the image size ----
        self.down_convolution_1 = DownSample(2, c)               # 256 -> 128 (2 inputs: prefill, mask)
        self.down_convolution_2 = DownSample(c, c * 2)           # 128 -> 64
        self.down_convolution_3 = DownSample(c * 2, c * 4)       # 64  -> 32
        self.down_convolution_4 = DownSample(c * 4, c * 8)       # 32  -> 16

        # ---- Bottleneck: lowest resolution, most channels, widest view ----
        self.bottle_neck = DoubleConv(c * 8, c * 16)              # 16 x 16

        # ---- Decoder: upsample x2, join with the matching skip ----
        self.up_convolution_1 = UpSample(c * 16, c * 8)           # 16  -> 32
        self.up_convolution_2 = UpSample(c * 8, c * 4)            # 32  -> 64
        self.up_convolution_3 = UpSample(c * 4, c * 2)            # 64  -> 128
        self.up_convolution_4 = UpSample(c * 2, c)                # 128 -> 256

        # ---- Output: 1x1 convolution to 2 maps per pixel (delta or mean, s) ----
        self.out = nn.Conv2d(c, 2, kernel_size=1)

    def forward(self, x):
        """
        x: (B, 2, H, W); channel 0 = pre-filled image, channel 1 = mask (1 = missing).
        Returns (mean, std), each (B, 1, H, W).
        """
        prefill = x[:, 0:1]
        missing = x[:, 1:2] > 0.5

        # Encoder: keep down_i for the skips, pass p_i further down
        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        # Decoder: each step is fed the matching encoder output
        up_1 = self.up_convolution_1(b, down_4)
        up_2 = self.up_convolution_2(up_1, down_3)
        up_3 = self.up_convolution_3(up_2, down_2)
        up_4 = self.up_convolution_4(up_3, down_1)

        out = self.out(up_4)                       # (B, 2, H, W)
        first, s = out[:, 0:1], out[:, 1:2]

        # residual: mean = prefill + delta; direct: mean = the output itself.
        # Either way, measured pixels stay exactly as given.
        filled = prefill + first if self.residual else first
        mean = torch.where(missing, filled, prefill)
        # std = softplus(s) + floor, always positive (the uncertainty array)
        std = F.softplus(s) + CONFIG["std_floor"]
        return mean, std


def load_unet(path, device):
    """
    A saved UNet (best_model.pt, a checkpoint or model.pt), rebuilt from the
    CONFIG saved with it, and the epoch it was saved at. Models saved before
    the residual option existed are residual.
    """
    # weights_only=False: the file also holds the CONFIG dict; it is our own file
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = checkpoint["config"]
    model = UNet(base_channels=cfg["base_channels"], residual=cfg.get("residual", True))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["epoch"]


# =============================================================================
# From training samples to tensors
# =============================================================================
def samples_to_batch(samples, device):
    """
    Stack sample dicts (training_samples.make_sample) into tensors on the device:
        x          (B, 2, H, W)  pre-filled image and mask
        target     (B, 1, H, W)  true image, 0 where unknown (only used under loss_mask)
        loss_mask  (B, 1, H, W)  True = pixel to train on
        data_range (B,)          max - min of each image's known true pixels, as the
                                 server uses (1 for our 0-1 normalised crops)
    """
    prefill = torch.tensor(np.stack([s["input"] for s in samples]))
    mask = torch.tensor(np.stack([s["mask"] for s in samples])).float()
    target = torch.tensor(np.stack([s["target"] for s in samples]))
    loss_mask = torch.tensor(np.stack([s["loss_mask"] for s in samples]))
    data_range = torch.tensor([np.nanmax(s["target"]) - np.nanmin(s["target"]) for s in samples])

    x = torch.stack([prefill, mask], dim=1)
    target = target.nan_to_num(0.0)[:, None]
    return x.to(device), target.to(device), loss_mask[:, None].to(device), data_range.to(device)


# =============================================================================
# Loss: Gaussian CRPS / data range, as the scoring server reports it
# =============================================================================
def gaussian_crps(error, std):
    """
    CRPS of a Gaussian forecast N(mean, std^2) for each pixel (closed form):
        z    = (truth - mean) / std = error / std
        CRPS = std * [ z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi) ]
    with phi the standard normal density and Phi its cumulative distribution,
    Phi(z) = (1 + erf(z / sqrt 2)) / 2. Same formula as local_scoring.py.
    CRPS is small when the mean is close AND the std is right: too wide is
    punished, and so is too narrow.
    """
    z = error / std
    density = torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    cumulative = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return std * (z * (2 * cumulative - 1) + 2 * density - 1 / math.sqrt(math.pi))


def crps_loss(mean, std, target, loss_mask, data_range):
    """
    Mean CRPS over each image's loss pixels, divided by that image's data range
    (max - min of its known true pixels, from samples_to_batch), then averaged
    over the batch:
        loss = average over images of [ mean CRPS on loss pixels / data range ]
    The targets are normalised to 0-1, so the data range is 1 for almost every
    crop; it is still divided out to match the server exactly.
    """
    crps = gaussian_crps(target - mean, std)

    # Per image: mean CRPS over its loss pixels (images with none are skipped)
    n_pixels = loss_mask.sum(dim=(1, 2, 3))
    crps_per_image = (crps * loss_mask).sum(dim=(1, 2, 3)) / n_pixels.clamp(min=1)

    used = n_pixels > 0
    return (crps_per_image[used] / data_range[used].clamp(min=1e-6)).mean()


if __name__ == "__main__":
    # Quick check: a fake batch of 2 images goes in, mean and std of the same size come out
    x = torch.rand(2, 2, 256, 256)
    x[:, 1] = (x[:, 1] > 0.7).float()
    for residual in [True, False]:
        model = UNet(residual=residual)
        mean, std = model(x)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"residual={residual}: in {tuple(x.shape)} -> mean {tuple(mean.shape)}, "
              f"std {tuple(std.shape)}, {n_params / 1e6:.1f} M parameters")
