"""Masked Gaussian likelihood and Charbonnier loss for U-FRIN."""

from __future__ import annotations

import torch


def masked_beta_nll(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    beta: float = 0.5,
    l1_weight: float = 0.1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Gaussian beta-NLL over missing pixels, averaged per image and batch.

    All tensors have shape [B, H, W] or [B, 1, H, W]. Beta weights the
    likelihood by a detached power of the predicted variance (Seitzer et al.,
    2022), which discourages the variance head from collapsing on easy pixels.
    The optional Charbonnier term keeps the mean stable while the likelihood
    is learning the variance.
    """

    if mean.shape != logvar.shape or mean.shape != target.shape or mean.shape != mask.shape:
        raise ValueError(
            "mean, logvar, target and mask must have the same shape, got "
            f"{tuple(mean.shape)}, {tuple(logvar.shape)}, {tuple(target.shape)}, {tuple(mask.shape)}"
        )
    if mean.ndim not in (2, 3, 4):
        raise ValueError(f"expected 2-D, 3-D or 4-D tensors, got {mean.ndim}-D")

    missing = mask.to(dtype=mean.dtype, device=mean.device)
    safe_logvar = logvar.clamp(-20.0, 20.0)
    error = target - mean
    nll = 0.5 * torch.exp(-safe_logvar) * error.square() + 0.5 * safe_logvar
    weight = torch.exp(beta * safe_logvar).detach() if beta else torch.ones_like(safe_logvar)
    charbonnier = torch.sqrt(error.square() + eps * eps)
    per_pixel = weight * nll + l1_weight * charbonnier

    dims = tuple(range(1, mean.ndim))
    count = missing.sum(dim=dims)
    if dims:
        per_image = (per_pixel * missing).sum(dim=dims) / count.clamp_min(1.0)
    else:
        per_image = (per_pixel * missing) / count.clamp_min(1.0)
    valid = count > 0
    if not bool(valid.any()):
        return per_image.sum() * 0.0
    return per_image[valid].mean()
