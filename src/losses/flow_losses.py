from __future__ import annotations

from typing import Dict, Tuple

import torch


def epe_map(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # [B, T, 2, H, W] -> [B, T, H, W]
    return torch.sqrt(torch.sum((pred - target) ** 2, dim=2) + 1e-6)


def smoothness_loss(pred: torch.Tensor) -> torch.Tensor:
    dx = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    dy = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    return dx.abs().mean() + dy.abs().mean()


def _masked_average(value_map: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is None:
        return value_map.mean()
    if valid_mask.ndim != 2:
        raise ValueError(f"valid_mask shape must be [B,T], got {tuple(valid_mask.shape)}")

    mask = valid_mask.float().unsqueeze(-1).unsqueeze(-1)
    denom = mask.sum().clamp_min(1.0) * value_map.shape[-1] * value_map.shape[-2]
    return (value_map * mask).sum() / denom


def flow_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    cfg: Dict,
    valid_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    epe = _masked_average(epe_map(pred, target), valid_mask)
    smooth = smoothness_loss(pred)
    total = epe + cfg["loss"]["smoothness_weight"] * smooth
    stats = {"epe": float(epe.detach().cpu().item()), "smooth": float(smooth.detach().cpu().item())}
    return total, stats
