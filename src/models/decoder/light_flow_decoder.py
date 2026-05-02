from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn


class LightFlowDecoder(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels // 2, in_channels // 4, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels // 4, 2, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """
        x: [B, T, C, H, W]
        return: [B, T, 2, target_h, target_w]
        """
        b, t, c, h, w = x.shape
        flat = x.reshape(b * t, c, h, w)
        flow = self.head(flat)
        flow = F.interpolate(flow, size=target_size, mode="bilinear", align_corners=False)
        return flow.reshape(b, t, 2, target_size[0], target_size[1])

