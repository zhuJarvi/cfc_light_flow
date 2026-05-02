from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn


class _ConvTinyBackbone(nn.Module):
    """timm 不可用时的轻量替代编码器，输出四个尺度特征。"""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )  # 1/4
        self.stage2 = self._stage(64, 96, stride=2)  # 1/8
        self.stage3 = self._stage(96, 128, stride=2)  # 1/16
        self.stage4 = self._stage(128, 160, stride=2)  # 1/32
        self.output_channels = [64, 96, 128, 160]

    @staticmethod
    def _stage(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f4 = self.stem(x)
        f8 = self.stage2(f4)
        f16 = self.stage3(f8)
        f32 = self.stage4(f16)
        return [f4, f8, f16, f32]


class TinyViTBackbone(nn.Module):
    def __init__(
        self,
        model_name: str = "tiny_vit_5m_224",
        pretrained: bool = False,
        use_timm: bool = True,
    ) -> None:
        super().__init__()
        self.use_timm = False
        self.output_channels = [64, 96, 128, 160]

        if use_timm:
            try:
                import timm

                self.encoder = timm.create_model(
                    model_name,
                    pretrained=pretrained,
                    features_only=True,
                    out_indices=(0, 1, 2, 3),
                )
                feature_info = self.encoder.feature_info.channels()
                if len(feature_info) >= 4:
                    self.output_channels = list(feature_info[:4])
                self.use_timm = True
            except ImportError:
                self.encoder = _ConvTinyBackbone()
        else:
            self.encoder = _ConvTinyBackbone()

        if not self.use_timm:
            self.encoder = _ConvTinyBackbone()
            self.output_channels = self.encoder.output_channels

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder(x)
        return {
            "1/4": feats[0],
            "1/8": feats[1],
            "1/16": feats[2],
            "1/32": feats[3],
        }

