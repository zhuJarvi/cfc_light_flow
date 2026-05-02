from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .backbone import TinyViTBackbone
from .decoder import LightFlowDecoder
from .temporal import CfCEncoder


class CFCLightFlow(nn.Module):
    def __init__(
        self,
        backbone_name: str = "tiny_vit_5m_224",
        pretrained_backbone: bool = False,
        use_timm: bool = True,
        temporal_hidden_dim: int = 128,
        feature_scale: str = "1/8",
    ) -> None:
        super().__init__()
        self.feature_scale = feature_scale
        self.backbone = TinyViTBackbone(
            model_name=backbone_name,
            pretrained=pretrained_backbone,
            use_timm=use_timm,
        )

        scale_to_idx = {"1/4": 0, "1/8": 1, "1/16": 2, "1/32": 3}
        in_channels = self.backbone.output_channels[scale_to_idx[self.feature_scale]]
        self.temporal = CfCEncoder(input_dim=in_channels, hidden_dim=temporal_hidden_dim)
        self.decoder = LightFlowDecoder(in_channels=temporal_hidden_dim)

    def forward(self, frames: torch.Tensor, delta_t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        frames: [B, T, 3, H, W]
        delta_t: [B, T]
        returns: [B, T, 2, H, W]
        """
        b, t, _, h, w = frames.shape
        if delta_t is None:
            delta_t = torch.ones(b, t, dtype=frames.dtype, device=frames.device)

        seq_features = []
        for idx in range(t):
            feats = self.backbone(frames[:, idx, :, :, :])
            seq_features.append(feats[self.feature_scale])
        feature_seq = torch.stack(seq_features, dim=1)

        hidden_seq = self.temporal(feature_seq, delta_t)
        flow = self.decoder(hidden_seq, target_size=(h, w))
        return flow

