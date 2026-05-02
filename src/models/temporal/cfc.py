from __future__ import annotations

import torch
from torch import nn


class CfCCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.mix_proj = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.tau = nn.Parameter(torch.ones(hidden_dim))
        self.softplus = nn.Softplus()
        self.act = nn.SiLU()

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor, dt_t: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(-self.softplus(self.tau) * dt_t.unsqueeze(-1))
        candidate = self.act(self.in_proj(x_t) + self.h_proj(h_prev))
        skip = torch.tanh(self.mix_proj(torch.cat([x_t, h_prev], dim=-1)))
        return gate * candidate + (1.0 - gate) * skip


class CfCEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = CfCCell(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, C, H, W]
        delta_t: [B, T]
        return: [B, T, hidden_dim, H, W]
        """
        b, t, c, h, w = x.shape
        x_seq = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c)
        dt_seq = delta_t.unsqueeze(1).repeat(1, h * w, 1).reshape(b * h * w, t)

        state = torch.zeros(
            b * h * w,
            self.hidden_dim,
            dtype=x.dtype,
            device=x.device,
        )
        outputs = []
        for idx in range(t):
            state = self.cell(x_seq[:, idx, :], state, dt_seq[:, idx])
            outputs.append(state)

        out = torch.stack(outputs, dim=1)
        out = out.reshape(b, h, w, t, self.hidden_dim).permute(0, 3, 4, 1, 2).contiguous()
        return out

