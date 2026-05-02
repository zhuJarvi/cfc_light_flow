from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from PIL import Image

from .visualize import flow_to_rgb


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    output_dir: Path,
    max_batches: int = 1,
) -> Dict[str, int]:
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        frames = batch["frames"].to(device)
        delta_t = batch["delta_t"].to(device)
        pred = model(frames, delta_t).cpu().numpy()
        b, t = pred.shape[:2]
        for i in range(b):
            for k in range(t):
                rgb = flow_to_rgb(pred[i, k], max_magnitude=10.0)
                out = output_dir / f"batch{batch_idx:03d}_item{i:02d}_t{k:02d}.png"
                Image.fromarray(rgb).save(out)
                saved += 1
    return {"saved_images": saved}

