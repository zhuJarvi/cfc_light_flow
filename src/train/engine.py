from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from src.losses import flow_loss


def _step(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    cfg: Dict,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
) -> Tuple[float, float]:
    frames = batch["frames"].to(device)
    gt_flow = batch["flow"].to(device)
    delta_t = batch["delta_t"].to(device)
    valid_mask = batch.get("flow_valid")
    if valid_mask is not None:
        valid_mask = valid_mask.to(device)
    use_amp = cfg["train"]["amp"] and device.type == "cuda"

    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        pred_flow = model(frames, delta_t)
        loss, stats = flow_loss(pred_flow, gt_flow, cfg, valid_mask=valid_mask)

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    return float(loss.detach().cpu().item()), stats["epe"]


def run_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    cfg: Dict,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
) -> Dict[str, float]:
    model.train()
    loss_meter = 0.0
    epe_meter = 0.0
    for batch in loader:
        loss_item, epe_item = _step(model, batch, cfg, optimizer, scaler, device)
        loss_meter += loss_item
        epe_meter += epe_item
    n = max(len(loader), 1)
    return {"loss": loss_meter / n, "epe": epe_meter / n}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    cfg: Dict,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    loss_meter = 0.0
    epe_meter = 0.0
    for batch in loader:
        loss_item, epe_item = _step(model, batch, cfg, optimizer=None, scaler=None, device=device)
        loss_meter += loss_item
        epe_meter += epe_item
    n = max(len(loader), 1)
    return {"loss": loss_meter / n, "epe": epe_meter / n}


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        },
        path,
    )


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt.get("epoch", 0))
