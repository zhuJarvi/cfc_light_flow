from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import build_dataloaders
from src.models import CFCLightFlow
from src.train.engine import evaluate, load_checkpoint, run_epoch, save_checkpoint
from src.utils import load_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default="")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    device = resolve_device(cfg["train"]["device"])
    train_loader, val_loader = build_dataloaders(cfg)

    model = CFCLightFlow(**cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    scaler = GradScaler(enabled=cfg["train"]["amp"] and device.type == "cuda")

    start_epoch = 1
    if args.resume:
        start_epoch = load_checkpoint(Path(args.resume), model, optimizer) + 1

    ckpt_dir = Path(cfg["train"]["checkpoint_dir"])
    for epoch in range(start_epoch, cfg["train"]["epochs"] + 1):
        train_stats = run_epoch(model, train_loader, cfg, device, optimizer, scaler)
        val_stats = evaluate(model, val_loader, cfg, device)
        print(
            f"[Epoch {epoch}] "
            f"train_loss={train_stats['loss']:.4f} train_epe={train_stats['epe']:.4f} "
            f"val_loss={val_stats['loss']:.4f} val_epe={val_stats['epe']:.4f}"
        )
        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch)


if __name__ == "__main__":
    main()

