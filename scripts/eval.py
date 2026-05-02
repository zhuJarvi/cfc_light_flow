from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import build_dataloaders
from src.models import CFCLightFlow
from src.train.engine import evaluate, load_checkpoint
from src.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    _, val_loader = build_dataloaders(cfg)
    device = resolve_device(args.device)
    model = CFCLightFlow(**cfg["model"]).to(device)
    load_checkpoint(Path(args.checkpoint), model)
    stats = evaluate(model, val_loader, cfg, device)
    print(f"Eval: loss={stats['loss']:.4f} epe={stats['epe']:.4f}")


if __name__ == "__main__":
    main()

