from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import build_dataloaders
from src.models import CFCLightFlow
from src.train.engine import evaluate
from src.utils import load_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def benchmark_latency(model: torch.nn.Module, batch: dict, device: torch.device, repeats: int = 10) -> float:
    frames = batch["frames"].to(device)
    dt = batch["delta_t"].to(device)
    model.eval()
    for _ in range(3):
        _ = model(frames, dt)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        _ = model(frames, dt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()
    return (end - start) * 1000.0 / repeats


def run_hidden_dim_experiments(cfg: dict, device: torch.device) -> None:
    _, val_loader = build_dataloaders(cfg)
    first_batch = next(iter(val_loader))
    print("=== Hidden Dim Experiments ===")
    for hidden in cfg["experiment"]["hidden_dims"]:
        model_cfg = dict(cfg["model"])
        model_cfg["temporal_hidden_dim"] = hidden
        model = CFCLightFlow(**model_cfg).to(device)
        stats = evaluate(model, val_loader, cfg, device)
        latency = benchmark_latency(model, first_batch, device)
        mem = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
        print(
            f"hidden_dim={hidden} "
            f"val_epe={stats['epe']:.4f} latency_ms={latency:.2f} gpu_mem_mb={mem:.2f}"
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()


def run_dt_jitter_experiments(cfg: dict, device: torch.device) -> None:
    _, val_loader = build_dataloaders(cfg)
    model = CFCLightFlow(**cfg["model"]).to(device)
    print("=== Delta T Jitter Experiments ===")
    for dt_scale in cfg["experiment"]["dt_jitter"]:
        epe_meter = 0.0
        n = 0
        model.eval()
        for batch in val_loader:
            frames = batch["frames"].to(device)
            flow = batch["flow"].to(device)
            dt = (batch["delta_t"] * dt_scale).to(device)
            pred = model(frames, dt)
            epe = torch.sqrt(torch.sum((pred - flow) ** 2, dim=2) + 1e-6).mean()
            epe_meter += float(epe.detach().cpu().item())
            n += 1
        epe_avg = epe_meter / max(n, 1)
        print(f"delta_t_scale={dt_scale:.2f} epe={epe_avg:.4f}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = resolve_device(args.device)
    run_hidden_dim_experiments(cfg, device)
    run_dt_jitter_experiments(cfg, device)


if __name__ == "__main__":
    main()

