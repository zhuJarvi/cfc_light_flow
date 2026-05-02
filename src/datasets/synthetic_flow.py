from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


@dataclass
class SyntheticConfig:
    length_train: int
    length_val: int
    frames: int
    image_size: Tuple[int, int]
    batch_size: int
    num_workers: int


class SyntheticFlowSequenceDataset(Dataset):
    def __init__(self, length: int, frames: int, image_size: Tuple[int, int]) -> None:
        self.length = length
        self.frames = frames
        self.height, self.width = image_size

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        del index
        base = torch.rand(3, self.height, self.width)
        dx = int(torch.randint(-2, 3, (1,)).item())
        dy = int(torch.randint(-2, 3, (1,)).item())

        frame_list = []
        flow_list = []
        for t in range(self.frames):
            shifted = torch.roll(base, shifts=(dy * t, dx * t), dims=(1, 2))
            frame_list.append(shifted)
            flow = torch.zeros(2, self.height, self.width)
            flow[0, :, :] = float(dx)
            flow[1, :, :] = float(dy)
            flow_list.append(flow)

        frames = torch.stack(frame_list, dim=0)
        flow = torch.stack(flow_list, dim=0)
        delta_t = torch.ones(self.frames)
        flow_valid = torch.ones(self.frames)
        return {"frames": frames, "flow": flow, "delta_t": delta_t, "flow_valid": flow_valid}


class FolderFlowSequenceDataset(Dataset):
    """
    目录结构（示例）:
    root/
      train/
        seq_0001/
          frames/0000.png 0001.png ...
          flow/0000.pt 0001.pt ...
      val/
        seq_0002/
          frames/...
          flow/...
    """

    def __init__(
        self,
        root: str,
        split: str,
        frames: int,
        flow_ext: str = ".pt",
        image_size: Tuple[int, int] | None = None,
        delta_t: float | List[float] = 1.0,
    ) -> None:
        self.root = Path(root) / split
        self.frames = frames
        self.flow_ext = flow_ext
        self.image_size = image_size
        self.delta_t = delta_t
        self.samples = self._scan_samples()
        if not self.samples:
            raise ValueError(f"No valid samples found in {self.root}")

    def _scan_samples(self) -> List[Tuple[List[Path], List[Path]]]:
        if not self.root.exists():
            raise ValueError(f"Dataset split path does not exist: {self.root}")

        seq_dirs = [d for d in sorted(self.root.iterdir()) if d.is_dir()]
        samples: List[Tuple[List[Path], List[Path]]] = []
        for seq_dir in seq_dirs:
            frame_dir = seq_dir / "frames"
            flow_dir = seq_dir / "flow"
            if not frame_dir.exists() or not flow_dir.exists():
                continue

            frame_paths = [
                p for p in sorted(frame_dir.iterdir()) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
            ]
            flow_paths = [p for p in sorted(flow_dir.iterdir()) if p.suffix.lower() == self.flow_ext.lower()]

            if len(frame_paths) < self.frames or len(flow_paths) < self.frames:
                continue

            samples.append((frame_paths[: self.frames], flow_paths[: self.frames]))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_image(path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    @staticmethod
    def _load_flow(path: Path) -> torch.Tensor:
        suffix = path.suffix.lower()
        if suffix == ".pt":
            flow = torch.load(path, map_location="cpu")
            if not isinstance(flow, torch.Tensor):
                raise TypeError(f"Expected Tensor in {path}, got {type(flow)}")
            return flow.float()
        if suffix == ".npy":
            arr = np.load(path)
            flow = torch.from_numpy(arr).float()
            if flow.ndim == 3 and flow.shape[-1] == 2:
                flow = flow.permute(2, 0, 1)
            return flow
        raise ValueError(f"Unsupported flow file suffix: {path.suffix}")

    def _build_delta_t(self) -> torch.Tensor:
        if isinstance(self.delta_t, list):
            if len(self.delta_t) != self.frames:
                raise ValueError(f"delta_t list length must equal frames={self.frames}")
            return torch.tensor(self.delta_t, dtype=torch.float32)
        return torch.full((self.frames,), float(self.delta_t), dtype=torch.float32)

    def _resize_if_needed(self, frames: torch.Tensor, flow: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.image_size is None:
            return frames, flow

        target_h, target_w = self.image_size
        src_h, src_w = frames.shape[-2], frames.shape[-1]
        if src_h == target_h and src_w == target_w:
            return frames, flow

        frames = F.interpolate(frames, size=(target_h, target_w), mode="bilinear", align_corners=False)
        flow = F.interpolate(flow, size=(target_h, target_w), mode="bilinear", align_corners=False)
        flow[:, 0, :, :] *= float(target_w) / float(src_w)
        flow[:, 1, :, :] *= float(target_h) / float(src_h)
        return frames, flow

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        frame_paths, flow_paths = self.samples[index]
        frames = torch.stack([self._load_image(p) for p in frame_paths], dim=0)
        flow = torch.stack([self._load_flow(p) for p in flow_paths], dim=0)

        if flow.ndim != 4 or flow.shape[1] != 2:
            raise ValueError(f"Flow shape must be [T,2,H,W], got {tuple(flow.shape)}")

        frames, flow = self._resize_if_needed(frames, flow)
        delta_t = self._build_delta_t()
        flow_valid = torch.ones(self.frames)
        return {"frames": frames, "flow": flow, "delta_t": delta_t, "flow_valid": flow_valid}


class FlyingChairsFlowDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str,
        image_size: Tuple[int, int] | None = None,
        delta_t: float | List[float] = 1.0,
        split_file: str = "",
    ) -> None:
        self.root = Path(root)
        self.data_root = self.root / "data" if (self.root / "data").exists() else self.root
        self.image_size = image_size
        self.delta_t = delta_t
        self.split = split
        self.split_ids = self._load_split_ids(split_file)
        self.samples = self._scan_samples()
        if not self.samples:
            raise ValueError(f"No FlyingChairs samples found for split={split} at {self.data_root}")

    def _load_split_ids(self, split_file: str) -> List[int] | None:
        if split_file:
            split_path = Path(split_file)
        else:
            default_split = self.root / "FlyingChairs_train_val.txt"
            split_path = default_split if default_split.exists() else Path("")

        if not split_path or not split_path.exists():
            return None

        ids: List[int] = []
        for line in split_path.read_text(encoding="utf-8").splitlines():
            val = line.strip()
            if not val:
                continue
            ids.append(int(val))
        return ids

    def _scan_samples(self) -> List[Tuple[Path, Path, Path]]:
        img1_files = sorted(self.data_root.glob("*_img1.ppm"))
        samples: List[Tuple[Path, Path, Path]] = []
        required_split = 1 if self.split == "train" else 2

        for idx, img1_path in enumerate(img1_files):
            prefix = img1_path.name.replace("_img1.ppm", "")
            img2_path = self.data_root / f"{prefix}_img2.ppm"
            flow_path = self.data_root / f"{prefix}_flow.flo"
            if not img2_path.exists() or not flow_path.exists():
                continue

            if self.split_ids is not None:
                if idx >= len(self.split_ids):
                    continue
                if self.split_ids[idx] != required_split:
                    continue

            samples.append((img1_path, img2_path, flow_path))
        return samples

    @staticmethod
    def _read_image(path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    @staticmethod
    def _read_flo(path: Path) -> torch.Tensor:
        with path.open("rb") as f:
            magic = np.fromfile(f, np.float32, count=1)
            if magic.size != 1 or float(magic[0]) != 202021.25:
                raise ValueError(f"Invalid .flo file magic in {path}")
            width = int(np.fromfile(f, np.int32, count=1)[0])
            height = int(np.fromfile(f, np.int32, count=1)[0])
            data = np.fromfile(f, np.float32, count=height * width * 2)
        flow = data.reshape(height, width, 2)
        return torch.from_numpy(flow).permute(2, 0, 1).contiguous().float()

    def _build_delta_t(self) -> torch.Tensor:
        frames = 2
        if isinstance(self.delta_t, list):
            if len(self.delta_t) != frames:
                raise ValueError("For FlyingChairs, delta_t list length must be 2")
            return torch.tensor(self.delta_t, dtype=torch.float32)
        return torch.full((frames,), float(self.delta_t), dtype=torch.float32)

    def _resize_if_needed(self, frames: torch.Tensor, flow: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.image_size is None:
            return frames, flow

        target_h, target_w = self.image_size
        src_h, src_w = frames.shape[-2], frames.shape[-1]
        if src_h == target_h and src_w == target_w:
            return frames, flow

        frames = F.interpolate(frames, size=(target_h, target_w), mode="bilinear", align_corners=False)
        flow = F.interpolate(flow.unsqueeze(0), size=(target_h, target_w), mode="bilinear", align_corners=False).squeeze(0)
        flow[0, :, :] *= float(target_w) / float(src_w)
        flow[1, :, :] *= float(target_h) / float(src_h)
        return frames, flow

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        img1_path, img2_path, flow_path = self.samples[index]
        frame1 = self._read_image(img1_path)
        frame2 = self._read_image(img2_path)
        flow01 = self._read_flo(flow_path)

        frames = torch.stack([frame1, frame2], dim=0)
        flow01 = flow01.float()
        frames, flow01 = self._resize_if_needed(frames, flow01)

        # FlyingChairs 提供 img1->img2 单向监督，第二时刻不参与监督。
        zero_flow = torch.zeros_like(flow01)
        flow = torch.stack([flow01, zero_flow], dim=0)
        flow_valid = torch.tensor([1.0, 0.0], dtype=torch.float32)
        delta_t = self._build_delta_t()
        return {"frames": frames, "flow": flow, "delta_t": delta_t, "flow_valid": flow_valid}


def build_dataloaders(cfg: Dict) -> Tuple[DataLoader, DataLoader]:
    dataset_type = cfg["dataset"]["type"]
    batch_size = cfg["train"]["batch_size"]
    num_workers = cfg["dataset"]["num_workers"]

    if dataset_type == "synthetic":
        data_cfg = SyntheticConfig(
            length_train=cfg["dataset"]["train_size"],
            length_val=cfg["dataset"]["val_size"],
            frames=cfg["dataset"]["frames"],
            image_size=tuple(cfg["dataset"]["image_size"]),
            batch_size=batch_size,
            num_workers=num_workers,
        )
        train_ds = SyntheticFlowSequenceDataset(data_cfg.length_train, data_cfg.frames, data_cfg.image_size)
        val_ds = SyntheticFlowSequenceDataset(data_cfg.length_val, data_cfg.frames, data_cfg.image_size)
    elif dataset_type == "folder":
        image_size = cfg["dataset"].get("image_size", None)
        image_size_tuple = tuple(image_size) if image_size is not None else None
        root = cfg["dataset"]["root"]
        frames = cfg["dataset"]["frames"]
        flow_ext = cfg["dataset"].get("flow_ext", ".pt")
        delta_t = cfg["dataset"].get("delta_t", 1.0)

        train_ds = FolderFlowSequenceDataset(
            root=root,
            split=cfg["dataset"].get("train_split", "train"),
            frames=frames,
            flow_ext=flow_ext,
            image_size=image_size_tuple,
            delta_t=delta_t,
        )
        val_ds = FolderFlowSequenceDataset(
            root=root,
            split=cfg["dataset"].get("val_split", "val"),
            frames=frames,
            flow_ext=flow_ext,
            image_size=image_size_tuple,
            delta_t=delta_t,
        )
    elif dataset_type == "flyingchairs":
        image_size = cfg["dataset"].get("image_size", None)
        image_size_tuple = tuple(image_size) if image_size is not None else None
        root = cfg["dataset"]["root"]
        delta_t = cfg["dataset"].get("delta_t", 1.0)
        split_file = cfg["dataset"].get("split_file", "")

        train_ds = FlyingChairsFlowDataset(
            root=root,
            split="train",
            image_size=image_size_tuple,
            delta_t=delta_t,
            split_file=split_file,
        )
        val_ds = FlyingChairsFlowDataset(
            root=root,
            split="val",
            image_size=image_size_tuple,
            delta_t=delta_t,
            split_file=split_file,
        )
    else:
        raise ValueError(f"Unsupported dataset.type={dataset_type}, expected synthetic, folder or flyingchairs")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
    )
    return train_loader, val_loader
