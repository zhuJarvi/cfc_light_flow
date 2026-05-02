from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(path: str, default_path: str | None = None) -> Dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if default_path is None:
        return cfg

    with Path(default_path).open("r", encoding="utf-8") as f:
        default_cfg = yaml.safe_load(f) or {}
    return _merge_dict(default_cfg, cfg)

