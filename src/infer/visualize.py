from __future__ import annotations

import colorsys

import numpy as np


def flow_to_rgb(flow: np.ndarray, max_magnitude: float = 10.0) -> np.ndarray:
    """
    flow: [2, H, W]
    return: [H, W, 3] uint8
    """
    u = flow[0]
    v = flow[1]
    mag = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    hue = (ang + np.pi) / (2.0 * np.pi)
    sat = np.clip(mag / max_magnitude, 0.0, 1.0)
    val = np.ones_like(sat)

    h, w = hue.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            rgb[y, x] = colorsys.hsv_to_rgb(float(hue[y, x]), float(sat[y, x]), float(val[y, x]))

    return (rgb * 255.0).astype(np.uint8)

