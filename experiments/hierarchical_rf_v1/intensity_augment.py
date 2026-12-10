"""Small, smooth T1 intensity perturbations shared across RF cascade stages."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def augment_uint8(volume: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a gentle multiplicative bias field and monotonic histogram warp."""
    x = volume.astype(np.float32) / 255.0
    grid = rng.normal(0.0, 0.035, size=(1, 1, 5, 6, 5)).astype(np.float32)
    grid_t = torch.from_numpy(grid)
    bias = F.interpolate(grid_t, size=x.shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    y = x * np.exp(np.clip(bias, -0.12, 0.12))
    gain = rng.uniform(0.90, 1.10)
    shift = rng.uniform(-0.025, 0.025)
    gamma = rng.uniform(0.85, 1.18)
    y = np.clip(y, 0, 1) ** gamma
    # A strictly increasing knot map adds mild scanner-style histogram variation.
    xp = np.linspace(0, 1, 7)
    increments = rng.uniform(0.82, 1.18, size=6)
    fp = np.r_[0.0, np.cumsum(increments)]
    fp /= fp[-1]
    y = np.interp(y, xp, fp).astype(np.float32)
    y = np.clip(gain * y + shift, 0, 1)
    y[x == 0] = 0
    return np.rint(y * 255).astype(np.uint8)
