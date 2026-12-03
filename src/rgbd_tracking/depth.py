"""Robust per-person depth estimation from a depth image and a 2D bounding box."""

from __future__ import annotations

import numpy as np


def shrink_box(box: np.ndarray, sx: float = 0.5, sy: float = 0.6,
               shape: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
    """Shrink an (x1, y1, x2, y2) box around its center by factors (sx, sy) and clip to image.

    The central region of a person box contains mostly torso pixels; the borders contain
    background, which would bias the depth estimate.
    """
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * sx / 2, (y2 - y1) * sy / 2
    # bias slightly upwards (torso, not legs/floor)
    cy -= 0.1 * (y2 - y1)
    a, b, c, d = int(cx - hw), int(cy - hh), int(np.ceil(cx + hw)), int(np.ceil(cy + hh))
    if shape is not None:
        h, w = shape
        a, c = max(0, a), min(w, c)
        b, d = max(0, b), min(h, d)
    return a, b, max(a + 1, c), max(b + 1, d)


def robust_depth(
    values: np.ndarray,
    z_min: float = 0.3,
    z_max: float = 8.0,
    method: str = "foreground",
    band: float = 0.4,
    min_valid: int = 20,
) -> float | None:
    """Robust depth (meters) of a pixel patch; returns None if too few valid pixels.

    - ``median``: median of valid (non-zero, in-range) depths.
    - ``foreground``: take the 25th percentile as a foreground seed, then median of values
      within ``band`` meters of it. More robust when background leaks into the box.
    """
    v = np.asarray(values, dtype=np.float32).ravel()
    v = v[(v > z_min) & (v < z_max) & np.isfinite(v)]
    if v.size < min_valid:
        return None
    if method == "median":
        return float(np.median(v))
    if method == "foreground":
        seed = float(np.percentile(v, 25))
        near = v[np.abs(v - seed) < band]
        return float(np.median(near)) if near.size >= max(5, min_valid // 4) else float(np.median(v))
    raise ValueError(f"unknown method: {method}")


def box_depth(depth_m: np.ndarray, box: np.ndarray, method: str = "foreground") -> float | None:
    """Robust depth of a person given its bounding box."""
    x1, y1, x2, y2 = shrink_box(box, shape=depth_m.shape[:2])
    return robust_depth(depth_m[y1:y2, x1:x2], method=method)
