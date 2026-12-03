"""Pinhole camera model utilities (back-projection, point clouds)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics. Camera frame convention (optical): X right, Y down, Z forward."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 480

    @classmethod
    def tum_fr3(cls) -> Intrinsics:
        """Freiburg 3 (Asus Xtion) intrinsics from the TUM RGB-D benchmark."""
        return cls(fx=535.4, fy=539.2, cx=320.1, cy=247.6, width=640, height=480)

    def scaled(self, sx: float, sy: float) -> Intrinsics:
        """Intrinsics for an image resized by (sx, sy)."""
        return Intrinsics(
            self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy,
            int(round(self.width * sx)), int(round(self.height * sy)),
        )


def backproject(u: float, v: float, z: float, k: Intrinsics) -> np.ndarray:
    """Back-project a pixel (u, v) with metric depth z to a 3D point in the camera frame."""
    x = (u - k.cx) * z / k.fx
    y = (v - k.cy) * z / k.fy
    return np.array([x, y, z], dtype=np.float64)


def project(point: np.ndarray, k: Intrinsics) -> tuple[float, float]:
    """Project a 3D camera-frame point to pixel coordinates."""
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    return k.fx * x / z + k.cx, k.fy * y / z + k.cy


def depth_to_points(
    depth_m: np.ndarray,
    k: Intrinsics,
    stride: int = 4,
    z_min: float = 0.3,
    z_max: float = 6.0,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a metric depth image to an (N, 3) point cloud, subsampled by ``stride``.

    Pixels with invalid depth (0 / out of range) or inside ``exclude_mask`` are dropped.
    """
    d = depth_m[::stride, ::stride]
    vs, us = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    valid = (d > z_min) & (d < z_max)
    if exclude_mask is not None:
        valid &= ~exclude_mask[::stride, ::stride]
    z = d[valid]
    u = us[valid].astype(np.float64)
    v = vs[valid].astype(np.float64)
    x = (u - k.cx) * z / k.fx
    y = (v - k.cy) * z / k.fy
    return np.stack([x, y, z], axis=1)
