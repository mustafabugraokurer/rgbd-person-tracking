"""Bird's-eye-view (top-down) panel: robot at origin, obstacle costmap + tracked persons."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Intrinsics
from .localization import Person3D


def id_color(track_id: int) -> tuple[int, int, int]:
    """Stable, distinct BGR color per track ID."""
    hue = (track_id * 47) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def obstacle_grid(points: np.ndarray, camera_height_m: float, z_band: tuple[float, float],
                  cell_m: float, x_range: tuple[float, float], fwd_range: tuple[float, float]
                  ) -> np.ndarray:
    """Project a camera-frame point cloud onto the floor plane as a 2D hit-count grid.

    Assumes a roughly level camera mounted ``camera_height_m`` above the floor (optical Y axis
    points down). Points whose height above the floor is outside ``z_band`` (floor, ceiling)
    are discarded. Grid axes: rows = forward (Z), cols = lateral (X).
    """
    nx = int((x_range[1] - x_range[0]) / cell_m)
    nz = int((fwd_range[1] - fwd_range[0]) / cell_m)
    grid = np.zeros((nz, nx), np.int32)
    if len(points) == 0:
        return grid
    height = camera_height_m - points[:, 1]
    keep = (height > z_band[0]) & (height < z_band[1])
    p = points[keep]
    ix = ((p[:, 0] - x_range[0]) / cell_m).astype(int)
    iz = ((p[:, 2] - fwd_range[0]) / cell_m).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
    np.add.at(grid, (iz[ok], ix[ok]), 1)
    return grid


@dataclass
class BEVRenderer:
    size: int = 480
    px_per_m: float = 80.0
    cell_m: float = 0.05
    camera_height_m: float = 1.2
    z_band: tuple[float, float] = (0.15, 1.9)
    min_hits: int = 2
    intrinsics: Intrinsics = field(default_factory=Intrinsics.tum_fr3)
    trail_len: int = 40
    _trails: dict[int, deque] = field(default_factory=lambda: defaultdict(deque))

    @property
    def origin(self) -> tuple[int, int]:
        return self.size // 2, self.size - 30

    def to_px(self, x: float, z: float) -> tuple[int, int]:
        ox, oy = self.origin
        return int(ox + x * self.px_per_m), int(oy - z * self.px_per_m)

    def render(self, points: np.ndarray, people: list[Person3D], target_id: int | None) -> np.ndarray:
        s, ppm = self.size, self.px_per_m
        img = np.full((s, s, 3), 28, np.uint8)
        ox, oy = self.origin
        half_w = s / 2 / ppm
        fwd = oy / ppm
        grid = obstacle_grid(points, self.camera_height_m, self.z_band, self.cell_m,
                             (-half_w, half_w), (0.0, fwd))
        occ = grid >= self.min_hits
        if occ.any():
            inten = np.where(occ, np.clip(70 + grid * 10, 0, 230), 0).astype(np.uint8)
            h_px = int(round(grid.shape[0] * self.cell_m * ppm))
            layer = cv2.resize(inten[::-1], (s, h_px), interpolation=cv2.INTER_NEAREST)
            roi = img[oy - h_px:oy]
            mask = layer > 0
            roi[mask] = np.repeat(layer[mask][:, None], 3, axis=1)
        # range rings + FOV
        for m in range(1, int(fwd) + 1):
            cv2.circle(img, (ox, oy), int(m * ppm), (70, 70, 70), 1, cv2.LINE_AA)
            cv2.putText(img, f"{m}m", (ox + 4, oy - int(m * ppm) + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
        hfov = np.arctan2(self.intrinsics.width / 2, self.intrinsics.fx)
        for sgn in (-1, 1):
            end = self.to_px(sgn * np.tan(hfov) * fwd, fwd)
            cv2.line(img, (ox, oy), end, (90, 90, 140), 1, cv2.LINE_AA)
        # people: trails, dots, labels
        alive = {p.track_id for p in people}
        for tid in list(self._trails):
            if tid not in alive:
                del self._trails[tid]
        for p in people:
            tr = self._trails[p.track_id]
            tr.append(self.to_px(p.position[0], p.position[2]))
            while len(tr) > self.trail_len:
                tr.popleft()
            col = id_color(p.track_id)
            if len(tr) > 1:
                cv2.polylines(img, [np.array(tr, np.int32)], False, col, 1, cv2.LINE_AA)
            c = tr[-1]
            if p.track_id == target_id:
                cv2.line(img, (ox, oy), c, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(img, c, 14, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(img, c, 8, col, -1, cv2.LINE_AA)
            cv2.putText(img, f"ID{p.track_id} {p.distance:.1f}m", (c[0] + 12, c[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        # robot
        pts = np.array([[ox, oy - 14], [ox - 9, oy + 8], [ox + 9, oy + 8]], np.int32)
        cv2.fillPoly(img, [pts], (0, 200, 0))
        cv2.putText(img, "BEV / costmap (top-down)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        return img
