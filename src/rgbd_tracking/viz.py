"""Overlay drawing and final frame composition."""

from __future__ import annotations

import cv2
import numpy as np

from .bev import id_color
from .follow import FollowCommand
from .localization import Person3D

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_camera(bgr: np.ndarray, people: list[Person3D], target_id: int | None) -> np.ndarray:
    img = bgr.copy()
    for p in people:
        x1, y1, x2, y2 = (int(v) for v in p.box)
        col = id_color(p.track_id)
        thick = 3 if p.track_id == target_id else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        label = f"ID{p.track_id} {p.distance:.2f}m"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        ty = y1 if y1 - th - 8 >= 0 else y1 + th + 8  # keep label inside the image
        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 6, ty), col, -1)
        cv2.putText(img, label, (x1 + 3, ty - 5), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        if p.track_id == target_id:
            cv2.putText(img, "TARGET", (x1 + 3, y2 - 6), FONT, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def depth_colormap(depth_m: np.ndarray, max_m: float = 5.0) -> np.ndarray:
    d = np.clip(depth_m / max_m, 0, 1)
    cm = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cm[depth_m <= 0] = 0  # invalid depth = black
    return cm


def info_panel(width: int, height: int, cmd: FollowCommand, people: list[Person3D],
               fps: float, frame_idx: int, tracker: str) -> np.ndarray:
    img = np.full((height, width, 3), 18, np.uint8)
    y = 26
    cv2.putText(img, f"frame {frame_idx}  |  pipeline {fps:5.1f} FPS  |  tracker: {tracker}",
                (12, y), FONT, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    y += 30
    col = (0, 255, 255) if cmd.target_id is not None else (120, 120, 255)
    cv2.putText(img, cmd.as_text(), (12, y), FONT, 0.55, col, 1, cv2.LINE_AA)
    y += 30
    cv2.putText(img, "ID   X[m]   Y[m]   Z[m]   dist  bearing", (12, y), FONT, 0.5,
                (160, 160, 160), 1, cv2.LINE_AA)
    for p in sorted(people, key=lambda q: q.distance)[:5]:
        y += 24
        x, yy, z = p.position
        cv2.putText(img, f"{p.track_id:<4d}{x:+6.2f} {yy:+6.2f} {z:6.2f} {p.distance:6.2f} {p.bearing_deg:+6.1f}",
                    (12, y), FONT, 0.5, id_color(p.track_id), 1, cv2.LINE_AA)
    return img


def compose(camera: np.ndarray, depth_vis: np.ndarray, bev: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """Layout: [camera 640x480 | BEV 480x480] over [depth 320x240 | info 800x240]."""
    top = np.hstack([camera, bev])
    small_depth = cv2.resize(depth_vis, (320, 240), interpolation=cv2.INTER_NEAREST)
    cv2.putText(small_depth, "aligned depth", (8, 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    bottom = np.hstack([small_depth, panel])
    return np.vstack([top, bottom])
