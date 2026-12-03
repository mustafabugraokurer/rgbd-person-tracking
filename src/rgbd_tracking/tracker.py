"""Minimal SORT-style multi-object tracker (Kalman filter + Hungarian matching on IoU).

Written from scratch (numpy + scipy) as a transparent baseline next to ByteTrack.
State per track: [cx, cy, w, h, vcx, vcy, vw, vh] with a constant-velocity model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detections


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) x1y1x2y2 boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _xyxy_to_z(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]], float)


def _x_to_xyxy(x: np.ndarray) -> np.ndarray:
    cx, cy, w, h = x[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)


@dataclass
class KalmanBoxTrack:
    track_id: int
    x: np.ndarray                      # (8,) state
    P: np.ndarray                      # (8,8) covariance
    score: float = 0.0
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    history: list = field(default_factory=list)

    # constant-velocity model matrices (dt = 1 frame)
    F = np.eye(8); F[:4, 4:] = np.eye(4)
    H = np.eye(4, 8)

    @classmethod
    def create(cls, track_id: int, box: np.ndarray, score: float) -> KalmanBoxTrack:
        x = np.zeros(8); x[:4] = _xyxy_to_z(box)
        P = np.diag([10, 10, 10, 10, 1e3, 1e3, 1e3, 1e3]).astype(float)
        return cls(track_id, x, P, score)

    def _noise(self) -> tuple[np.ndarray, np.ndarray]:
        h = max(self.x[3], 1.0)  # scale noise with box height (as in DeepSORT)
        q = np.diag([(0.05 * h) ** 2] * 4 + [(0.01 * h) ** 2] * 4)
        r = np.diag([(0.05 * h) ** 2] * 4)
        return q, r

    def predict(self) -> np.ndarray:
        q, _ = self._noise()
        self.x = self.F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = self.F @ self.P @ self.F.T + q
        self.age += 1
        self.time_since_update += 1
        return _x_to_xyxy(self.x)

    def update(self, box: np.ndarray, score: float) -> None:
        _, r = self._noise()
        z = _xyxy_to_z(box)
        S = self.H @ self.P @ self.H.T + r
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P
        self.score, self.hits, self.time_since_update = score, self.hits + 1, 0

    @property
    def box(self) -> np.ndarray:
        return _x_to_xyxy(self.x)


class SimpleTracker:
    """SORT-like tracker. ``update`` returns confirmed, currently-matched tracks."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30, min_hits: int = 3) -> None:
        self.iou_threshold, self.max_age, self.min_hits = iou_threshold, max_age, min_hits
        self.tracks: list[KalmanBoxTrack] = []
        self._next_id = 1

    def update(self, dets: Detections) -> Detections:
        predicted = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)
        iou = iou_matrix(predicted, dets.boxes)
        matched_t, matched_d = set(), set()
        if iou.size:
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.iou_threshold:
                    self.tracks[r].update(dets.boxes[c], float(dets.scores[c]))
                    matched_t.add(r); matched_d.add(c)
        for c in range(len(dets)):
            if c not in matched_d:
                self.tracks.append(KalmanBoxTrack.create(self._next_id, dets.boxes[c],
                                                         float(dets.scores[c])))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        out = [t for t in self.tracks if t.time_since_update == 0 and t.hits >= self.min_hits]
        if not out:
            return Detections()
        return Detections(
            np.array([t.box for t in out], np.float32),
            np.array([t.score for t in out], np.float32),
            np.array([t.track_id for t in out], int),
        )
