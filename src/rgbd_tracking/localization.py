"""3D localization of tracked persons and per-track temporal smoothing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Intrinsics, backproject
from .depth import box_depth
from .detector import Detections


@dataclass
class Person3D:
    track_id: int
    box: np.ndarray            # x1y1x2y2 pixels
    score: float
    position: np.ndarray       # smoothed (X, Y, Z) camera frame, meters
    raw_position: np.ndarray   # unsmoothed measurement

    @property
    def distance(self) -> float:
        """Ground-plane distance (ignores the vertical axis)."""
        return float(np.hypot(self.position[0], self.position[2]))

    @property
    def bearing_deg(self) -> float:
        """Horizontal angle; positive = person is to the right of the optical axis."""
        return float(np.degrees(np.arctan2(self.position[0], self.position[2])))


@dataclass
class _SmoothState:
    pos: np.ndarray
    last_seen: int


@dataclass
class PositionSmoother:
    """Exponential smoothing with outlier gating, per track ID.

    A measurement jumping more than ``gate_m`` from the current estimate is blended with a
    much smaller weight (likely depth noise / box partially on background), so a single bad
    frame cannot teleport a person.
    """

    alpha: float = 0.35
    gate_m: float = 0.7
    gated_alpha: float = 0.08
    forget_after: int = 30
    _states: dict[int, _SmoothState] = field(default_factory=dict)

    def __call__(self, track_id: int, meas: np.ndarray, frame_idx: int) -> np.ndarray:
        st = self._states.get(track_id)
        if st is None or frame_idx - st.last_seen > self.forget_after:
            self._states[track_id] = _SmoothState(meas.copy(), frame_idx)
            return meas.copy()
        a = self.alpha if np.linalg.norm(meas - st.pos) < self.gate_m else self.gated_alpha
        st.pos = (1 - a) * st.pos + a * meas
        st.last_seen = frame_idx
        return st.pos.copy()


def localize(dets: Detections, depth_m: np.ndarray, k: Intrinsics,
             smoother: PositionSmoother, frame_idx: int,
             depth_method: str = "foreground") -> list[Person3D]:
    """Back-project tracked boxes to 3D using a robust box depth. Boxes without valid depth are skipped."""
    if dets.ids is None:
        return []
    people: list[Person3D] = []
    for box, score, tid in zip(dets.boxes, dets.scores, dets.ids):
        z = box_depth(depth_m, box, method=depth_method)
        if z is None:
            continue
        u = (box[0] + box[2]) / 2
        v = box[1] + 0.4 * (box[3] - box[1])  # torso height row
        raw = backproject(u, v, z, k)
        people.append(Person3D(int(tid), box, float(score), smoother(int(tid), raw, frame_idx), raw))
    return people
