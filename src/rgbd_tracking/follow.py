"""Person-following target selection and controller set-points."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .localization import Person3D


@dataclass
class FollowCommand:
    target_id: int | None
    distance_m: float = 0.0
    heading_deg: float = 0.0          # + = target is to the right
    distance_error_m: float = 0.0     # + = too far -> drive forward
    linear_x: float = 0.0             # m/s, what would go to /cmd_vel
    angular_z: float = 0.0            # rad/s, ROS convention: + = turn left

    def as_text(self) -> str:
        if self.target_id is None:
            return "FOLLOW: no target -> stop"
        return (f"FOLLOW id={self.target_id} d={self.distance_m:.2f}m "
                f"head={self.heading_deg:+.1f}deg err={self.distance_error_m:+.2f}m "
                f"v={self.linear_x:+.2f}m/s w={self.angular_z:+.2f}rad/s")


@dataclass
class FollowController:
    """Keeps following the same ID while it is visible (hysteresis); otherwise picks a new target.

    Selection policy: ``nearest`` (smallest ground distance) or ``largest`` (biggest box area).
    The P-controller output is only a set-point example; the real robot would feed heading /
    distance error into its balance + motion controller (or Nav2 as a goal).
    """

    policy: str = "nearest"
    desired_distance_m: float = 1.2
    k_lin: float = 0.6
    k_ang: float = 1.5
    max_lin: float = 0.6
    max_ang: float = 1.0
    lost_patience: int = 15
    target_id: int | None = None
    _lost_frames: int = 0

    def _select(self, people: list[Person3D]) -> Person3D:
        if self.policy == "largest":
            return max(people, key=lambda p: (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]))
        return min(people, key=lambda p: p.distance)

    def update(self, people: list[Person3D]) -> FollowCommand:
        current = next((p for p in people if p.track_id == self.target_id), None)
        if current is None:
            self._lost_frames += 1
            if self.target_id is not None and self._lost_frames <= self.lost_patience:
                return FollowCommand(self.target_id)  # hold: wait for re-acquisition, no motion
            if not people:
                self.target_id = None
                return FollowCommand(None)
            current = self._select(people)
            self.target_id = current.track_id
        self._lost_frames = 0
        dist, head = current.distance, current.bearing_deg
        err = dist - self.desired_distance_m
        v = float(np.clip(self.k_lin * err, -self.max_lin, self.max_lin))
        w = float(np.clip(-self.k_ang * np.radians(head), -self.max_ang, self.max_ang))
        return FollowCommand(current.track_id, dist, head, err, v, w)
