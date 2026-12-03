"""End-to-end perception pipeline: detect -> track -> depth -> 3D -> BEV obstacles -> follow."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .camera import Intrinsics, depth_to_points
from .detector import Detections, Detector, UltralyticsPersonDetector
from .follow import FollowCommand, FollowController
from .localization import Person3D, PositionSmoother, localize
from .tracker import SimpleTracker


@dataclass
class FrameResult:
    frame_idx: int
    people: list[Person3D]
    command: FollowCommand
    obstacle_points: np.ndarray
    timings_ms: dict[str, float] = field(default_factory=dict)


class PerceptionPipeline:
    """Framework-agnostic core used by both the offline demo and the ROS 2 node.

    tracker: ``bytetrack`` (ultralytics ByteTrack, requires ``UltralyticsPersonDetector``)
             or ``simple`` (our own Kalman + Hungarian tracker, works with any detector).
    """

    def __init__(self, detector: Detector, intrinsics: Intrinsics, tracker: str = "bytetrack",
                 follow: FollowController | None = None, depth_method: str = "foreground",
                 cloud_stride: int = 4) -> None:
        if tracker == "bytetrack" and not isinstance(detector, UltralyticsPersonDetector):
            raise ValueError("bytetrack requires UltralyticsPersonDetector; use tracker='simple'")
        if tracker not in ("bytetrack", "simple"):
            raise ValueError(f"unknown tracker {tracker}")
        self.detector, self.k, self.tracker_kind = detector, intrinsics, tracker
        self.simple_tracker = SimpleTracker() if tracker == "simple" else None
        self.smoother = PositionSmoother()
        self.follow = follow or FollowController()
        self.depth_method, self.cloud_stride = depth_method, cloud_stride

    def _track(self, bgr: np.ndarray) -> Detections:
        if self.tracker_kind == "bytetrack":
            return self.detector.track(bgr)  # type: ignore[attr-defined]
        return self.simple_tracker.update(self.detector.detect(bgr))  # type: ignore[union-attr]

    def process(self, bgr: np.ndarray, depth_m: np.ndarray, frame_idx: int) -> FrameResult:
        t0 = time.perf_counter()
        tracks = self._track(bgr)
        t1 = time.perf_counter()
        people = localize(tracks, depth_m, self.k, self.smoother, frame_idx, self.depth_method)
        # obstacle cloud without person pixels (persons are handled as dynamic objects)
        mask = np.zeros(depth_m.shape, bool)
        for b in tracks.boxes:
            x1, y1, x2, y2 = (int(v) for v in b)
            mask[max(0, y1):y2, max(0, x1):x2] = True
        points = depth_to_points(depth_m, self.k, stride=self.cloud_stride, exclude_mask=mask)
        cmd = self.follow.update(people)
        t2 = time.perf_counter()
        return FrameResult(frame_idx, people, cmd, points,
                           {"detect_track": (t1 - t0) * 1e3, "depth_3d_follow": (t2 - t1) * 1e3})
