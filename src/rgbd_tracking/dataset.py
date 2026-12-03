"""TUM RGB-D dataset loader with RGB/depth timestamp association."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import Intrinsics

TUM_DEPTH_SCALE = 5000.0  # raw uint16 value per meter


@dataclass
class RGBDFrame:
    index: int
    timestamp: float
    rgb: np.ndarray       # HxWx3 uint8, BGR
    depth_m: np.ndarray   # HxW float32, meters (0 = invalid)


def read_file_list(path: Path) -> list[tuple[float, str]]:
    """Parse a TUM ``rgb.txt`` / ``depth.txt`` file into (timestamp, relative_path) pairs."""
    entries: list[tuple[float, str]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ts, rel = line.split()[:2]
        entries.append((float(ts), rel))
    entries.sort()
    return entries


def associate(
    rgb: list[tuple[float, str]],
    depth: list[tuple[float, str]],
    max_dt: float = 0.02,
) -> list[tuple[float, str, str]]:
    """Greedy nearest-timestamp association (each depth frame used at most once)."""
    depth_ts = [t for t, _ in depth]
    used: set[int] = set()
    pairs: list[tuple[float, str, str]] = []
    for t, rgb_path in rgb:
        i = bisect_left(depth_ts, t)
        best, best_dt = -1, max_dt
        for j in (i - 1, i):
            if 0 <= j < len(depth_ts) and j not in used:
                dt = abs(depth_ts[j] - t)
                if dt <= best_dt:
                    best, best_dt = j, dt
        if best >= 0:
            used.add(best)
            pairs.append((t, rgb_path, depth[best][1]))
    return pairs


class TUMSequence:
    """Iterable over associated RGB-D frames of a TUM sequence directory."""

    def __init__(self, root: str | Path, max_dt: float = 0.02,
                 intrinsics: Intrinsics | None = None) -> None:
        self.root = Path(root)
        if not (self.root / "rgb.txt").exists():
            raise FileNotFoundError(f"{self.root} is not a TUM sequence (rgb.txt missing)")
        self.pairs = associate(
            read_file_list(self.root / "rgb.txt"),
            read_file_list(self.root / "depth.txt"),
            max_dt,
        )
        self.intrinsics = intrinsics or Intrinsics.tum_fr3()

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> RGBDFrame:
        t, rgb_rel, depth_rel = self.pairs[idx]
        rgb = cv2.imread(str(self.root / rgb_rel), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(self.root / depth_rel), cv2.IMREAD_UNCHANGED)
        if rgb is None or raw is None:
            raise OSError(f"failed to read frame {idx}: {rgb_rel} / {depth_rel}")
        depth_m = raw.astype(np.float32) / TUM_DEPTH_SCALE
        return RGBDFrame(idx, t, rgb, depth_m)

    def frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator[RGBDFrame]:
        stop = len(self) if stop is None else min(stop, len(self))
        for i in range(start, stop, step):
            yield self[i]
