"""Person detectors.

- ``UltralyticsPersonDetector``: wraps an ultralytics YOLO model (.pt / .onnx / .engine).
  Also exposes ByteTrack via ``model.track`` so detection and association happen in one call.
- ``OnnxPersonDetector``: dependency-light detector (onnxruntime + numpy + OpenCV only, no
  torch). This is the variant meant for the ROS 2 node / Jetson where installing torch is
  undesirable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

PERSON_CLASS = 0  # COCO


@dataclass
class Detections:
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # x1y1x2y2
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    ids: np.ndarray | None = None  # track IDs if produced by a tracker

    def __len__(self) -> int:
        return int(self.boxes.shape[0])


class Detector(Protocol):
    def detect(self, bgr: np.ndarray) -> Detections: ...


class UltralyticsPersonDetector:
    def __init__(self, weights: str | Path = "yolo11n.pt", conf: float = 0.4,
                 imgsz: int = 640, device: str | None = None, half: bool = False) -> None:
        from ultralytics import YOLO  # imported lazily: heavy dependency

        self.model = YOLO(str(weights), task="detect")
        self.conf, self.imgsz, self.device, self.half = conf, imgsz, device, half
        self.last_speed: dict[str, float] = {}

    def _kwargs(self) -> dict:
        kw = dict(conf=self.conf, imgsz=self.imgsz, classes=[PERSON_CLASS], verbose=False)
        if self.half:
            kw["half"] = True
        if self.device is not None:
            kw["device"] = self.device
        return kw

    @staticmethod
    def _to_dets(result) -> Detections:
        b = result.boxes
        if b is None or len(b) == 0:
            return Detections()
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else None
        return Detections(b.xyxy.cpu().numpy().astype(np.float32),
                          b.conf.cpu().numpy().astype(np.float32), ids)

    def detect(self, bgr: np.ndarray) -> Detections:
        r = self.model.predict(bgr, **self._kwargs())[0]
        self.last_speed = dict(r.speed)
        return self._to_dets(r)

    def track(self, bgr: np.ndarray, tracker_cfg: str = "bytetrack.yaml") -> Detections:
        """Detection + ByteTrack association (state kept inside the ultralytics model)."""
        r = self.model.track(bgr, persist=True, tracker=tracker_cfg, **self._kwargs())[0]
        self.last_speed = dict(r.speed)
        d = self._to_dets(r)
        if d.ids is None:  # unconfirmed tracks only -> nothing to report yet
            return Detections()
        return d


def letterbox(img: np.ndarray, size: tuple[int, int] = (640, 640), color: int = 114
              ) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to ``size`` = (h, w). Returns (img, scale, (padx, pady))."""
    h, w = img.shape[:2]
    th, tw = size
    r = min(th / h, tw / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = img if (nw, nh) == (w, h) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px, py = (tw - nw) // 2, (th - nh) // 2
    if (px, py) == (0, 0) and (nh, nw) == (th, tw):
        return resized, r, (0, 0)
    out = np.full((th, tw, 3), color, dtype=np.uint8)
    out[py:py + nh, px:px + nw] = resized
    return out, r, (px, py)


class OnnxPersonDetector:
    """YOLOv8/YOLO11 ONNX (ultralytics export, output [1, 4+80, N]) with numpy decode + NMS."""

    def __init__(self, onnx_path: str | Path, conf: float = 0.4, iou: float = 0.5,
                 providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):  # load CUDA/cuDNN from pip nvidia-* wheels if present
            try:
                ort.preload_dlls()
            except Exception:
                pass
        avail = ort.get_available_providers()
        providers = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                                  if p in avail]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.input_hw = tuple(int(v) for v in self.session.get_inputs()[0].shape[2:4])
        self.conf, self.iou = conf, iou

    def preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        img, r, pad = letterbox(bgr, self.input_hw)
        x = cv2.dnn.blobFromImage(img, scalefactor=1 / 255.0, swapRB=True)  # NCHW float32 RGB
        return x, r, pad

    def postprocess(self, out: np.ndarray, r: float, pad: tuple[int, int],
                    shape: tuple[int, int]) -> Detections:
        pred = out[0].T  # (N, 84)
        scores = pred[:, 4 + PERSON_CLASS]
        keep = scores > self.conf
        pred, scores = pred[keep], scores[keep]
        if pred.shape[0] == 0:
            return Detections()
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.iou)
        idx = np.array(idx).reshape(-1).astype(int)
        return Detections(boxes[idx].astype(np.float32), scores[idx].astype(np.float32))

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: x})[0]

    def detect(self, bgr: np.ndarray) -> Detections:
        x, r, pad = self.preprocess(bgr)
        return self.postprocess(self.infer(x), r, pad, bgr.shape[:2])
