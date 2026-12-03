#!/usr/bin/env python3
"""Benchmark detector latency on real TUM frames: PyTorch vs ONNX Runtime vs TensorRT.

All backends run on the same frames (batch 1) after a warm-up. Input size: ultralytics PyTorch
uses its default "rect" letterbox (640x480 frames -> 480x640 tensor); the exported ONNX/TRT
models are static 1x3x480x640, so all backends process the same number of pixels.
- end-to-end: wall time of preprocess + inference + decode/NMS for one frame
- inference:  model forward only (ultralytics ``speed['inference']`` for PyTorch; the
  ``session.run`` / ``execute_async_v3`` + copy time for the raw ORT / TRT backends)
- agreement:  person-box match rate vs. PyTorch FP32 (greedy IoU>=0.5), to show that FP16 /
  ONNX conversions did not change the detections in a meaningful way

    python scripts/benchmark.py --n 300 --out results/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rgbd_tracking.dataset import TUMSequence  # noqa: E402
from rgbd_tracking.detector import OnnxPersonDetector, UltralyticsPersonDetector  # noqa: E402
from rgbd_tracking.tracker import iou_matrix  # noqa: E402


def gpu_name() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        return "n/a"


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def stats(xs: list[float]) -> dict[str, float]:
    xs = sorted(xs)
    m = statistics.fmean(xs)
    return {"mean_ms": round(m, 3), "p50_ms": round(xs[len(xs) // 2], 3),
            "p95_ms": round(xs[int(0.95 * (len(xs) - 1))], 3), "fps": round(1e3 / m, 1)}


def agreement(ref: list[np.ndarray], other: list[np.ndarray]) -> float:
    matched = total = 0
    for a, b in zip(ref, other):
        total += max(len(a), len(b))
        if len(a) and len(b):
            iou = iou_matrix(a, b)
            used = set()
            for i in np.argsort(-iou.max(1)):
                j = int(np.argmax(iou[i]))
                if iou[i, j] >= 0.5 and j not in used:
                    used.add(j); matched += 1
    return round(matched / max(total, 1), 4)


def run_ultralytics(det: UltralyticsPersonDetector, frames, warmup: int):
    for f in frames[:warmup]:
        det.detect(f)
    e2e, inf, boxes = [], [], []
    for f in frames:
        t = time.perf_counter()
        d = det.detect(f)
        e2e.append((time.perf_counter() - t) * 1e3)
        inf.append(det.last_speed.get("inference", float("nan")))
        boxes.append(d.boxes)
    return e2e, inf, boxes


def run_raw(det: OnnxPersonDetector, frames, warmup: int):
    for f in frames[:warmup]:
        det.detect(f)
    e2e, inf, boxes = [], [], []
    for f in frames:
        t0 = time.perf_counter()
        x, r, pad = det.preprocess(f)
        t1 = time.perf_counter()
        out = det.infer(x)
        t2 = time.perf_counter()
        d = det.postprocess(out, r, pad, f.shape[:2])
        e2e.append((time.perf_counter() - t0) * 1e3)
        inf.append((t2 - t1) * 1e3)
        boxes.append(d.boxes)
    return e2e, inf, boxes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="data/rgbd_dataset_freiburg3_walking_xyz")
    p.add_argument("--pt", default="weights/yolo11n.pt")
    p.add_argument("--onnx", default="weights/yolo11n.onnx")
    p.add_argument("--engine", default="weights/yolo11n_fp16.engine")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--cpu-n", type=int, default=100, help="frames for the (slow) CPU runs")
    p.add_argument("--out", default="results/benchmark.json")
    a = p.parse_args()

    import onnxruntime as ort
    import torch  # also preloads the CUDA/cuDNN libs used by onnxruntime-gpu

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    seq = TUMSequence(a.seq)
    frames = [seq[i].rgb for i in range(min(a.n, len(seq)))]
    cpu_frames = frames[: a.cpu_n]

    jobs: list[tuple[str, str, object]] = [
        ("PyTorch FP32 (ultralytics, CUDA)", "gpu",
         lambda f, w: run_ultralytics(UltralyticsPersonDetector(a.pt, device="0"), f, w)),
        ("PyTorch FP16 (ultralytics, CUDA)", "gpu",
         lambda f, w: run_ultralytics(UltralyticsPersonDetector(a.pt, device="0", half=True), f, w)),
        ("ONNX Runtime FP32 (CUDA EP)", "gpu",
         lambda f, w: run_raw(OnnxPersonDetector(a.onnx, providers=["CUDAExecutionProvider"]), f, w)),
    ]
    if Path(a.engine).exists():
        from rgbd_tracking.trt_backend import TensorRTPersonDetector
        jobs.append(("TensorRT FP16 engine", "gpu",
                     lambda f, w: run_raw(TensorRTPersonDetector(a.engine), f, w)))
    jobs += [
        ("PyTorch FP32 (ultralytics, CPU)", "cpu",
         lambda f, w: run_ultralytics(UltralyticsPersonDetector(a.pt, device="cpu"), f, w)),
        ("ONNX Runtime FP32 (CPU EP)", "cpu",
         lambda f, w: run_raw(OnnxPersonDetector(a.onnx, providers=["CPUExecutionProvider"]), f, w)),
    ]

    results, ref = [], None
    for name, dev, fn in jobs:
        fr = frames if dev == "gpu" else cpu_frames
        try:
            e2e, inf, boxes = fn(fr, a.warmup if dev == "gpu" else 10)
        except Exception as exc:
            print(f"{name}: FAILED {exc!r}")
            results.append({"backend": name, "error": repr(exc)})
            continue
        if ref is None:
            ref = boxes
        r = {"backend": name, "device": dev, "frames": len(fr), "end_to_end": stats(e2e),
             "inference": stats(inf), "agreement_vs_pytorch_fp32": agreement(ref[:len(boxes)], boxes)}
        results.append(r)
        print(f"{name:<36s} e2e {r['end_to_end']['mean_ms']:7.2f} ms ({r['end_to_end']['fps']:6.1f} FPS)"
              f" | inference {r['inference']['mean_ms']:6.2f} ms | agree {r['agreement_vs_pytorch_fp32']:.3f}")
    trt_ver = None
    try:
        import tensorrt
        trt_ver = tensorrt.__version__
    except ImportError:
        pass
    meta = {"gpu": gpu_name(), "cpu": cpu_name(), "python": platform.python_version(),
            "torch": torch.__version__, "onnxruntime": ort.__version__, "tensorrt": trt_ver,
            "model": Path(a.pt).name, "input": "1x3x480x640", "batch": 1,
            "loadavg_at_end": Path("/proc/loadavg").read_text().split()[:3]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
