#!/usr/bin/env python3
"""Export the YOLO detector for edge deployment.

ONNX is always exported (ultralytics exporter, opset 17, static 1x3x480x640 by default, i.e.
the native 4:3 camera aspect, so no compute is wasted on letterbox padding). If the
``tensorrt`` Python package is importable, a TensorRT FP16 engine is also built from that ONNX
with our own builder (``rgbd_tracking.trt_backend.build_engine``).

    python scripts/export.py --weights weights/yolo11n.pt            # ONNX (+ TRT if available)
    python scripts/export.py --weights weights/yolo11n.pt --no-trt   # ONNX only

On a Jetson the engine MUST be built on the device itself (engines are not portable across
GPUs / TensorRT versions). Commands for JetPack 6 (TensorRT 10.x) -- NOT tested by me on a Jetson:

    python scripts/export.py --weights yolo11n.pt                 # same script, FP16 flag path
    /usr/src/tensorrt/bin/trtexec --onnx=yolo11n.onnx --saveEngine=yolo11n_fp16.engine --fp16
    yolo export model=yolo11n.pt format=engine half=True device=0
    # INT8 needs a calibration set (~500 frames from the robot's own camera):
    yolo export model=yolo11n.pt format=engine int8=True data=calib.yaml device=0
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="weights/yolo11n.pt")
    p.add_argument("--imgsz", type=int, nargs="+", default=[480, 640], help="H W (or one value)")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-trt", action="store_true")
    a = p.parse_args()

    from ultralytics import YOLO

    onnx_path = Path(YOLO(a.weights).export(format="onnx", imgsz=a.imgsz if len(a.imgsz) > 1 else a.imgsz[0], opset=a.opset,
                                            simplify=True, dynamic=False))
    print(f"[export] ONNX -> {onnx_path}")
    if a.no_trt:
        return
    if importlib.util.find_spec("tensorrt") is None:
        print("[export] tensorrt not installed -> skipping engine build (see docstring for Jetson).")
        return
    import tensorrt as trt

    from rgbd_tracking.trt_backend import build_engine

    engine = build_engine(onnx_path, onnx_path.with_name(onnx_path.stem + "_fp16.engine"), fp16=True)
    print(f"[export] TensorRT {trt.__version__} FP16 engine -> {engine}")


if __name__ == "__main__":
    main()
