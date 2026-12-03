#!/usr/bin/env python3
"""Run the full perception pipeline on a TUM RGB-D sequence and write a demo video.

Example:
    python scripts/run_demo.py --seq data/rgbd_dataset_freiburg3_walking_xyz \
        --weights weights/yolo11n.pt --tracker bytetrack --out demo/demo_raw.mp4
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rgbd_tracking.bev import BEVRenderer  # noqa: E402
from rgbd_tracking.dataset import TUMSequence  # noqa: E402
from rgbd_tracking.detector import OnnxPersonDetector, UltralyticsPersonDetector  # noqa: E402
from rgbd_tracking.follow import FollowController  # noqa: E402
from rgbd_tracking.pipeline import PerceptionPipeline  # noqa: E402
from rgbd_tracking.viz import compose, depth_colormap, draw_camera, info_panel  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="data/rgbd_dataset_freiburg3_walking_xyz")
    p.add_argument("--weights", default="weights/yolo11n.pt")
    p.add_argument("--backend", choices=["ultralytics", "onnx", "trt"], default="ultralytics",
                   help="onnx = torch-free onnxruntime detector, trt = TensorRT engine "
                        "(both force --tracker simple)")
    p.add_argument("--tracker", choices=["bytetrack", "simple"], default="bytetrack")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--policy", choices=["nearest", "largest"], default="nearest")
    p.add_argument("--camera-height", type=float, default=1.2,
                   help="assumed camera height above floor [m] for the BEV height band")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out", default="demo/demo_raw.mp4")
    p.add_argument("--fps", type=float, default=30.0, help="output video fps")
    p.add_argument("--log", default="demo/follow_log.csv")
    p.add_argument("--save-frames", type=int, nargs="*", default=[],
                   help="frame indices to also save as PNG next to the video")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    seq = TUMSequence(a.seq)
    if a.backend in ("onnx", "trt"):
        if a.backend == "trt":
            from rgbd_tracking.trt_backend import TensorRTPersonDetector
            detector = TensorRTPersonDetector(a.weights, conf=a.conf)
        else:
            detector = OnnxPersonDetector(a.weights, conf=a.conf)
        print(f"detector backend: {detector.provider}")
        a.tracker = "simple"
    else:
        detector = UltralyticsPersonDetector(a.weights, conf=a.conf)
    pipe = PerceptionPipeline(detector, seq.intrinsics, tracker=a.tracker,
                              follow=FollowController(policy=a.policy))
    bev = BEVRenderer(camera_height_m=a.camera_height, intrinsics=seq.intrinsics)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    log_f = open(a.log, "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["frame", "timestamp", "n_people", "target_id", "distance_m", "heading_deg",
                  "distance_error_m", "cmd_linear_x", "cmd_angular_z", "detect_track_ms",
                  "depth_3d_follow_ms", "track_ids"])
    stop = None if a.max_frames is None else a.start + a.max_frames
    t_hist: list[float] = []
    n = 0
    for fr in seq.frames(a.start, stop):
        t0 = time.perf_counter()
        res = pipe.process(fr.rgb, fr.depth_m, fr.index)
        t_hist.append(time.perf_counter() - t0)
        fps = len(t_hist[-30:]) / sum(t_hist[-30:])
        tid = res.command.target_id
        frame = compose(
            draw_camera(fr.rgb, res.people, tid),
            depth_colormap(fr.depth_m),
            bev.render(res.obstacle_points, res.people, tid),
            info_panel(800, 240, res.command, res.people, fps, fr.index, a.tracker),
        )
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
        writer.write(frame)
        if fr.index in a.save_frames:
            cv2.imwrite(str(out.parent / f"frame_{fr.index:04d}.png"), frame)
        c = res.command
        log.writerow([fr.index, f"{fr.timestamp:.6f}", len(res.people), tid if tid is not None else "",
                      f"{c.distance_m:.3f}", f"{c.heading_deg:.2f}", f"{c.distance_error_m:.3f}",
                      f"{c.linear_x:.3f}", f"{c.angular_z:.3f}",
                      f"{res.timings_ms['detect_track']:.2f}", f"{res.timings_ms['depth_3d_follow']:.2f}",
                      " ".join(str(p.track_id) for p in res.people)])
        if fr.index % 50 == 0:
            print(f"[{fr.index:4d}] people={len(res.people)} {c.as_text()} ({fps:.1f} FPS)")
        n += 1
    if writer is not None:
        writer.release()
    log_f.close()
    warm = t_hist[10:] or t_hist
    print(f"processed {n} frames, mean pipeline latency {1e3 * sum(warm) / len(warm):.1f} ms "
          f"({len(warm) / sum(warm):.1f} FPS, perception only, excl. rendering) -> {out}")


if __name__ == "__main__":
    main()
