#!/usr/bin/env python3
"""Bag-less test source: replays a TUM RGB-D sequence as RealSense-style ROS 2 topics.

Publishes rgb8 color, 16UC1 depth in millimetres (REP 118, like realsense2_camera with
align_depth) and CameraInfo, using the original dataset timestamps.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rgbd_tracking.dataset import TUMSequence  # noqa: E402


def to_time(t: float) -> Time:
    return Time(sec=int(t), nanosec=int((t - int(t)) * 1e9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="data/rgbd_dataset_freiburg3_walking_xyz")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--rate", type=float, default=15.0)
    a = ap.parse_args()

    rclpy.init()
    node = Node("tum_rgbd_publisher")
    pub_c = node.create_publisher(Image, "/camera/color/image_raw", 10)
    pub_d = node.create_publisher(Image, "/camera/aligned_depth_to_color/image_raw", 10)
    pub_i = node.create_publisher(CameraInfo, "/camera/color/camera_info", 10)
    seq = TUMSequence(a.seq)
    k = seq.intrinsics
    time.sleep(2.0)  # let subscribers connect
    for fr in seq.frames(0, a.frames):
        stamp = to_time(fr.timestamp)
        info = CameraInfo(width=k.width, height=k.height, distortion_model="plumb_bob")
        info.header.stamp, info.header.frame_id = stamp, "camera_color_optical_frame"
        info.k = [k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0]
        info.p = [k.fx, 0.0, k.cx, 0.0, 0.0, k.fy, k.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        rgb = np.ascontiguousarray(fr.rgb[:, :, ::-1])
        color = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8",
                      step=rgb.shape[1] * 3, data=rgb.tobytes())
        depth_mm = np.round(fr.depth_m * 1000.0).astype(np.uint16)
        depth = Image(height=depth_mm.shape[0], width=depth_mm.shape[1], encoding="16UC1",
                      step=depth_mm.shape[1] * 2, data=depth_mm.tobytes())
        for m in (color, depth):
            m.header.stamp, m.header.frame_id = stamp, "camera_color_optical_frame"
        pub_i.publish(info)
        pub_d.publish(depth)
        pub_c.publish(color)
        time.sleep(1.0 / a.rate)
    node.get_logger().info(f"published {a.frames} frames")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
