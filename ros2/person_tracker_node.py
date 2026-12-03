#!/usr/bin/env python3
"""ROS 2 (Humble) node: RGB-D person detection + tracking + 3D localization.

Subscribes (RealSense-style topic names, configurable via parameters):
    /camera/color/image_raw                     sensor_msgs/Image (rgb8 | bgr8)
    /camera/aligned_depth_to_color/image_raw    sensor_msgs/Image (16UC1 [mm] | 32FC1 [m])
    /camera/color/camera_info                   sensor_msgs/CameraInfo

Publishes:
    /persons/poses          geometry_msgs/PoseArray       person positions, camera optical frame
    /persons/markers        visualization_msgs/MarkerArray  spheres + "ID d=..m" labels for RViz
    /persons/detections_3d  vision_msgs/Detection3DArray  only if vision_msgs is installed
    /follow/target          geometry_msgs/PointStamped    current follow target
    /follow/cmd_vel_suggestion  geometry_msgs/Twist       P-controller set-point (NOT /cmd_vel:
                                                           the balance controller decides)

Torch-free on purpose: uses ``OnnxPersonDetector`` (onnxruntime) + our SORT-style tracker so
it can run on a Jetson with only onnxruntime-gpu / TensorRT installed. No cv_bridge dependency.
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped, Pose, PoseArray, Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from visualization_msgs.msg import Marker, MarkerArray

# make the core package importable when running from a source checkout
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rgbd_tracking.camera import Intrinsics  # noqa: E402
from rgbd_tracking.detector import OnnxPersonDetector  # noqa: E402
from rgbd_tracking.follow import FollowController  # noqa: E402
from rgbd_tracking.pipeline import PerceptionPipeline  # noqa: E402

try:  # optional dependency
    from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
    HAS_VISION_MSGS = True
except ImportError:
    HAS_VISION_MSGS = False


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def image_to_numpy(msg: Image) -> np.ndarray:
    """Minimal sensor_msgs/Image -> numpy conversion (replaces cv_bridge)."""
    if msg.encoding in ("rgb8", "bgr8"):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        return img[:, :, ::-1].copy() if msg.encoding == "rgb8" else img.copy()  # -> BGR
    if msg.encoding in ("16UC1", "mono16"):
        d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return d.astype(np.float32) / 1000.0  # mm -> m (REP 118)
    if msg.encoding == "32FC1":
        d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        return np.nan_to_num(d.copy(), nan=0.0)
    raise ValueError(f"unsupported encoding {msg.encoding}")


class PersonTrackerNode(Node):
    def __init__(self) -> None:
        super().__init__("person_tracker")
        default_onnx = str(Path(__file__).resolve().parents[1] / "weights" / "yolo11n.onnx")
        self.declare_parameter("onnx_path", os.environ.get("PERSON_ONNX", default_onnx))
        self.declare_parameter("conf", 0.4)
        self.declare_parameter("color_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("info_topic", "/camera/color/camera_info")
        self.declare_parameter("max_sync_dt", 0.05)
        self.declare_parameter("follow_policy", "nearest")
        self.declare_parameter("desired_distance", 1.2)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731

        self.detector = OnnxPersonDetector(gp("onnx_path"), conf=float(gp("conf")))
        self.get_logger().info(f"detector: {gp('onnx_path')} on {self.detector.provider}")
        self.follow = FollowController(policy=gp("follow_policy"),
                                       desired_distance_m=float(gp("desired_distance")))
        self.pipeline: PerceptionPipeline | None = None  # created once CameraInfo arrives
        self.max_sync_dt = float(gp("max_sync_dt"))
        self.depth_buf: deque[Image] = deque(maxlen=15)
        self.frame_idx = 0
        self.t_proc: deque[float] = deque(maxlen=30)

        self.create_subscription(CameraInfo, gp("info_topic"), self.on_info, 10)
        self.create_subscription(Image, gp("depth_topic"), self.depth_buf.append, qos_profile_sensor_data)
        self.create_subscription(Image, gp("color_topic"), self.on_color, qos_profile_sensor_data)
        self.pub_poses = self.create_publisher(PoseArray, "/persons/poses", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/persons/markers", 10)
        self.pub_target = self.create_publisher(PointStamped, "/follow/target", 10)
        self.pub_twist = self.create_publisher(Twist, "/follow/cmd_vel_suggestion", 10)
        self.pub_det3d = (self.create_publisher(Detection3DArray, "/persons/detections_3d", 10)
                          if HAS_VISION_MSGS else None)

    def on_info(self, msg: CameraInfo) -> None:
        if self.pipeline is not None:
            return
        k = Intrinsics(msg.k[0], msg.k[4], msg.k[2], msg.k[5], msg.width, msg.height)
        self.pipeline = PerceptionPipeline(self.detector, k, tracker="simple", follow=self.follow)
        self.get_logger().info(f"camera intrinsics received: {k}")

    def _match_depth(self, t: float) -> Image | None:
        best = min(self.depth_buf, key=lambda m: abs(stamp_to_sec(m.header.stamp) - t), default=None)
        if best is None or abs(stamp_to_sec(best.header.stamp) - t) > self.max_sync_dt:
            return None
        return best

    def on_color(self, msg: Image) -> None:
        if self.pipeline is None:
            return
        depth_msg = self._match_depth(stamp_to_sec(msg.header.stamp))
        if depth_msg is None:
            return
        t0 = time.perf_counter()
        res = self.pipeline.process(image_to_numpy(msg), image_to_numpy(depth_msg), self.frame_idx)
        self.frame_idx += 1
        self.t_proc.append(time.perf_counter() - t0)
        self.publish(msg.header, res)
        if self.frame_idx % 30 == 0:
            fps = len(self.t_proc) / sum(self.t_proc)
            self.get_logger().info(f"{len(res.people)} persons | {res.command.as_text()} | {fps:.1f} FPS")

    def publish(self, header, res) -> None:
        poses = PoseArray(header=header)
        markers = MarkerArray()
        markers.markers.append(Marker(header=header, action=Marker.DELETEALL))
        for p in res.people:
            x, y, z = (float(v) for v in p.position)
            pose = Pose()
            pose.position = Point(x=x, y=y, z=z)
            pose.orientation.w = 1.0
            poses.poses.append(pose)
            sphere = Marker(header=header, ns="person", id=p.track_id, type=Marker.SPHERE, pose=pose)
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.3
            sphere.color.r, sphere.color.g, sphere.color.a = 0.1, 0.9, 0.9
            text = Marker(header=header, ns="label", id=p.track_id, type=Marker.TEXT_VIEW_FACING)
            text.pose.position = Point(x=x, y=y - 0.4, z=z)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.2
            text.color.r = text.color.g = text.color.b = text.color.a = 1.0
            text.text = f"ID{p.track_id} {p.distance:.2f}m"
            markers.markers += [sphere, text]
        self.pub_poses.publish(poses)
        self.pub_markers.publish(markers)
        if self.pub_det3d is not None:
            arr = Detection3DArray(header=header)
            for p, pose in zip(res.people, poses.poses):
                d = Detection3D(header=header)
                d.id = str(p.track_id)
                d.bbox.center = pose
                d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = 0.5, 1.7, 0.5
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id, hyp.hypothesis.score = "person", float(p.score)
                hyp.pose.pose = pose
                d.results.append(hyp)
                arr.detections.append(d)
            self.pub_det3d.publish(arr)
        cmd = res.command
        tgt = next((p for p in res.people if p.track_id == cmd.target_id), None)
        if tgt is not None:
            pt = PointStamped(header=header)
            pt.point = Point(x=float(tgt.position[0]), y=float(tgt.position[1]), z=float(tgt.position[2]))
            self.pub_target.publish(pt)
        tw = Twist()
        tw.linear.x, tw.angular.z = cmd.linear_x, cmd.angular_z
        self.pub_twist.publish(tw)


def main() -> None:
    rclpy.init()
    node = PersonTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
