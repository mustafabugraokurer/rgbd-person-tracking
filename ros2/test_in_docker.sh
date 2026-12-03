#!/usr/bin/env bash
# Smoke test of the ROS 2 node inside the official ros:humble-ros-base Docker image.
# Replays 150 TUM frames as ROS topics, runs person_tracker_node, records /persons/poses.
# Usage (from repo root, after scripts/download_tum.sh and scripts/export.py):
#   bash ros2/test_in_docker.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=rgbd-person-tracking:humble

docker build -t "$IMAGE" -f "$REPO/ros2/Dockerfile" "$REPO/ros2"

docker run --rm -v "$REPO":/ws -w /ws "$IMAGE" bash -c '
  source /opt/ros/humble/setup.bash
  python3 ros2/person_tracker_node.py > /tmp/node.log 2>&1 &
  NODE=$!
  timeout 40 ros2 topic echo /persons/poses geometry_msgs/msg/PoseArray > /tmp/poses.txt 2>&1 &
  ECHO=$!
  sleep 4
  python3 ros2/tum_rgbd_publisher.py --frames 150 --rate 10
  sleep 3
  kill $NODE $ECHO 2>/dev/null || true
  echo "===== node log ====="; cat /tmp/node.log
  echo "===== /persons/poses: messages received: $(grep -c "^header:" /tmp/poses.txt || true)"
  echo "===== first non-empty PoseArray ====="
  awk "/^header:/{n++} n>=1" /tmp/poses.txt | grep -m1 -A12 "^poses:$" || true
'
