# RGB-D Person Detection, Tracking & 3D Localization for an Indoor Mobile Robot

Perception stack for a small indoor robot with a front RGB-D camera: detect people, keep a
stable ID per person, localize each one in 3D (meters, camera frame), build a mini top-down
obstacle map from depth, and produce the set-points a **person-following** controller needs.
Runs end-to-end on real RGB-D data (TUM RGB-D `freiburg3_walking_xyz`) and has an edge path
(ONNX → TensorRT FP16) plus a ROS 2 node.

![demo](demo/demo.gif)

*Left: camera view with track ID + distance. Right: bird's-eye view: robot (green) at the origin,
depth obstacles (gray cells, height-band filtered), persons as colored dots with trails, the follow
target linked in yellow. Bottom: aligned depth and the controller output. Full video:
[`demo/demo.mp4`](demo/demo.mp4) (H.264, 27.6 s, every associated frame of the sequence).*

## Pipeline

```mermaid
flowchart LR
    A[RGB 640x480] --> B[YOLO11n<br/>person only]
    B --> C{Tracker}
    C -->|ByteTrack| D[Tracks + IDs]
    C -->|own SORT: Kalman + Hungarian| D
    E[Aligned depth] --> F[Robust box depth<br/>shrunken box, foreground median]
    D --> F
    F --> G[Back-projection<br/>pinhole K → X,Y,Z m]
    G --> H[Per-track smoothing<br/>EMA + outlier gate]
    E --> I[Point cloud stride 4<br/>minus person pixels]
    I --> J[Height band → floor grid<br/>mini costmap]
    H --> K[Follow controller<br/>target select + hysteresis]
    K --> L[heading, distance error,<br/>v / ω set-point]
    H --> M[BEV + overlays / ROS topics]
    J --> M
```

| Module | File | What it does |
|---|---|---|
| Dataset | `src/rgbd_tracking/dataset.py` | TUM `rgb.txt`/`depth.txt` parsing, nearest-timestamp association (≤ 20 ms), depth/5000 → m |
| Camera | `camera.py` | Intrinsics, back-projection / projection, depth → point cloud |
| Detector | `detector.py` | Ultralytics YOLO (+ ByteTrack via `model.track`); torch-free `OnnxPersonDetector` (onnxruntime + numpy decode + NMS) |
| TensorRT | `trt_backend.py` | Engine builder (TRT 10 FP16 flag / TRT 11 strongly-typed FP16 ONNX) and a minimal TRT runtime |
| Tracker | `tracker.py` | Own SORT-style tracker: 8-state constant-velocity Kalman, IoU + Hungarian (scipy), max_age / min_hits |
| Depth | `depth.py` | Robust person depth: central shrunken box, ignore holes (0), 25th-percentile seed + median within ±0.4 m |
| Localization | `localization.py` | Box → 3D (X right, Y down, Z forward), per-ID EMA with jump gating |
| BEV | `bev.py` | Top-down view, obstacle grid (5 cm cells) from a height band above the floor, trails |
| Follow | `follow.py` | Target = nearest (or largest box); keeps target while visible, waits 15 frames on loss; P-controller → `v`, `ω` |
| Pipeline | `pipeline.py` | Framework-agnostic core shared by the offline demo and the ROS 2 node |

## Quick start

```bash
# 1) environment (Python 3.10–3.12; install the CUDA torch build matching your driver first)
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt

# 2) data (~530 MB, not committed) + weights
bash scripts/download_tum.sh
mkdir -p weights && curl -L -o weights/yolo11n.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

# 3) run the full pipeline -> demo/demo_raw.mp4 + demo/follow_log.csv (per-frame controller output)
python scripts/run_demo.py --tracker bytetrack            # or --tracker simple (own tracker)
python scripts/run_demo.py --backend trt --weights weights/yolo11n_fp16.engine  # after step 4
bash scripts/make_media.sh demo/demo_raw.mp4              # -> demo/demo.mp4 (H.264) + demo/demo.gif

# 4) edge export + benchmark
python scripts/export.py          # ONNX 1x3x480x640 (+ TensorRT FP16 engine if tensorrt is installed)
python scripts/benchmark.py       # -> results/benchmark.json

# 5) tests
python -m pytest -q
```

## Results (real measurements)

**Hardware:** laptop, NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB, driver 595.99), Intel Core
i7-11800H. Software: Python 3.12.3, torch 2.7.1+cu128, onnxruntime-gpu 1.22.0, TensorRT 11.5.0.63.
Model: YOLO11n (COCO-pretrained, person class only), batch 1, input 1×3×480×640, real TUM frames
(300 frames on GPU, 100 on CPU, after warm-up). Source: `results/benchmark.json`.

| Backend | e2e mean [ms] | e2e p95 [ms] | FPS (e2e) | forward only [ms] | box agreement vs PyTorch FP32 |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 (CUDA) | 5.15 | 5.85 | 194.3 | 3.92 | 1.000 |
| PyTorch FP16 (CUDA) | 5.32 | 6.12 | 187.8 | 4.08 | 1.000 |
| ONNX Runtime FP32 (CUDA EP) | 5.39 | 5.70 | 185.5 | 4.68 | 1.000 |
| **TensorRT FP16 engine** | **3.15** | **3.51** | **317.2** | **2.39** | 1.000 |
| PyTorch FP32 (CPU) | 24.68 | 28.01 | 40.5 | 23.31 | 1.000 |
| ONNX Runtime FP32 (CPU EP) | 31.48 | 33.39 | 31.8 | 30.21 | 1.000 |

*e2e = preprocess + forward + decode/NMS. Agreement = share of person boxes matched (IoU ≥ 0.5)
to the PyTorch FP32 boxes on the same frames; FP16/ONNX conversion did not change detections here.*

**Full perception pipeline** (detect + track + depth + 3D + obstacle cloud + follow logic, no
rendering), all 827 frames of the sequence, same laptop:

| Configuration | mean latency | FPS |
|---|---:|---:|
| PyTorch + ByteTrack | 8.2 ms | 121 |
| PyTorch + own SORT tracker | 8.3 ms | 121 |
| ONNX Runtime CUDA (torch-free) + own tracker | 8.1 ms | 124 |
| TensorRT FP16 + own tracker | 6.3 ms | 158 |

Observations on the sequence (no person ground truth exists in TUM, so these are sanity checks,
not MOT metrics): person tracked in 689/827 frames; target distance range 0.97–4.64 m, median
1.70 m (plausible for this scene); ByteTrack produced 9 unique IDs, the own tracker 10 (people
leave and re-enter the view, so some new IDs are expected; no re-ID model is used).

**ROS 2:** `ros2/test_in_docker.sh` ran the node inside the official `ros:humble-ros-base`
image (onnxruntime **CPU**), fed by a bag-less publisher replaying 150 TUM frames as
RealSense-style topics (rgb8 + 16UC1 mm + CameraInfo): **139 `PoseArray` messages received,
node at ~20–26 FPS on CPU**, positions consistent with the offline run. Log: `results/ros2_docker_test.log`.

## Design notes (interview talking points)

- **Depth robustness:** depth holes are 0 → dropped; the box is shrunk to the torso (borders are
  background); a low-percentile seed + band median rejects background leaking through arms/legs
  (unit test with 45 % background pixels still returns the person depth).
- **Two trackers:** ByteTrack (two-stage association incl. low-score boxes) for quality; own
  SORT implementation to show the Kalman/Hungarian internals and to run torch-free on the edge.
- **3D smoothing:** per-ID EMA with an outlier gate (> 0.7 m jumps get a small weight) — a single
  bad depth frame cannot teleport a person.
- **Follow logic:** hysteresis on the target ID (don't jump to a closer passer-by), a hold window
  when the target is briefly occluded, then re-selection. `/follow/cmd_vel_suggestion` is a
  set-point only; on a self-balancing robot the balance controller owns the motors.
- **Obstacle map:** person pixels are removed from the cloud so people are dynamic objects
  (tracked), the rest goes into a 5 cm floor grid → the same idea as a Nav2 obstacle layer.
- **Edge:** the ROS node needs only numpy + OpenCV + onnxruntime (or TensorRT) — no torch on the
  robot. TensorRT 11 removed the FP16 builder flag (strongly typed networks), so the graph is
  converted to FP16 ONNX first; on TensorRT 10 (JetPack 6) the classic FP16 flag path is used.

## Limitations (honest)

- **Not tested on a Jetson or on real robot hardware.** Jetson commands (`trtexec --fp16`,
  INT8 calibration) are documented in `scripts/export.py` but **untested**. TensorRT numbers above
  are from the laptop RTX 3050 Ti, not a Jetson.
- ROS 2 node tested only in Docker (CPU onnxruntime) with replayed TUM frames — not with a live
  RealSense, not with RViz, not on a GPU inside the container. `vision_msgs` path is optional and
  was not exercised (package not installed in the test image).
- BEV assumes a level camera at a fixed height (`--camera-height`, default 1.2 m, guessed for this
  handheld sequence); TUM `walking_xyz` is a moving handheld camera, so the BEV is in the camera
  frame, not a world map (no SLAM/odometry here).
- Pretrained COCO YOLO11n, no fine-tuning; no re-ID, so IDs change after long occlusions.
- Ultralytics/YOLO11 weights are AGPL-3.0 — relevant for commercial deployment.

## Roadmap → the robot

1. **SLAM:** RTAB-Map (RGB-D visual SLAM, ROS 2) for map + odometry; transform person positions
   into the `map` frame (tf2) so trajectories are world-consistent while the robot moves.
2. **Nav2:** publish obstacle points as `PointCloud2` for the costmap obstacle/voxel layer; mark
   persons in a dedicated layer with inflation (social navigation); follow mode as a Nav2
   dynamic goal (`FollowPoint` behavior tree).
3. **Jetson:** build the engine on-device, INT8 PTQ with a calibration set from the robot camera,
   compare mAP/latency FP16 vs INT8; zero-copy camera input, run perception at camera rate.
4. **Robustness:** re-ID embeddings (BoT-SORT / OSNet) for long occlusions, segmentation masks
   for exact person depth, floor-plane RANSAC instead of a fixed camera height.
5. **360° perception:** multiple RGB-D cameras or a fisheye/360 camera → fuse detections in the
   robot base frame.

## Repository layout

```
src/rgbd_tracking/   core package (camera, dataset, depth, detector, tracker, localization,
                     bev, follow, viz, pipeline, trt_backend)
scripts/             download_tum.sh, run_demo.py, export.py, benchmark.py, make_media.sh
ros2/                person_tracker_node.py, tum_rgbd_publisher.py, Dockerfile, test_in_docker.sh
tests/               pytest unit tests
demo/                demo.mp4, demo.gif, sample frames, per-frame controller logs (CSV)
results/             benchmark.json, ros2_docker_test.log
```

Dataset: J. Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012
(CC BY 4.0). Downloaded by `scripts/download_tum.sh`, not included in the repository.

---

## Türkçe özet

Ön RGB-D kameralı iç mekân robotu için algı katmanı: YOLO11n ile kişi tespiti, ByteTrack ve
kendi yazdığım Kalman + Macar algoritması tabanlı takipçi ile kalıcı ID, hizalı derinlikten
gürbüz (delik ve arka plan sızıntısına dayanıklı) mesafe, pinhole modeliyle 3B konum (metre),
derinlikten kuş bakışı engel haritası ve kişi takip (person-following) için yön açısı / mesafe
hatası / hız set-noktası. TUM RGB-D gerçek verisinde uçtan uca çalışır.

- **Ölçülen hız (RTX 3050 Ti Laptop):** dedektör PyTorch FP32 5.15 ms (194 FPS), ONNX Runtime
  CUDA 5.39 ms, **TensorRT FP16 3.15 ms (317 FPS)**; tüm algı hattı 6.3–8.3 ms (121–158 FPS).
- **ROS 2:** `rclpy` düğümü Docker içinde (`ros:humble`) tekrar oynatılan verilerle test edildi
  (150 karede 139 `PoseArray`). Gerçek kamera / robot / Jetson üzerinde **henüz test edilmedi**.
- **Yol haritası:** RTAB-Map ile SLAM, Nav2 costmap entegrasyonu, Jetson'da INT8, 360° algı.

## License

MIT © 2026 Mustafa Buğra OKURER
