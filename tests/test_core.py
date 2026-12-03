import numpy as np
import pytest

from rgbd_tracking.camera import Intrinsics, backproject, depth_to_points, project
from rgbd_tracking.dataset import associate
from rgbd_tracking.depth import box_depth, robust_depth
from rgbd_tracking.detector import Detections
from rgbd_tracking.follow import FollowController
from rgbd_tracking.localization import Person3D
from rgbd_tracking.tracker import SimpleTracker, iou_matrix

K = Intrinsics.tum_fr3()


def test_principal_point_backprojects_onto_optical_axis():
    p = backproject(K.cx, K.cy, 2.0, K)
    np.testing.assert_allclose(p, [0.0, 0.0, 2.0], atol=1e-12)


def test_backproject_project_roundtrip():
    for u, v, z in [(10, 20, 0.5), (600, 450, 3.7), (320.1, 100, 1.2)]:
        p = backproject(u, v, z, K)
        uu, vv = project(p, K)
        assert uu == pytest.approx(u) and vv == pytest.approx(v)


def test_backproject_known_value():
    # 100 px right of the principal point at 2 m -> X = 100 * 2 / fx
    p = backproject(K.cx + 100, K.cy, 2.0, K)
    assert p[0] == pytest.approx(100 * 2.0 / K.fx)


def test_depth_to_points_drops_invalid():
    d = np.zeros((480, 640), np.float32)
    d[200:220, 300:320] = 2.0
    pts = depth_to_points(d, K, stride=1)
    assert pts.shape == (400, 3)
    assert np.all(pts[:, 2] == 2.0)


def test_robust_depth_ignores_zeros():
    patch = np.zeros((40, 40), np.float32)
    patch[::2] = 2.5  # half of the pixels are holes (0 = invalid)
    assert robust_depth(patch, method="median") == pytest.approx(2.5)
    assert robust_depth(patch, method="foreground") == pytest.approx(2.5)


def test_robust_depth_foreground_resists_background_leak():
    rng = np.random.default_rng(0)
    person = rng.normal(1.8, 0.03, 600)
    background = rng.normal(4.5, 0.05, 500)  # 45% background inside the box
    vals = np.concatenate([person, background, np.zeros(300)])
    assert robust_depth(vals, method="foreground") == pytest.approx(1.8, abs=0.05)


def test_robust_depth_none_when_no_valid_pixels():
    assert robust_depth(np.zeros((30, 30))) is None


def test_box_depth_on_synthetic_person():
    d = np.full((480, 640), 5.0, np.float32)
    d[100:400, 250:350] = 2.0           # person
    d[150:160, 280:320] = 0.0           # holes
    assert box_depth(d, np.array([240, 90, 360, 410])) == pytest.approx(2.0)


def test_associate_nearest_within_tolerance():
    rgb = [(1.00, "a"), (1.033, "b"), (2.0, "c")]
    depth = [(1.005, "da"), (1.040, "db"), (2.5, "dc")]
    pairs = associate(rgb, depth, max_dt=0.02)
    assert [(r, d) for _, r, d in pairs] == [("a", "da"), ("b", "db")]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


def _dets(boxes):
    b = np.array(boxes, np.float32).reshape(-1, 4)
    return Detections(b, np.full(len(b), 0.9, np.float32))


def test_tracker_ids_persist_and_survive_short_occlusion():
    trk = SimpleTracker(min_hits=1, max_age=5)
    ids_a, ids_b = set(), set()
    for t in range(30):
        boxes = [[100 + 3 * t, 100, 160 + 3 * t, 300], [400 - 2 * t, 120, 460 - 2 * t, 320]]
        if 10 <= t < 13:
            boxes = boxes[:1]  # second person occluded for 3 frames
        out = trk.update(_dets(boxes))
        for box, tid in zip(out.boxes, out.ids):
            (ids_a if box[0] < 280 else ids_b).add(int(tid))
    assert len(ids_a) == 1 and len(ids_b) == 1 and ids_a != ids_b


def test_tracker_new_id_after_max_age():
    trk = SimpleTracker(min_hits=1, max_age=2)
    first = trk.update(_dets([[0, 0, 50, 100]])).ids[0]
    for _ in range(5):
        trk.update(_dets([]))
    second = trk.update(_dets([[0, 0, 50, 100]])).ids[0]
    assert first != second


def _person(tid, x, z):
    return Person3D(tid, np.array([0, 0, 10, 10], float), 0.9, np.array([x, 0, z]), np.array([x, 0, z]))


def test_follow_keeps_target_and_signs():
    fc = FollowController(desired_distance_m=1.0)
    cmd = fc.update([_person(1, 0.5, 2.0), _person(2, 0.0, 3.0)])
    assert cmd.target_id == 1                     # nearest
    assert cmd.heading_deg > 0 and cmd.angular_z < 0  # right of axis -> turn right (ROS: -z)
    assert cmd.distance_error_m > 0 and cmd.linear_x > 0
    cmd = fc.update([_person(1, 0.5, 4.0), _person(2, 0.0, 1.5)])
    assert cmd.target_id == 1                     # hysteresis: does not switch


def test_letterbox_identity_and_padding():
    from rgbd_tracking.detector import letterbox

    img = np.zeros((480, 640, 3), np.uint8)
    out, r, pad = letterbox(img, (480, 640))
    assert out.shape == (480, 640, 3) and r == 1.0 and pad == (0, 0)
    out, r, pad = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3) and r == 1.0 and pad == (0, 80)
