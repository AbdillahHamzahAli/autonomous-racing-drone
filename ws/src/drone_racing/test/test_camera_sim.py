from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from drone_racing.camera_sim import EXPOSURE, Lens, add_noise, rotation_rate, source_view
from drone_racing.capture_dataset import Capture, gate_mask
from drone_racing.gate_pose import load_camera
from drone_racing.geometry import yaw_matrix
from drone_racing.track import Gate

CONFIG = Path(__file__).parents[1] / 'config'
CAMERA, WIDE = load_camera(CONFIG / 'camera.yaml'), load_camera(CONFIG / 'camera_wide.yaml')
LENS = Lens(CAMERA)


def pinhole_dot(point):
    """Gambar Gazebo tiruan: satu titik putih di arah `point` (frame optik)."""
    width, height, focal = source_view(CAMERA)
    image = np.zeros((height, width, 3), np.uint8)
    x, y = focal * point[0] / point[2] + width / 2 - 0.5, focal * point[1] / point[2] + height / 2 - 0.5
    cv2.circle(image, (round(x * 16), round(y * 16)), 6 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
    return image


def centroid(image):
    v, u = np.mgrid[:image.shape[0], :image.shape[1]] + 0.5
    weight = image[..., 0].astype(float)
    return np.array([(u * weight).sum(), (v * weight).sum()]) / weight.sum()


@pytest.mark.parametrize('point', [(0, 0, 5), (3, -1, 5), (-5, 2, 4), (4, 3, 4)])
def test_image_matches_projection(point):
    """Label, posisi gate, dan OpenVINS memakai rumus proyeksi, jadi gambarnya harus cocok."""
    expected = CAMERA.project([point], np.zeros(3), np.eye(3))[0]
    assert np.allclose(centroid(LENS.view(pinhole_dot(point))), expected, atol=0.3)


def test_rays_invert_projection():
    pixels = np.array([[1.0, 2], [320, 240], [600, 30], [100, 470]])
    assert np.allclose(CAMERA.project(CAMERA.rays(pixels) * 7, np.zeros(3), np.eye(3)), pixels)


def test_whole_image_is_covered():
    width, height, _ = source_view(CAMERA)
    x, y = LENS.map
    assert x.min() >= -0.5 and y.min() >= -0.5 and x.max() <= width - 0.5 and y.max() <= height - 0.5


def test_blur_follows_rotation_and_stays_centered():
    dot = pinhole_dot((0, 0, 5))
    sharp, blurred = LENS.view(dot), LENS.view(dot, (0, 6.0, 0), EXPOSURE)    # menoleh: titik bergeser mendatar
    spread = [np.ptp(np.nonzero(image[..., 0] > 20), axis=1) for image in (sharp, blurred)]
    assert spread[1][1] >= spread[0][1] + 5 and abs(spread[1][0] - spread[0][0]) <= 1
    assert np.allclose(centroid(blurred), centroid(sharp), atol=0.3)


def test_noise_grows_with_brightness():
    dark, bright = (add_noise(np.full((200, 200, 3), level, np.uint8)).astype(float) for level in (30, 200))
    assert abs(dark.mean() - 30) < 0.2 and 1.5 < dark.std() < bright.std() < 8


def test_rotation_rate():
    assert np.allclose(rotation_rate(yaw_matrix(0.3), yaw_matrix(0.33), 0.01), [0, 0, 3.0], atol=1e-2)


def test_wide_lens_sees_behind_the_image_plane():
    """Pojok gambar 155 derajat melihat lebih dari 90 derajat dari sumbu kamera."""
    pixels = np.array([[1.0, 2], [320, 240], [639, 479], [100, 470]])
    directions = WIDE.directions(pixels)
    assert WIDE.wide and not CAMERA.wide and directions[0, 2] < 0
    assert np.allclose(WIDE.pixels(directions * 7), pixels)


def test_wide_blur_follows_rotation():
    dot = np.zeros((WIDE.height, WIDE.width, 3), np.uint8)
    cv2.circle(dot, (320, 240), 4, (255, 255, 255), -1)
    blurred = Lens(WIDE).view(dot, (0, 12.0, 0), EXPOSURE)      # menoleh: 0.06 rad = 14 piksel mendatar
    rows, columns = np.nonzero(blurred[..., 0] > 10)
    assert np.ptp(columns) >= 18 and np.ptp(rows) <= 9


@pytest.mark.parametrize('camera', [CAMERA, WIDE])
def test_mask_covers_the_frame_but_not_the_opening(camera):
    gate = Gate([3.0, 0.4, 0.2], 0.3)
    rotation = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    lens = Lens(camera)
    mask = gate_mask([gate], lens.directions.astype(np.float32), np.zeros(3), rotation)

    def at(size):
        return [bool(mask[int(v), int(u)]) for u, v in camera.project(gate.corners(size), np.zeros(3), rotation)]
    assert at(1.35) == [False] * 4 and at(2.1) == [True] * 4 and at(3.0) == [False] * 4


@pytest.mark.parametrize('stamp, expected', [(2.06, False), (0.10, False), (0.14, True)])
def test_dataset_rejects_images_from_before_the_move_and_from_the_previous_world(stamp, expected):
    """Kasus nyata: gambar world sebelumnya (2.06 s) dipakai untuk puluhan label di world baru."""
    capture = SimpleNamespace(sim_time=0.144, stamp=lambda: stamp)
    assert Capture.fresh(capture, moved_at=0.096) == expected
