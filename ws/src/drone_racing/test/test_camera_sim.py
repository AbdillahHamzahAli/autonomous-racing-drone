import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from drone_racing.camera_sim import EXPOSURE, Lens, add_noise, rotation_rate, source_view
from drone_racing.capture_dataset import Capture
from drone_racing.gate_pose import load_camera
from drone_racing.geometry import yaw_matrix

PROJECT = Path(__file__).resolve().parents[4]
CAMERA = load_camera(Path(__file__).parents[1] / 'config' / 'camera.yaml')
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


def test_dataset_camera_matches_lens():
    camera = ET.parse(PROJECT / 'sim/models/capture_camera/model.sdf').getroot().find('.//camera')
    width, height, focal = source_view(CAMERA)
    assert (int(camera.findtext('image/width')), int(camera.findtext('image/height'))) == (width, height)
    assert float(camera.findtext('horizontal_fov')) == pytest.approx(2 * math.atan(width / 2 / focal), abs=1e-4)


@pytest.mark.parametrize('stamp, expected', [(2.06, False), (0.10, False), (0.14, True)])
def test_dataset_rejects_images_from_before_the_move_and_from_the_previous_world(stamp, expected):
    """Kasus nyata: gambar world sebelumnya (2.06 s) dipakai untuk puluhan label di world baru."""
    capture = SimpleNamespace(sim_time=0.144, stamp=lambda: stamp)
    assert Capture.fresh(capture, moved_at=0.096) == expected
