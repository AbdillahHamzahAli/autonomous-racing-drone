from pathlib import Path

import numpy as np
import pytest

from drone_racing.capture_dataset import gate_mask
from drone_racing.corner_finder import COLORS, draw_corners
from drone_racing.gate_pose import load_camera
from drone_racing.quadgate import aim, corner_points, find_corners, visible_gates
from drone_racing.track import Gate

CAMERA = load_camera(Path(__file__).parents[1] / 'config' / 'camera_wide.yaml')
GATE = Gate([6.0, 0.5, 1.5], 0.2)
FAR = Gate([12.0, -2.0, 1.5], -0.3)


def corners_seen_from(position, believed, gates):
    """Sudut yang ditemukan di topeng sempurna, padahal drone mengira ada di `believed`; dan letak sebenarnya."""
    view = aim(gates, CAMERA, np.array(believed, float))
    mask = gate_mask(gates, view.directions(), np.array(position, float), view.rotation).astype(np.uint8) * 255
    priors = np.stack([view.project(corner_points(g, np.array(believed, float)), believed) for g in gates])
    exact = np.stack([view.project(corner_points(g, np.array(position, float)), position) for g in gates])
    return find_corners(mask, priors), exact


@pytest.mark.parametrize('position', [(0, 0, 1.5), (3, 0.4, 1.7), (1, 3, 1.0), (11, 1, 1.6)])
def test_corners_are_exact_despite_a_wrong_position(position):
    found, exact = corners_seen_from(position, np.add(position, [0.2, -0.2, 0.1]), [GATE])
    seen = np.isfinite(found[..., 0])
    assert seen.sum() >= 7
    error = np.linalg.norm(found - exact, axis=-1)[seen]
    assert np.median(error) < 0.6 and error.max() < 2.0


def test_two_gates_are_not_mixed_up():
    found, exact = corners_seen_from((0, 0, 1.5), (0.1, 0.1, 1.45), [GATE, FAR])
    seen = np.isfinite(found[..., 0])
    assert seen[0].sum() >= 6 and seen[1].sum() >= 3
    assert np.linalg.norm(found - exact, axis=-1)[seen].max() < 1.5


def test_empty_mask_gives_nothing():
    view = aim([GATE], CAMERA, np.zeros(3))
    priors = view.project(corner_points(GATE, np.zeros(3)), np.zeros(3))[None]
    assert np.isnan(find_corners(np.zeros((384, 384), np.uint8), priors)).all()


def test_only_gates_in_the_image_are_used():
    looking_ahead = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    behind = Gate([-5.0, 0, 1.5], 0.0)
    assert visible_gates([FAR, behind, GATE], CAMERA, np.array([0, 0, 1.5]), looking_ahead) == [2, 0]


def test_drawing_skips_corners_that_were_not_found():
    image = np.zeros((480, 640, 3), np.uint8)
    corners = np.full((2, 8, 2), np.nan)
    corners[0, :3] = [[100, 100], [200, 100], [200, 200]]       # sudut lubang keempat tidak ditemukan
    drawn = draw_corners(image, [4, 5], corners)
    assert tuple(drawn[100, 100]) == tuple(drawn[100, 150]) == COLORS[0]
    assert not drawn[195:, :190].any() and not drawn[:, 300:].any()
    assert not image.any()
