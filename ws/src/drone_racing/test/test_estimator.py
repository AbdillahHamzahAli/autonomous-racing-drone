from pathlib import Path

import numpy as np

from drone_racing.estimator import GRAVITY, Estimator, turn
from drone_racing.gate_pose import load_camera
from drone_racing.quadgate import corner_points
from drone_racing.track import Gate

CAMERA = load_camera(Path(__file__).parents[1] / 'config' / 'camera_wide.yaml')
GATES = [Gate([8.0, 1.0, 1.5], 0.1), Gate([13.0, -3.0, 2.5], -0.4)]
STEP, LATENCY = 0.004, 0.032


def truth(t):
    """Meliuk maju 3 m/s sambil berguling, menoleh, dan menunduk."""
    return np.array([3.0 * t, np.sin(2 * t), 1.5 + 0.3 * np.sin(3 * t)]), \
        turn([0.4 * np.sin(3 * t), 0, 0]) @ turn([0, 0.3 * np.sin(2 * t), 0]) @ turn([0, 0, 0.3 * np.sin(t)])


def fly(seconds, correct_late=False, accel_bias=(0.1, -0.1, 0.05), gyro_bias=(0.004, -0.003, 0.005), outlier=False):
    """Galat posisi (m) terbesar pada detik terakhir. correct_late: gambar dianggap diambil saat datang."""
    rng = np.random.default_rng(0)
    estimator = Estimator(CAMERA, 0.0, truth(0)[0] + [0.1, -0.05, 0.05], truth(0)[1])
    estimator.vel = (truth(STEP)[0] - truth(0)[0]) / STEP
    images, errors = [], []
    for k in range(round(seconds / STEP)):
        t = k * STEP
        (before, _), (pos, rot), (after, turned) = truth(t - STEP), truth(t), truth(t + STEP)
        spin = rot.T @ turned
        gyro = np.array([spin[2, 1] - spin[1, 2], spin[0, 2] - spin[2, 0], spin[1, 0] - spin[0, 1]]) / 2 / STEP
        accel = rot.T @ ((after - 2 * pos + before) / STEP ** 2 - GRAVITY)
        estimator.add_imu(t + STEP, accel + accel_bias + rng.normal(0, 0.006, 3),
                          gyro + gyro_bias + rng.normal(0, 0.001, 3))
        if k % 3 == 0:
            cam_pos, cam_rot = CAMERA.pose_in_world(after, turned)
            images.append((t + STEP, [CAMERA.project(corner_points(g, cam_pos), cam_pos, cam_rot) for g in GATES]))
        if images and images[0][0] + LATENCY <= t + STEP:
            taken, corners = images.pop(0)
            assert estimator.advance_to(t + STEP if correct_late else taken)
            for gate, pixels in zip(GATES, corners):
                pixels = pixels + rng.normal(0, 0.5, pixels.shape)
                if outlier:
                    pixels[k % 8] += 40
                estimator.correct(corner_points(gate, estimator.camera_pose()[0]), pixels)
        errors.append(np.linalg.norm(estimator.now()[0] - after))
    return max(errors[-round(1 / STEP):])


def test_position_from_corners_and_a_biased_imu():
    assert fly(2.0) < 0.04


def test_wrong_corners_are_ignored():
    assert fly(2.0, outlier=True) < 0.05


def test_images_are_fused_at_the_time_they_were_taken():
    """Tanpa koreksi keterlambatan, 32 ms pada 3 m/s sudah berarti sekitar 10 cm."""
    assert fly(2.0, correct_late=True) > 2 * fly(2.0)


def test_image_older_than_the_last_one_is_refused():
    estimator = Estimator(CAMERA, 0.0, np.zeros(3), np.eye(3))
    estimator.add_imu(0.1, -GRAVITY, np.zeros(3))
    assert estimator.advance_to(0.05) and not estimator.advance_to(0.02) and not estimator.advance_to(0.2)
