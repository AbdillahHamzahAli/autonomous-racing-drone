"""Kecocokan dengan Gazebo diukur oleh scripts/compare_quad.py; di sini hanya hukum fisika yang bisa dihitung tangan."""
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip('torch')

from drone_racing import drone, quad  # noqa: E402

CAMERA = yaml.safe_load((Path(__file__).parents[1] / 'config/camera.yaml').read_text())
HOVER = (drone.HOVER_SPEED ** 2 * 9.8 / drone.GRAVITY) ** 0.5


def still(n=1, rotor=0.0):
    return quad.State(torch.zeros(n, 3), torch.zeros(n, 3), torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
                      torch.zeros(n, 3), torch.full((n, 4), rotor))


def fly(state, frame, target, seconds):
    for _ in range(round(seconds / quad.STEP)):
        state = quad.step(state, frame, target)
    return state


def test_drone_falls_without_thrust():
    after = fly(still(), quad.airframe(CAMERA, 1), torch.zeros(1, 4), 1.0)
    assert after.pos[0, 2].item() == pytest.approx(-4.9, abs=0.05)


def test_drone_hovers_at_the_hover_speed():
    after = fly(still(rotor=HOVER), quad.airframe(CAMERA, 1), torch.full((1, 4), HOVER), 0.3)
    assert after.vel[0, 2].abs() < 0.02


@pytest.mark.parametrize('motors, axis, sign', [
    ((2, 1), 0, 1),    # kiri lebih kencang: guling ke kanan
    ((1, 3), 1, 1),    # belakang lebih kencang: hidung turun
    ((2, 3), 2, 1),    # yang berputar cw lebih kencang: badan berputar ccw
])
def test_drone_turns_the_right_way(motors, axis, sign):
    target = torch.full((1, 4), HOVER)
    target[0, list(motors)] *= 1.1
    rate = fly(still(rotor=HOVER), quad.airframe(CAMERA, 1), target, 0.05).rate[0]
    assert rate.abs().argmax() == axis and rate[axis] * sign > 0


def test_air_drag_limits_the_speed():
    """Di kecepatan tinggi drone melambat sebesar hambatan yang diukur MonoRace: sekitar 12-17 m/s2 di 28 m/s."""
    state = still(rotor=1500.0)
    state.vel[0, 0] = 28.0
    frame = quad.airframe(CAMERA, 1)
    slower = quad.step(state, frame, state.rotor)
    assert 12 < (28.0 - slower.vel[0, 0].item()) / quad.STEP < 20


def test_each_drone_is_simulated_on_its_own():
    frame = quad.airframe(CAMERA, 3).scaled(0.3)
    state = still(3, HOVER)
    state.rate[1] = torch.tensor([3.0, -2.0, 1.0])
    target = torch.tensor([[900.0] * 4, [1500.0] * 4, [2500.0, 2000, 1800, 1700]])
    together = fly(state, frame, target, 0.2)
    alone = fly(quad.State(*(v[1:2] for v in vars(state).values())),
                quad.Airframe(*(v[1:2] for v in vars(frame).values())), target[1:2], 0.2)
    assert torch.allclose(together.pos[1], alone.pos[0], atol=1e-5)
    assert torch.allclose(together.quat[1], alone.quat[0], atol=1e-5)
