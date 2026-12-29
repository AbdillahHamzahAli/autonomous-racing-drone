from pathlib import Path
import sys

import pytest

torch = pytest.importorskip('torch')

sys.path.insert(0, str(Path(__file__).parents[4] / 'training'))
from train_pilot import Race, Settings  # noqa: E402

from drone_racing import drone, quad  # noqa: E402
from drone_racing.pilot import OBSERVATIONS, Pilot, observe, turn_yaw  # noqa: E402


def race(n=1):
    r = Race(n, Settings(speed=99.0, opening=0.35, spread=0.0, tilt=45.0), 'cpu', from_start=True)
    r.action[:] = r.hover_action()
    return r


def place(r, gate, offset, velocity):
    """Letakkan semua drone di `offset` pada sumbu gate, menghadap arah terbang."""
    yaw = r.gates.yaw[gate].expand(r.n)
    r.target[:] = gate
    r.state.pos = r.gates.center[gate] + turn_yaw(torch.tensor([offset]).expand(r.n, 3), yaw)
    r.state.vel = turn_yaw(torch.tensor([velocity]).expand(r.n, 3), yaw)
    r.state.quat = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], 1)
    r.state.rate = torch.zeros(r.n, 3)
    r.state.rotor = torch.full((r.n, 4), drone.HOVER_SPEED)


def fly(r, steps=20):
    """(lolos, menabrak) dalam beberapa langkah berikutnya."""
    passed = crashed = False
    for _ in range(steps):
        _, hit, _, through, _ = r.step(torch.full((r.n, 4), r.hover_action()))
        passed, crashed = passed or through.any().item(), crashed or hit.any().item()
        if passed or crashed:
            break
    return passed, crashed


@pytest.mark.parametrize('offset, expected', [
    ([-0.8, 0.0, 0.0], (True, False)),      # tengah
    ([-0.8, 0.3, -0.2], (True, False)),     # masih di dalam lubang
    ([-0.8, 0.9, 0.0], (False, True)),      # bingkai samping
    ([-0.8, 0.0, 1.0], (False, True)),      # bingkai atas
    ([-0.8, 3.0, 0.0], (False, True)),      # lewat di luar gate
])
@pytest.mark.parametrize('speed', [10.0, 28.0])
def test_only_the_opening_counts_as_passed(offset, expected, speed):
    r = race()
    place(r, 1, offset, [speed, 0.0, 0.0])
    assert fly(r) == expected


def test_flying_backwards_through_a_gate_does_not_count():
    r = race()
    place(r, 1, [0.8, 0.0, 0.0], [-10.0, 0.0, 0.0])
    assert not fly(r)[0]


def test_next_gate_becomes_the_target_and_the_last_leads_to_the_first():
    r = race()
    place(r, len(r.gates) - 1, [-0.5, 0.0, 0.0], [10.0, 0.0, 0.0])
    assert fly(r)[0] and r.target.item() == 0


def test_every_gate_looks_the_same_to_the_pilot():
    """Hanya letak gate sesudahnya yang membedakan, jadi yang dipelajari di satu gate berlaku di gate lain."""
    views = []
    for gate in range(11):
        r = race()
        place(r, gate, [-5.0, 1.0, 0.5], [7.0, 1.0, 0.0])
        views.append(observe(r.state, r.gates, r.target, r.action)[0, :22])
    assert torch.allclose(torch.stack(views), views[0].expand(11, -1), atol=1e-4)


def test_pilot_starts_close_to_hovering():
    r = race()
    observation = r.observe()
    assert observation.shape == (1, OBSERVATIONS)
    speed = quad.rotor_target(r.frame, Pilot()(observation))
    assert (speed / drone.HOVER_SPEED - 1).abs().max() < 0.1
