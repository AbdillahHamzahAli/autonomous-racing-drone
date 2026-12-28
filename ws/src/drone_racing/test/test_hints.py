import math
from pathlib import Path

import numpy as np

from drone_racing.geometry import wrap
from drone_racing.hints import HintedGates, coarse
from drone_racing.track import Gate, load_track

GATES = load_track(Path(__file__).parents[1] / 'config' / 'track_a2rl.yaml').gates
UNUSED = Gate(np.array([56.9, -4.1, 1.45]), math.radians(-4))    # lubang bawah gate ganda yang tidak dilewati


def test_hints_are_coarse():
    errors = [np.linalg.norm(h.center - g.center) for h, g in zip(coarse(GATES), GATES)]
    assert max(errors) > 0.5 and max(errors) < 0.9


def test_measured_gates_replace_hints_in_track_order():
    """Peta punya id acak, arah terbalik, dan lubang yang tidak ikut lintasan."""
    mapped = {90 - i: Gate(g.center + [0.2, -0.2, 0.1], wrap(g.yaw + math.pi)) for i, g in enumerate(GATES)}
    mapped[7] = UNUSED
    result = HintedGates(coarse(GATES)).update(mapped)
    assert list(result) == list(range(len(GATES)))
    for i, gate in enumerate(GATES):
        assert np.allclose(result[i].center, gate.center + [0.2, -0.2, 0.1])
        assert result[i].normal @ gate.normal > 0.99


def test_unused_opening_is_not_taken_for_the_one_above():
    hinted = HintedGates(coarse(GATES))
    hinted.update({7: UNUSED})
    assert not hinted.measured


def test_measurement_is_kept_when_gate_leaves_the_map():
    hinted = HintedGates(coarse(GATES))
    hinted.update({5: GATES[1]})
    assert np.allclose(hinted.update({})[1].center, GATES[1].center)
