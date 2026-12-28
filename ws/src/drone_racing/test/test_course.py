import math
from pathlib import Path

import numpy as np
import pytest

from drone_racing.course import Course, crossing_offset
from drone_racing.geometry import wrap
from drone_racing.track import Gate, load_track


def layout(*gates):
    return {i: Gate(np.array(pos, float), math.radians(yaw)) for i, (pos, yaw) in enumerate(gates)}


# Tata letak kecil yang urutannya bisa ditebak dari gate terdekat di depan
LOOP = layout(([6, 0, 1.8], 0), ([13, 3, 2.2], 45), ([15, 10, 2.8], 100),
              ([9, 15, 2.0], 180), ([1, 14, 1.6], 200), ([-5, 8, 2.4], 285))
# Lubang bawah (0) dulu, lalu memutar balik dan lewat lubang atas (4)
STACKED = layout(([7, 0, 1.3], 0), ([14.5, -3.5, 2.0], -15), ([21.5, 1, 2.6], 95), ([15.5, 6, 3.0], 205),
                 ([7, 0, 3.3], 180), ([-0.5, 3.5, 2.8], 165), ([-7.5, -1, 2.2], 275), ([-1.5, -6, 1.6], 25))
# Split-S: lubang atas (2) dulu, langsung kembali lewat lubang bawah (3)
SPLIT_S = layout(([6, 0, 1.8], 0), ([13, 2, 2.8], 10), ([21, 3, 3.3], 0), ([21, 3, 1.3], 180),
                 ([13, -5.5, 2.0], 215), ([4, -8, 2.4], 175), ([-4, -4, 1.8], 90))
A2RL = dict(enumerate(load_track(Path(__file__).parents[1] / 'config' / 'track_a2rl.yaml').gates))
START, EAST = np.array([0, 0, 1.8]), np.array([1.0, 0, 0])


def order(course, *args, **kwargs):
    return [gate_id for gate_id, _ in course.upcoming(*args, **kwargs)]


def test_order_from_nearest_gate_in_front():
    assert order(Course(6, 1), LOOP, START, EAST, count=6) == [0, 1, 2, 3, 4, 5]


def test_second_lap_repeats_first():
    course = Course(6, 2)
    course.passed = [0, 1, 2, 3, 4, 5]
    assert order(course, LOOP, LOOP[5].center, LOOP[5].normal, count=8) == [0, 1, 2, 3, 4, 5]


def test_stops_when_next_gate_unknown():
    known = {0: LOOP[0]}
    assert order(Course(6, 1), known, START, EAST) == [0]


def test_does_not_close_lap_early():
    course = Course(6, 1)
    course.passed = [0, 1, 2]
    known = {i: LOOP[i] for i in (0, 1, 2)}
    assert order(course, known, LOOP[2].center, LOOP[2].normal) == []


def test_crossing_offset():
    gate = LOOP[0]
    assert np.allclose(crossing_offset(gate, [5.9, 0.2, 1.9], [6.1, 0.2, 1.9]), (-0.2, 0.1))
    assert crossing_offset(gate, [6.1, 0, 1.8], [5.9, 0, 1.8]) is None


def test_committed_target_is_kept_even_when_no_longer_in_front():
    behind_heading = -EAST
    ids = order(Course(6, 1), LOOP, LOOP[0].center - [0.2, 0, 0], behind_heading, committed=0)
    assert ids[:2] == [0, 1]


def test_stacked_gates_are_passed_on_separate_visits():
    """Gate bawah dulu, lalu gate atas baru setelah memutar balik."""
    assert order(Course(8, 1), STACKED, START, EAST, count=8) == [0, 1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize('gates', [LOOP, STACKED, SPLIT_S], ids=['loop', 'stacked', 'split_s'])
@pytest.mark.parametrize('flipped', [False, True])
def test_order_and_direction_without_hints(gates, flipped):
    """Peta sering menyimpan arah terbalik karena gate pertama kali terlihat dari belakang."""
    known = {i: Gate(g.center, wrap(g.yaw + math.pi)) for i, g in gates.items()} if flipped else gates
    route = Course(len(gates), 2).upcoming(known, START, EAST, count=2 * len(gates))
    assert [i for i, _ in route] == 2 * list(gates)
    for gate_id, gate in route:
        assert abs(wrap(gate.yaw - gates[gate_id].yaw)) < 1e-6


def test_ordered_course_follows_track_file():
    route = Course(len(A2RL), 2, ordered=True).upcoming(A2RL, START, EAST, count=2 * len(A2RL))
    assert [i for i, _ in route] == 2 * list(A2RL)
    assert all(gate is A2RL[i] for i, gate in route)


def test_split_s_direction_survives_map_flip():
    """Setelah berbalik, kamera melihat tumpukan dari belakang dan peta membalik arah kedua lubang."""
    gates = dict(SPLIT_S)
    course = Course(7, 1)
    course.upcoming(gates, START, EAST, count=4)
    course.passed = [0, 1, 2]
    for gate_id in (2, 3):
        gates[gate_id] = Gate(gates[gate_id].center, wrap(gates[gate_id].yaw + math.pi))
    behind = np.array([23.0, 3.0, 2.3])
    gate_id, gate = course.upcoming(gates, behind, -EAST, committed=3)[0]
    assert gate_id == 3 and np.allclose(gate.normal, -EAST)
