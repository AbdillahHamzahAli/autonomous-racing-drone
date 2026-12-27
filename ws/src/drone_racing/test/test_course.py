import math
from pathlib import Path

import numpy as np
import pytest

from drone_racing.course import Course, crossing_offset
from drone_racing.geometry import wrap
from drone_racing.track import Gate, load_track


def gates_of(track):
    return dict(enumerate(load_track(Path(__file__).parents[1] / 'config' / f'track_{track}.yaml').gates))


GATES = gates_of('oval')
STACKED = gates_of('stacked')
START, EAST = np.array([0, 0, 1.8]), np.array([1.0, 0, 0])


def order(course, *args, **kwargs):
    return [gate_id for gate_id, _ in course.upcoming(*args, **kwargs)]


def test_order_from_nearest_gate_in_front():
    assert order(Course(6, 1), GATES, START, EAST, count=6) == [0, 1, 2, 3, 4, 5]


def test_second_lap_repeats_first():
    course = Course(6, 2)
    course.passed = [0, 1, 2, 3, 4, 5]
    assert order(course, GATES, GATES[5].center, GATES[5].normal, count=8) == [0, 1, 2, 3, 4, 5]


def test_stops_when_next_gate_unknown():
    known = {0: GATES[0]}
    assert order(Course(6, 1), known, START, EAST) == [0]


def test_does_not_close_lap_early():
    course = Course(6, 1)
    course.passed = [0, 1, 2]
    known = {i: GATES[i] for i in (0, 1, 2)}
    assert order(course, known, GATES[2].center, GATES[2].normal) == []


def test_crossing_offset():
    gate = GATES[0]
    assert np.allclose(crossing_offset(gate, [5.9, 0.2, 1.9], [6.1, 0.2, 1.9]), (-0.2, 0.1))
    assert crossing_offset(gate, [6.1, 0, 1.8], [5.9, 0, 1.8]) is None


def test_committed_target_is_kept_even_when_no_longer_in_front():
    behind_heading = -EAST
    ids = order(Course(6, 1), GATES, GATES[0].center - [0.2, 0, 0], behind_heading, committed=0)
    assert ids[:2] == [0, 1]


def test_stacked_gates_are_passed_on_separate_visits():
    """Gate bawah dulu, lalu gate atas baru setelah memutar balik."""
    assert order(Course(8, 1), STACKED, START, EAST, count=8) == [0, 1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize('track', ['oval', 'slalom', 'stacked', 'splits'])
@pytest.mark.parametrize('flipped', [False, True])
def test_order_and_direction_of_every_track(track, flipped):
    """Peta sering menyimpan arah terbalik karena gate pertama kali terlihat dari belakang."""
    gates = gates_of(track)
    known = {i: Gate(g.center, wrap(g.yaw + math.pi)) for i, g in gates.items()} if flipped else gates
    route = Course(len(gates), 2).upcoming(known, START, EAST, count=2 * len(gates))
    assert [i for i, _ in route] == 2 * list(gates)
    for gate_id, gate in route:
        assert abs(wrap(gate.yaw - gates[gate_id].yaw)) < 1e-6


@pytest.mark.parametrize('track', ['splits', 'a2rl'])
def test_ordered_course_follows_track_file(track):
    gates = gates_of(track)
    route = Course(len(gates), 2, ordered=True).upcoming(gates, START, EAST, count=2 * len(gates))
    assert [i for i, _ in route] == 2 * list(gates)
    assert all(gate is gates[i] for i, gate in route)


def test_split_s_direction_survives_map_flip():
    """Setelah berbalik, kamera melihat tumpukan dari belakang dan peta membalik arah kedua lubang."""
    gates = gates_of('splits')
    course = Course(7, 1)
    course.upcoming(gates, START, EAST, count=4)
    course.passed = [0, 1, 2]
    for gate_id in (2, 3):
        gates[gate_id] = Gate(gates[gate_id].center, wrap(gates[gate_id].yaw + math.pi))
    behind = np.array([23.0, 3.0, 2.3])
    gate_id, gate = course.upcoming(gates, behind, -EAST, committed=3)[0]
    assert gate_id == 3 and np.allclose(gate.normal, -EAST)
