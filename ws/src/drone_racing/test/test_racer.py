from pathlib import Path

import numpy as np

from drone_racing.drone import DRAG, VELOCITY_DAMPING
from drone_racing.planner import plan_through_gates
from drone_racing.racer import command_acceleration
from drone_racing.track import load_track

GATES = load_track(Path(__file__).parents[1] / 'config' / 'track_a2rl.yaml').gates
DT = 0.01


def fly(traj, command):
    """Titik massa dengan hambatan udara, miring yang terlambat, dan pengendali posisi PX4 (gain dari sim.launch.py)."""
    pos, vel, acc, tilt = traj.sample(0)[0], traj.sample(0)[1], np.zeros(3), np.zeros(3)
    errors = []
    for t in np.arange(0, traj.duration, DT):
        ref_pos, ref_vel, _ = traj.sample(t)
        wanted = command(t) + 3.2 * (ref_vel + 1.8 * (ref_pos - pos) - vel) - VELOCITY_DAMPING * acc
        tilt = tilt + (wanted - tilt) * DT / 0.12
        acc = tilt - DRAG * vel
        vel = vel + acc * DT
        pos = pos + vel * DT
        errors.append(np.linalg.norm((traj.sample(t + DT)[0] - pos)[:2]))
    return max(errors)


def test_drone_stays_on_the_path_through_sharp_turns():
    """Tanpa menghitung hambatan dan redaman, drone melebar 0.4 m di tikungan sebelum gate terakhir."""
    traj = plan_through_gates(GATES[7].center, 6 * GATES[7].normal, np.zeros(3), GATES[8:], v_max=11.0, a_max=11.0)
    assert fly(traj, lambda t: command_acceleration(traj, t, 0.15)) < 0.2
    assert fly(traj, lambda t: traj.sample(t + 0.2)[2]) > 0.4
