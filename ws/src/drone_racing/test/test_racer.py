from pathlib import Path
from types import SimpleNamespace

import numpy as np
from px4_msgs.msg import VehicleStatus

from drone_racing.drone import DRAG, VELOCITY_DAMPING
from drone_racing.planner import plan_through_gates
from drone_racing.racer import Racer, command_acceleration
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


def setpoints_sent(state, nav_state):
    """Berapa setpoint yang dikirim racer dalam satu langkah."""
    sent = []
    racer = SimpleNamespace(pos=np.zeros(3), status=SimpleNamespace(nav_state=nav_state), state=state, yaw=0.0,
                            yaw_rate=0.0, pos_time=0.0, now=lambda: 0.0, send_setpoint=lambda: sent.append(1),
                            do_land=lambda: None, do_race=lambda: None)
    Racer.tick(racer)
    return len(sent)


def test_racer_is_silent_while_px4_lands():
    """PX4 memakai topik setpoint yang sama saat mendarat; dua pengirim membuat drone melayang tanpa turun."""
    assert setpoints_sent('RACE', VehicleStatus.NAVIGATION_STATE_OFFBOARD) == 1
    assert setpoints_sent('LAND', VehicleStatus.NAVIGATION_STATE_OFFBOARD) == 1    # perintah mendarat belum diterima
    assert setpoints_sent('LAND', VehicleStatus.NAVIGATION_STATE_AUTO_LAND) == 0
