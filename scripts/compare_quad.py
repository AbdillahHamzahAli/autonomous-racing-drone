#!/usr/bin/env python3
"""Bandingkan simulasi ringan (quad.py) dengan Gazebo: perintah motor acak yang sama, lalu ukur selisih geraknya.

./dronectl /opt/yolo/bin/python /project/scripts/compare_quad.py
"""
import os
from pathlib import Path
import subprocess
import tempfile
import time

os.environ['GZ_PARTITION'] = 'compare_quad'     # tidak bercampur dengan simulasi lain
from gz.msgs10.actuators_pb2 import Actuators
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.world_control_pb2 import WorldControl
from gz.transport13 import Node
import numpy as np
import torch
import yaml

from drone_racing import drone, quad

PROJECT = Path(os.environ.get('PROJECT_DIR', '/project'))
SECONDS, WINDOW, HOLD = 8.0, 0.5, 5     # lama rekaman, lama ramalan, langkah per perintah
WORLD = '''<sdf version="1.9"><world name="lab">
  <physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>0</real_time_factor></physics>
  <gravity>0 0 -9.8</gravity>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <include><uri>{model}</uri><pose>0 0 500 0 0 0</pose></include>
</world></sdf>'''


def commands(steps):
    """Dorongan bersama 0.5-3.6x berat drone, ditambah selisih kecil antar motor supaya drone berguling ke segala arah."""
    rng = np.random.default_rng(1)
    base = drone.HOVER_SPEED * rng.uniform(0.7, 1.9, (steps // HOLD + 1, 1))
    return np.clip(base + rng.normal(0, 60, (steps // HOLD + 1, 4)), drone.IDLE_SPEED, drone.MAX_SPEED)


def record(model, targets, steps):
    with tempfile.NamedTemporaryFile('w', suffix='.sdf') as world:
        world.write(WORLD.format(model=model))
        world.flush()
        server = subprocess.Popen(['gz', 'sim', '-s', '-v1', world.name])
        try:
            poses = []
            node = Node()
            node.subscribe(Odometry, '/ground_truth', poses.append)
            motors = node.advertise(f'/{drone.MODEL}/command/motor_speed', Actuators)
            for _ in range(60):
                if node.request('/world/lab/control', WorldControl(pause=True), WorldControl, Boolean, 500)[0]:
                    break
                time.sleep(0.5)
            time.sleep(1.0)
            for k in range(steps // HOLD):
                motors.publish(Actuators(velocity=targets[k]))
                time.sleep(0.004)       # perintah harus tiba sebelum fisika maju
                goal = len(poses) + HOLD
                node.request('/world/lab/control', WorldControl(pause=True, multi_step=HOLD), WorldControl, Boolean, 500)
                deadline = time.time() + 2
                while len(poses) < goal and time.time() < deadline:
                    time.sleep(0.0005)
        finally:
            server.terminate()
            server.wait()
    pos = np.array([[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in poses])
    quat = np.array([[p.pose.orientation.w, p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z]
                     for p in poses])
    stamps = np.array([p.header.stamp.sec + p.header.stamp.nsec * 1e-9 for p in poses])
    return stamps, torch.tensor(pos), torch.tensor(quat)


def main():
    steps = int(SECONDS / quad.STEP)
    camera = yaml.safe_load((PROJECT / 'ws/src/drone_racing/config/camera.yaml').read_text())
    drone.write_model(PROJECT / 'sim', camera)
    targets = commands(steps)
    stamps, origin, quat = record(PROJECT / 'sim/models' / drone.MODEL, targets, steps)
    gaps = np.diff(stamps)
    print(f'{len(stamps)} dari {steps} langkah terekam sampai {stamps[-1]:.3f} s, jarak waktu {gaps.min():.4f}-{gaps.max():.4f} s')
    # Gazebo tidak melaporkan langkah pertama; sesudahnya tidak boleh ada yang hilang
    late = steps - len(stamps)
    assert late <= 1 and np.allclose(gaps, quad.STEP, atol=1e-6), 'rekaman Gazebo bolong'
    origin, quat = (torch.cat([x[:1].expand(late, -1), x]) for x in (origin, quat))

    torch.set_default_dtype(torch.float64)
    com = torch.tensor(quad.center_of_mass(camera)[1]) + torch.tensor([0, 0, drone.BASE_HEIGHT])
    pos = origin + quad.rotate(quat, com.expand(steps, 3))
    vel = torch.diff(pos, dim=0, prepend=pos[:1]) / quad.STEP
    inverse = quat[:-1] * torch.tensor([1., -1, -1, -1])
    w1, u1, w2, u2 = inverse[:, :1], inverse[:, 1:], quat[1:, :1], quat[1:, 1:]
    dw, du = w1 * w2 - (u1 * u2).sum(1, keepdim=True), w1 * u2 + w2 * u1 + torch.linalg.cross(u1, u2)
    rate = torch.cat([torch.zeros(1, 3), 2 * du * dw.sign() / quad.STEP])

    frame = quad.airframe(camera, 1)
    frame = quad.Airframe(*(v.double() for v in vars(frame).values()))
    target = torch.tensor(targets).repeat_interleave(HOLD, 0)[:steps]
    # Putaran motor tidak dilaporkan Gazebo, jadi dihitung dengan saringan yang sama sejak awal
    rotor = [torch.zeros(1, 4)]
    for k in range(steps):
        lag = torch.where(target[k] > rotor[-1], frame.lag[:, :1], frame.lag[:, 1:])
        rotor.append(target[k] + (rotor[-1] - target[k]) * torch.exp(-quad.STEP / lag))

    window = int(WINDOW / quad.STEP)
    print('  mulai   kecepatan   putaran   selisih posisi   kecepatan    arah')
    worst = 0
    for start in range(window, steps - window, window):
        state = quad.State(pos[start:start + 1], vel[start:start + 1], quat[start:start + 1], rate[start:start + 1],
                           rotor[start + 1])
        for k in range(start + 1, start + window + 1):
            state = quad.step(state, frame, target[k:k + 1])
        end = start + window
        moved = (pos[end] - pos[start]).norm()
        miss = (state.pos[0] - pos[end]).norm()
        angle = 2 * torch.rad2deg(torch.arccos((state.quat[0] @ quat[end]).abs().clamp(max=1)))
        worst = max(worst, miss)
        print(f'{start * quad.STEP:6.1f} s {vel[end].norm():6.1f} m/s {rate[start:end].norm(dim=1).max():5.0f} rad/s   {miss:6.3f} m dari {moved:4.1f}'
              f'   {(state.vel[0] - vel[end]).norm():6.3f} m/s {angle:6.2f} derajat')
    print(f'selisih posisi terbesar {worst:.3f} m')


if __name__ == '__main__':
    main()
