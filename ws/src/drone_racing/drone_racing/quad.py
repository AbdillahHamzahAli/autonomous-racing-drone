"""Simulasi ringan drone di GPU untuk melatih pengendali. Rumus dan urutan hitungnya sama dengan Gazebo.

Ribuan drone dihitung sekaligus, jadi dimensi pertama semua tensor adalah nomor drone. Sumbu dunia ENU, sumbu badan FLU.
"""
from dataclasses import dataclass, fields

import numpy as np
import torch

from . import drone

STEP = 0.004                                # detik, sama dengan max_step_size world Gazebo
GRAVITY = torch.tensor([0.0, 0.0, -9.8])    # sama dengan world Gazebo
SPIN = torch.tensor([float(r[2]) for r in drone.ROTORS])


@dataclass
class State:
    pos: torch.Tensor      # (n, 3) pusat massa, meter
    vel: torch.Tensor      # (n, 3) dunia, m/s
    quat: torch.Tensor     # (n, 4) wxyz, badan ke dunia
    rate: torch.Tensor     # (n, 3) badan, rad/s
    rotor: torch.Tensor    # (n, 4) putaran motor, rad/s

    def where(self, mask, other):
        """Baris yang `mask`-nya True diambil dari `other`."""
        return State(*(torch.where(mask[:, None], getattr(other, f.name), getattr(self, f.name)) for f in fields(self)))


@dataclass
class Airframe:
    """Sifat drone, sudah dibagi massa atau inersia. Semua bisa diacak per drone."""
    thrust: torch.Tensor        # (n, 1) percepatan per rotor^2
    rotor_drag: torch.Tensor    # (n, 1) perlambatan per (rotor x kecepatan baling-baling)
    body_drag: torch.Tensor     # (n, 3) perlambatan per kecepatan^2
    torque: torch.Tensor        # (n, 3, 4) percepatan sudut per rotor^2
    spin_up: torch.Tensor       # (n, 3, 4) percepatan sudut per percepatan rotor
    arms: torch.Tensor          # (n, 4, 3) letak baling-baling dari pusat massa, meter
    inverse: torch.Tensor       # (n, 3, 3) percepatan sudut per (lengan x percepatan) = massa / inersia
    rolling: torch.Tensor       # (n, 1) momen guling per (rotor x kecepatan baling-baling), dibagi massa
    gyro: torch.Tensor          # (n, 3, 3, 3) percepatan sudut dari rate x rate
    lag: torch.Tensor           # (n, 2) detik, naik dan turun
    top_speed: torch.Tensor     # (n, 1) rad/s

    def scaled(self, spread, generator=None):
        """Tiap angka dikali acak dalam 1 +- spread."""
        def shake(x):
            return x * (1 + spread * (2 * torch.rand(x.shape, device=x.device, generator=generator) - 1))
        return Airframe(*(shake(getattr(self, f.name)) for f in fields(self)))

    def where(self, mask, other):
        def pick(a, b):
            return torch.where(mask.view(-1, *[1] * (a.dim() - 1)), b, a)
        return Airframe(*(pick(getattr(self, f.name), getattr(other, f.name)) for f in fields(self)))


def center_of_mass(camera):
    """Massa, pusat massa (sumbu base_link), dan inersia drone lengkap dengan kamera."""
    eye = drone.CAMERA_MASS * 0.019 ** 2 / 6 * np.eye(3)
    return drone.combine([drone.whole(), (drone.CAMERA_MASS, camera['position'], eye)])


def airframe(camera, n, device='cpu'):
    mass, com, inertia = center_of_mass(camera)
    inverse = np.linalg.inv(inertia)
    k = drone.MAX_THRUST / drone.MAX_SPEED ** 2
    arms = np.array([[sx * drone.ARM_X, sy * drone.ARM_Y, drone.PROP_Z] for sx, sy, _ in drone.ROTORS]) - com
    spin = SPIN.numpy()
    torque = k * np.array([arms[:, 1], -arms[:, 0], -spin * drone.MOMENT_CONSTANT])
    # Badan ikut terputar saat motor mengubah putaran
    spin_up = np.zeros((3, 4))
    spin_up[2] = -spin * drone.PROP.inertia()[2, 2] / drone.ROTOR_SLOWDOWN
    cross = np.zeros((3, 3, 3))
    for i, j, l, sign in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (1, 0, 2, -1), (2, 1, 0, -1)):
        cross[i, j] += sign * inertia[l]
    values = ([k / mass], [drone.ROTOR_DRAG / mass], np.array([*drone.BODY_DRAG, 0.0]) / mass, inverse @ torque,
              inverse @ spin_up, arms, inverse * mass, [drone.ROLLING_MOMENT / mass],
              -np.einsum('ij,jkl->ikl', inverse, cross), drone.MOTOR_LAG, [drone.MAX_SPEED])
    return Airframe(*(torch.tensor(np.array(v), dtype=torch.float32, device=device).expand(n, *np.shape(v)).clone()
                      for v in values))


def rotate(q, v):
    """Vektor badan ke dunia."""
    w, u = q[:, :1], q[:, 1:]
    t = 2 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def unrotate(q, v):
    return rotate(q * q.new_tensor([1, -1, -1, -1]), v)


def turn(q, angle):
    """Putar q sebesar vektor sudut `angle` di sumbu badan."""
    size = angle.norm(dim=1, keepdim=True)
    half = size / 2
    w2, u2 = torch.cos(half), angle * torch.where(size > 1e-8, torch.sin(half) / size.clamp(min=1e-8), 0.5)
    w1, u1 = q[:, :1], q[:, 1:]
    out = torch.cat([w1 * w2 - (u1 * u2).sum(1, keepdim=True), w1 * u2 + w2 * u1 + torch.linalg.cross(u1, u2)], 1)
    return out / out.norm(dim=1, keepdim=True)


def rotor_target(frame, action):
    """Putaran yang diminta. action -1..1 = putaran paling pelan sampai paling kencang."""
    return drone.IDLE_SPEED + (frame.top_speed - drone.IDLE_SPEED) * (action.clamp(-1, 1) + 1) / 2


def spin(rotor, target, lag, dt=STEP):
    """Putaran motor sesudah `dt`, mengejar putaran yang diminta."""
    return target + (rotor - target) * torch.exp(-dt / torch.where(target > rotor, lag[:, :1], lag[:, 1:]))


def body_rate(before, after, dt):
    """Kecepatan sudut badan dari dua quaternion berurutan."""
    w1, u1, w2, u2 = before[:, :1], -before[:, 1:], after[:, :1], after[:, 1:]
    w = w1 * w2 - (u1 * u2).sum(1, keepdim=True)
    return 2 * (w1 * u2 + w2 * u1 + torch.linalg.cross(u1, u2)) * w.sign() / dt


def step(state, frame, target, dt=STEP):
    """Satu langkah fisika. target: putaran motor yang diminta, rad/s."""
    body_vel = unrotate(state.quat, state.vel)
    square = state.rotor ** 2
    # Hambatan tiap baling-baling, dari kecepatannya sendiri di bidang putarnya
    blade = body_vel[:, None] + torch.linalg.cross(state.rate[:, None].expand_as(frame.arms), frame.arms)
    blade = torch.cat([blade[..., :2], torch.zeros_like(blade[..., 2:])], 2) * state.rotor[..., None]
    drag = -frame.rotor_drag[:, None] * blade
    force = drag.sum(1) - frame.body_drag * body_vel * body_vel.abs()
    force[:, 2] += (frame.thrust * square).sum(1)
    drag_moment = torch.linalg.cross(frame.arms, drag).sum(1) - frame.rolling * blade.sum(1)

    rotor = spin(state.rotor, target, frame.lag, dt)
    turning = (torch.einsum('nij,nj->ni', frame.torque, square)
               + torch.einsum('nij,nj->ni', frame.spin_up, (rotor - state.rotor) / dt)
               + torch.einsum('nij,nj->ni', frame.inverse, drag_moment)
               + torch.einsum('nijk,nj,nk->ni', frame.gyro, state.rate, state.rate))
    vel = state.vel + dt * (rotate(state.quat, force) + GRAVITY.to(force.device))
    rate = state.rate + dt * turning
    return State(state.pos + dt * vel, vel, turn(state.quat, dt * rate), rate, rotor)
