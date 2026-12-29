"""Pengendali jaringan saraf: dari keadaan drone dan letak gate langsung ke empat motor (seperti G&CNet di MonoRace).

Dipakai oleh pelatihan (training/train_pilot.py) dan oleh drone saat terbang, supaya keduanya melihat masukan yang sama.
"""
from dataclasses import dataclass

import torch
from torch import nn
import yaml

from . import drone, quad

PERIOD = 0.008      # detik per perintah: dua langkah fisika Gazebo
OBSERVATIONS = 31


@dataclass
class Gates:
    """Gate dilewati berurutan, dan setelah yang terakhir kembali ke yang pertama."""
    center: torch.Tensor    # (g, 3)
    yaw: torch.Tensor       # (g,) arah terbang
    unused: torch.Tensor    # (k, 4) x, y, z, yaw: bingkai yang ada tetapi tidak dilewati

    def __len__(self):
        return len(self.yaw)

    def to_gate(self, points, index):
        """Titik dunia ke sumbu gate `index`: x searah terbang, y kiri, z atas."""
        return turn_yaw(points - self.center[index], -self.yaw[index])


def load_gates(path, device='cpu'):
    with open(path) as f:
        data = yaml.safe_load(f)

    def table(items):
        rows = [[*g['pos'], torch.deg2rad(torch.tensor(float(g['yaw'])))] for g in items]
        return torch.tensor(rows, dtype=torch.float32, device=device).view(-1, 4)
    gates = table(data['gates'])
    return Gates(gates[:, :3], gates[:, 3], table(data.get('unused', [])))


def turn_yaw(v, yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def observe(state, gates, target, last_action):
    """Masukan jaringan, semuanya dilihat dari gate yang dituju sehingga gate mana pun tampak serupa."""
    after = (target + 1) % len(gates)
    yaw = gates.yaw[target]
    axes = [turn_yaw(quad.rotate(state.quat, axis.expand_as(state.pos)), -yaw)
            for axis in torch.eye(3, device=yaw.device)]
    bend = gates.yaw[after] - yaw
    return torch.cat([
        gates.to_gate(state.pos, target) / 10,
        turn_yaw(state.vel, -yaw) / 10,
        *axes,
        state.rate / 10,
        state.rotor / drone.MAX_SPEED * 2 - 1,
        gates.to_gate(gates.center[after], target) / 10,
        torch.stack([torch.cos(bend), torch.sin(bend)], 1),
        last_action,
    ], 1)


def network(inputs, outputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(), nn.Linear(width, outputs))


class Pilot(nn.Module):
    """Tiga lapis berisi 64 neuron, sama dengan di paper. Keluaran: perintah motor -1..1."""

    def __init__(self):
        super().__init__()
        self.net = network(OBSERVATIONS, 4, 64)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            hover = (drone.HOVER_SPEED - drone.IDLE_SPEED) / (drone.MAX_SPEED - drone.IDLE_SPEED)
            self.net[-1].bias.fill_(2 * hover - 1)

    def forward(self, observation):
        return self.net(observation)


def load_pilot(path):
    """Bobot hasil training/train_pilot.py, tanpa bagian yang hanya dipakai saat melatih."""
    weights = torch.load(path, map_location='cpu')['agent']
    pilot = Pilot()
    pilot.load_state_dict({k.removeprefix('pilot.'): v for k, v in weights.items() if k.startswith('pilot.')})
    return pilot
