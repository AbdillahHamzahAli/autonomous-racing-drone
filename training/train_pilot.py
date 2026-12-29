#!/usr/bin/env python3
"""Latih pengendali jaringan saraf dengan coba-coba (PPO) di simulasi ringan quad.py.

./dronectl pilot --name pelan --speed 10                       # versi hati-hati dari nol
./dronectl pilot --name cepat --base runs/pilot/pelan.pt       # lanjutkan tanpa batas kecepatan
./dronectl pilot --name cepat --test                           # ukur saja
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import torch
from torch import nn
import yaml

from drone_racing import drone, quad
from drone_racing.pilot import OBSERVATIONS, PERIOD, Pilot, load_gates, network, observe, turn_yaw

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / 'ws/src/drone_racing/config'
OUTER = 2.7 / 2             # setengah lebar luar bingkai gate, meter
FRAME_DEPTH = 0.6           # bingkai dianggap setebal ini supaya drone cepat tidak menembusnya di antara dua langkah
ARENA = ((-10.0, 88.0), (-22.0, 6.0), (0.15, 9.5))      # aula dikurangi jarak aman ke dinding
MAX_RATE = 30.0             # rad/s
EPISODE = 12.0              # detik
STUCK = 4.0                 # detik tanpa melewati gate: dianggap gagal saat diuji
SUBSTEPS = round(PERIOD / quad.STEP)


@dataclass
class Settings:
    """Nilai dan hukuman. Terbang pelan ke arah gate harus bernilai positif di tiap langkah; kalau tidak, drone
    belajar bahwa cepat jatuh lebih menguntungkan."""
    speed: float            # m/s, kemajuan lebih cepat dari ini tidak dihargai
    opening: float          # meter dari tengah gate yang masih dianggap lolos
    spread: float           # pengacakan sifat drone
    tilt: float             # derajat, kamera mendongak
    gate: float = 10.0      # nilai tiap gate
    offset: float = 1.5     # hukuman per meter dari tengah gate
    crash: float = 10.0
    rate: float = 0.0002    # hukuman putaran badan
    jerk: float = 0.001     # hukuman perubahan perintah motor
    look: float = 0.003     # hukuman kalau gate berikutnya lebih dari 60 derajat dari arah kamera


class Race:
    """Ribuan lomba sekaligus. Yang menabrak langsung diganti lomba baru."""

    def __init__(self, n, settings, device, from_start=False):
        self.n, self.s, self.device, self.from_start = n, settings, device, from_start
        self.gates = load_gates(CONFIG / 'track_a2rl.yaml', device)
        self.camera = yaml.safe_load((CONFIG / 'camera.yaml').read_text())
        self.nominal = quad.airframe(self.camera, n, device)
        self.frames = torch.cat([torch.cat([self.gates.center, self.gates.yaw[:, None]], 1), self.gates.unused])
        tilt = torch.deg2rad(torch.tensor(settings.tilt))
        self.optical = torch.tensor([torch.cos(tilt), 0.0, torch.sin(tilt)], device=device)
        self.low, self.high = torch.tensor(ARENA, device=device).T
        self.frame, self.delay = self.new_frame(), self.new_delay()
        self.state, self.target = self.spawn()
        self.action = torch.zeros(n, 4, device=device) + self.hover_action()
        self.age = torch.zeros(n, device=device) if from_start else torch.rand(n, device=device) * EPISODE

    @staticmethod
    def hover_action():
        return 2 * (drone.HOVER_SPEED - drone.IDLE_SPEED) / (drone.MAX_SPEED - drone.IDLE_SPEED) - 1

    def new_frame(self):
        return self.nominal.scaled(self.s.spread)

    def new_delay(self):
        """Langkah fisika sebelum perintah baru sampai ke motor."""
        return torch.randint(0, SUBSTEPS + 1, (self.n, 1), device=self.device)

    def spawn(self):
        """Setengah tepat di depan lubang gate acak, sisanya di mana saja di aula dengan tujuan gate terdekat yang
        lubangnya bisa dimasuki dari situ. Saat diuji: di titik lepas landas."""
        n, device = self.n, self.device

        def noise(*shape):
            return 2 * torch.rand(*shape, device=device) - 1
        if self.from_start:
            target = torch.zeros(n, dtype=torch.long, device=device)
            pos = torch.tensor([0.0, 0.0, 1.8], device=device) + 0.2 * noise(n, 3)
            vel, yaw, lean = 0.2 * noise(n, 3), 0.1 * noise(n), 0.03 * noise(n, 2)
        else:
            target = torch.randint(len(self.gates), (n,), device=device)
            behind = torch.rand(n, device=device) * 9 + 1
            near = torch.stack([-behind, 0.25 * behind * noise(n), 0.15 * behind * noise(n)], 1)
            near = self.gates.center[target] + turn_yaw(near, self.gates.yaw[target])
            anywhere = self.low + 1 + (self.high - 2 - self.low) * torch.rand(n, 3, device=device)
            local = turn_yaw(anywhere[:, None] - self.gates.center, -self.gates.yaw)
            distance = torch.where(local[..., 0] < -1.5, local.norm(dim=2), torch.inf)
            nearest = distance.min(1)
            free = (torch.rand(n, device=device) < 0.5) & nearest.values.isfinite()
            target = torch.where(free, nearest.indices, target)
            pos = torch.where(free[:, None], anywhere, near).clamp(self.low + 0.3, self.high - 0.3)
            ahead = torch.tensor([1.0, 0, 0], device=device) * torch.rand(n, 1, device=device) * min(self.s.speed, 12.0)
            vel = torch.where(free[:, None], 0.5 * noise(n, 3), turn_yaw(ahead, self.gates.yaw[target]))
            yaw = torch.where(free, torch.pi * noise(n), self.gates.yaw[target] + 0.5 * noise(n))
            lean = 0.35 * noise(n, 2)
        quat = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], 1)
        quat = quad.turn(quat, torch.cat([lean, 0 * lean[:, :1]], 1))
        rotor = torch.full((n, 4), drone.HOVER_SPEED, device=device) * (1 + 0.3 * noise(n, 4))
        return quad.State(pos, vel, quat, 0.1 * noise(n, 3), rotor), target

    def observe(self):
        return observe(self.state, self.gates, self.target, self.action)

    def hits_frame(self, pos):
        """Di dalam bahan bingkai gate mana pun."""
        local = turn_yaw(pos[:, None] - self.frames[None, :, :3], -self.frames[None, :, 3])
        side = local[..., 1:].abs().amax(2)
        return ((local[..., 0].abs() < FRAME_DEPTH / 2) & (side > self.s.opening) & (side < OUTER)).any(1)

    def step(self, action):
        """Hasil: nilai, gagal (menabrak atau melewatkan gate), habis waktu, lolos gate, jarak dari tengah gate."""
        action = action.clamp(-1, 1)
        old, before = self.action, self.state
        for k in range(SUBSTEPS):
            arrived = torch.where(self.delay <= k, action, old)
            self.state = quad.step(self.state, self.frame, quad.rotor_target(self.frame, arrived))
        now, s = self.state, self.s
        start, end = self.gates.to_gate(before.pos, self.target), self.gates.to_gate(now.pos, self.target)
        side = end[:, 1:].abs().amax(1)
        crossing = (start[:, 0] < 0) & (end[:, 0] >= 0)
        passed = crossing & (side <= s.opening)
        outside = ((now.pos < self.low) | (now.pos > self.high)).any(1)
        # Lewat di luar gate juga gagal. Kalau tidak, drone belajar bertengger di atas gate: dekat dan aman
        crashed = (outside | self.hits_frame(now.pos) | (crossing & (side > s.opening))
                   | (now.rate.norm(dim=1) > MAX_RATE))
        passed &= ~crashed

        off_center = end[:, 1:].norm(dim=1)
        progress = (start.norm(dim=1) - end.norm(dim=1)).clamp(max=s.speed * PERIOD)
        self.target = torch.where(passed, (self.target + 1) % len(self.gates), self.target)
        sight = self.gates.center[self.target] - now.pos
        axis = quad.rotate(now.quat, self.optical.expand_as(sight))
        angle = torch.arccos(((axis * sight).sum(1) / sight.norm(dim=1).clamp(min=1e-3)).clamp(-0.9999, 0.9999))
        reward = (progress + passed * (s.gate - s.offset * off_center) - s.crash * crashed
                  - s.rate * now.rate.square().sum(1) - s.jerk * (action - old).abs().sum(1)
                  - s.look * torch.where(angle > torch.pi / 3, angle, 0.0))
        self.action, self.age = action, self.age + PERIOD
        return reward, crashed, (self.age > EPISODE) & ~crashed, passed, off_center

    def restart(self, mask):
        state, target = self.spawn()
        self.state, self.target = self.state.where(mask, state), torch.where(mask, target, self.target)
        self.frame = self.frame.where(mask, self.new_frame())
        self.delay = torch.where(mask[:, None], self.new_delay(), self.delay)
        self.action = torch.where(mask[:, None], torch.full_like(self.action, self.hover_action()), self.action)
        self.age = torch.where(mask, 0.0, self.age)


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.pilot = Pilot()
        self.critic = network(OBSERVATIONS, 1, 256)
        self.log_std = nn.Parameter(torch.full((4,), -1.2))

    def spread(self):
        return self.log_std.clamp(-4, 0).exp()

    def policy(self, observation):
        return torch.distributions.Normal(self.pilot(observation), self.spread(), validate_args=False)

    def value(self, observation):
        return self.critic(observation).squeeze(1)


@torch.no_grad()
def test(pilot, settings, device, n=4096, seconds=60.0):
    """Lomba satu putaran dari titik lepas landas; yang menabrak atau macet gugur. Waktu: gate pertama ke terakhir."""
    race = Race(n, settings, device, from_start=True)
    count = torch.zeros(n, dtype=torch.long, device=device)
    first, last = torch.full((n,), torch.nan, device=device), torch.full((n,), torch.nan, device=device)
    since = torch.zeros(n, device=device)
    alive, top = torch.ones(n, dtype=torch.bool, device=device), torch.zeros(n, device=device)
    worst, where = torch.zeros(n, device=device), torch.zeros(len(race.gates), dtype=torch.long, device=device)
    for k in range(int(seconds / PERIOD)):
        aim = race.target.clone()
        _, crashed, _, passed, off_center = race.step(pilot(race.observe()))
        racing = alive & (count < len(race.gates))
        if not racing.any():
            break
        since = torch.where(passed, 0.0, since + PERIOD)
        failed = racing & (crashed | (since > STUCK))
        where += torch.bincount(aim[failed], minlength=len(race.gates))
        alive &= ~failed
        passed &= racing & alive
        count += passed
        first = torch.where(passed & (count == 1), k * PERIOD, first)
        last = torch.where(passed & (count == len(race.gates)), k * PERIOD, last)
        worst = torch.where(passed, worst.maximum(off_center), worst)
        top = torch.where(racing, top.maximum(race.state.vel.norm(dim=1)), top)
    done = ~last.isnan()
    lap = (last - first)[done]
    return {'lolos': done.float().mean().item(), 'waktu': lap.median().item() if done.any() else None,
            'tercepat': lap.min().item() if done.any() else None,
            'puncak_mps': top[done].median().item() if done.any() else None,
            'meleset_m': worst[done].median().item() if done.any() else None, 'gagal_di_gate': where.tolist()}


def train(agent, race, args, path):
    horizon, gamma, trace = 64, 0.998, 0.95
    n, device = race.n, race.device
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.rate, eps=1e-5)
    keep = {'obs': (OBSERVATIONS,), 'action': (4,), 'logp': (), 'value': (), 'reward': (), 'stop': (), 'next': ()}
    data = {k: torch.zeros(horizon, n, *shape, device=device) for k, shape in keep.items()}
    began, best = time.time(), None
    for it in range(1, args.iterations + 1):
        crashes = gates = 0
        with torch.no_grad():
            for t in range(horizon):
                obs = race.observe()
                policy = agent.policy(obs)
                action = policy.sample()
                reward, crashed, timeout, passed, _ = race.step(action)
                after = agent.value(race.observe())
                stop = crashed | timeout
                for key, value in (('obs', obs), ('action', action), ('logp', policy.log_prob(action).sum(1)),
                                   ('value', agent.value(obs)), ('reward', 0.1 * reward), ('stop', stop.float()),
                                   ('next', after * ~crashed)):
                    data[key][t] = value
                race.restart(stop)
                crashes, gates = crashes + crashed.sum(), gates + passed.sum()
            advantage, running = torch.zeros(horizon, n, device=device), 0
            for t in reversed(range(horizon)):
                error = data['reward'][t] + gamma * data['next'][t] - data['value'][t]
                running = error + gamma * trace * (1 - data['stop'][t]) * running
                advantage[t] = running
            goal = advantage + data['value']
        flat = {k: v.flatten(0, 1) for k, v in data.items()}
        flat_advantage, flat_goal = advantage.flatten(), goal.flatten()
        for group in optimizer.param_groups:
            group['lr'] = args.rate * (1 - 0.9 * it / args.iterations)
        divergence = torch.zeros((), device=device)
        for _ in range(4):
            for rows in torch.randperm(horizon * n, device=device).chunk(8):
                policy = agent.policy(flat['obs'][rows])
                logp = policy.log_prob(flat['action'][rows]).sum(1)
                ratio, gain = (logp - flat['logp'][rows]).exp(), flat_advantage[rows]
                gain = (gain - gain.mean()) / (gain.std() + 1e-8)
                loss = -torch.min(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()
                loss = loss + 0.5 * nn.functional.smooth_l1_loss(agent.value(flat['obs'][rows]), flat_goal[rows])
                loss = loss - args.explore * agent.log_std.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Sendiri-sendiri: gradien penilai jauh lebih besar dan akan menghentikan pengendali
                nn.utils.clip_grad_norm_([*agent.pilot.parameters(), agent.log_std], 0.5)
                nn.utils.clip_grad_norm_(agent.critic.parameters(), 0.5)
                optimizer.step()
                divergence = (flat['logp'][rows] - logp).mean().detach()
        if it % 50 == 0 or it == args.iterations:
            seconds = n * horizon * PERIOD
            result = test(agent.pilot, race.s, device)
            result = {k: round(v, 3) if isinstance(v, float) else v for k, v in result.items()}
            print(f'{it:5d}  {time.time() - began:5.0f} s  gate/detik {gates / seconds:.2f}  tabrakan/detik '
                  f'{crashes / seconds:.3f}  acak {agent.spread().mean():.2f}  kl {divergence:.3f}  '
                  f'{result}', flush=True)
            score = (round(result['lolos'], 1), -(result['waktu'] or 1e9))
            if best is None or score >= best:
                best = score
                torch.save({'agent': agent.state_dict(), 'settings': vars(race.s), 'result': result}, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', default='pilot')
    parser.add_argument('--base', type=Path, help='lanjutkan dari bobot ini')
    parser.add_argument('--test', action='store_true', help='ukur bobot --name tanpa melatih')
    parser.add_argument('--iterations', type=int, default=600)
    parser.add_argument('--drones', type=int, default=4096)
    parser.add_argument('--rate', type=float, default=5e-4)
    parser.add_argument('--explore', type=float, default=0.001)
    parser.add_argument('--speed', type=float, default=99.0, help='m/s, kemajuan lebih cepat tidak dihargai')
    parser.add_argument('--opening', type=float, default=0.35, help='meter dari tengah gate yang dianggap lolos')
    parser.add_argument('--spread', type=float, default=0.3, help='pengacakan sifat drone, 0.3 = 30%%')
    parser.add_argument('--tilt', type=float, default=45.0, help='derajat, kamera mendongak')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    if device == 'cuda':
        for name in ('step', 'observe', 'restart'):     # sekitar 4x lebih cepat
            setattr(Race, name, torch.compile(getattr(Race, name)))
    settings = Settings(args.speed, args.opening, args.spread, args.tilt)
    path = PROJECT / 'runs/pilot' / f'{args.name}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    agent = Agent().to(device)
    source = path if args.test else args.base
    if source:
        agent.load_state_dict(torch.load(PROJECT / source, map_location=device)['agent'])
        agent.log_std.data.clamp_(min=-1.9)     # berani mencoba lagi
    if not args.test:
        train(agent, Race(args.drones, settings, device), args, path)
        agent.load_state_dict(torch.load(path, map_location=device)['agent'])
    print(json.dumps(test(agent.pilot, settings, device)))
    print(path)


if __name__ == '__main__':
    main()
