"""Urutan gate: memilih gate berikutnya dan mendeteksi gate yang sudah dilewati."""
import math

import numpy as np

from .geometry import wrap
from .track import Gate

STACK_RADIUS = 1.0   # gate sedekat ini secara mendatar dianggap satu tumpukan, meter


class Course:
    """Lap pertama: gate terdekat di depan. Lap berikutnya: urutan yang sama seperti lap pertama.

    Gate bertumpuk: jika lubang atas dilewati lebih dulu, berikutnya lubang di bawahnya dari arah sebaliknya (split-S).

    ordered: id dan arah gate sudah mengikuti lintasan (dari file atau petunjuk), jadi urutannya 0, 1, 2, ... tanpa menebak.
    """

    def __init__(self, gate_count, laps, ordered=False):
        self.gate_count = gate_count
        self.laps = laps
        self.ordered = ordered
        self.passed = []   # id gate sesuai urutan dilewati
        self.yaws = {}     # id gate -> arah terbang yang direncanakan atau sudah diterbangkan

    @property
    def finished(self):
        return len(self.passed) >= self.gate_count * self.laps

    def oriented(self, gate_id, gate):
        """Gate dengan arah terbang yang direncanakan. Arah di peta bisa terbalik karena dilihat dari belakang."""
        return facing(gate, _direction(self.yaws[gate_id])) if gate_id in self.yaws else gate

    def upcoming(self, gates, position, heading, count=3, committed=None):
        """Daftar (id, gate) berikutnya, paling banyak `count`. `committed` = target yang tidak boleh diganti."""
        remaining = self.gate_count * self.laps - len(self.passed)
        result = []
        origin = np.asarray(position, float)
        forward = np.asarray(heading, float)
        while len(result) < min(count, remaining):
            sequence = self.passed + [gate_id for gate_id, _ in result]
            if not result and committed in gates:
                nxt = committed
            elif self.ordered:
                nxt = len(sequence) % self.gate_count
                if nxt not in gates:
                    break
            elif len(sequence) >= self.gate_count:
                nxt = sequence[len(sequence) - self.gate_count]
                if nxt not in gates:
                    break
            else:
                nxt = self._opening_below(gates, sequence)
                if nxt is not None:
                    toward = -self.oriented(sequence[-1], gates[sequence[-1]]).normal
                else:
                    nxt = self._nearest_in_front(gates, sequence, origin, forward)
                    if nxt is None:
                        break
                    toward = gates[nxt].center - origin
                self.yaws[nxt] = facing(gates[nxt], toward).yaw
            gate = self.oriented(nxt, gates[nxt])
            result.append((nxt, gate))
            origin, forward = gate.center, gate.normal
        return result

    @staticmethod
    def _opening_below(gates, sequence):
        """Lubang yang belum dilewati tepat di bawah gate terakhir."""
        if not sequence or sequence[-1] not in gates:
            return None
        top = gates[sequence[-1]].center
        for gate_id, gate in gates.items():
            offset = gate.center - top
            if gate_id not in sequence and offset[2] < 0 and np.linalg.norm(offset[:2]) < STACK_RADIUS:
                return gate_id
        return None

    @staticmethod
    def _nearest_in_front(gates, exclude, origin, forward):
        ahead = {}
        for gate_id, gate in gates.items():
            offset = gate.center - origin
            # Jarak 3D: gate tepat di atas atau di bawah (bertumpuk) tidak dihitung ada di depan
            if gate_id not in exclude and offset[:2] @ forward[:2] >= 0.2 * np.linalg.norm(offset):
                ahead[gate_id] = offset
        if not ahead:
            return None
        nearest = min(ahead.values(), key=lambda offset: np.linalg.norm(offset[:2]))
        # Gate bertumpuk sama jauhnya, jadi pilih yang ketinggiannya paling dekat
        stack = [i for i, offset in ahead.items() if np.linalg.norm((offset - nearest)[:2]) < STACK_RADIUS]
        return min(stack, key=lambda i: abs(ahead[i][2]))


def _direction(yaw):
    return np.array([math.cos(yaw), math.sin(yaw), 0.0])


def facing(gate, toward):
    """Gate yang sama, dilewati searah `toward`."""
    return gate if gate.normal @ toward >= 0 else Gate(gate.center, wrap(gate.yaw + math.pi))


def crossing_offset(gate, before, after):
    """Jika before->after menembus bidang gate searah, kembalikan (offset kanan, offset atas) dari pusat."""
    d0, d1 = ((np.asarray(p) - gate.center) @ gate.normal for p in (before, after))
    if not (d0 < 0 <= d1):
        return None
    hit = np.asarray(before) + (np.asarray(after) - before) * (-d0 / (d1 - d0)) - gate.center
    return float(hit @ gate.right), float(hit[2])
