"""Petunjuk lintasan: urutan dan perkiraan kasar letak gate. Letak tepatnya tetap diukur kamera.

Dipakai di lintasan yang gate berikutnya sering bukan yang terdekat. Pembalap juga hafal lintasan sebelum lomba.
"""
import math

import numpy as np

from .course import facing
from .track import Gate

GRID = 1.0               # meter; ketelitian petunjuk
YAW_GRID = math.radians(15)
MAX_OFFSET = 3.0         # meter mendatar antara petunjuk dan gate yang diukur
MAX_HEIGHT_OFFSET = 1.2  # meter; lubang gate bertumpuk berjarak 2 m atau lebih


def coarse(gates):
    """Letak gate dibulatkan supaya drone tidak bisa terbang dari file lintasan saja."""
    return [Gate(np.round(g.center / GRID) * GRID, round(g.yaw / YAW_GRID) * YAW_GRID) for g in gates]


class HintedGates:
    """Mencocokkan gate di peta dengan petunjuk. Id gate = urutannya di lintasan."""

    def __init__(self, hints):
        self.hints = dict(enumerate(hints))
        self.measured = {}

    def update(self, mapped):
        """mapped: id peta -> Gate. Hasil: urutan -> Gate, dari ukuran kamera kalau sudah ada."""
        pairs = []
        for index, hint in self.hints.items():
            for map_id, gate in mapped.items():
                offset = gate.center - hint.center
                distance = np.linalg.norm(offset[:2])
                if distance < MAX_OFFSET and abs(offset[2]) < MAX_HEIGHT_OFFSET:
                    pairs.append((distance, index, map_id))
        used, found = set(), set()
        for _, index, map_id in sorted(pairs):
            if index not in found and map_id not in used:
                found.add(index)
                used.add(map_id)
                self.measured[index] = facing(mapped[map_id], self.hints[index].normal)
        return {**self.hints, **self.measured}
