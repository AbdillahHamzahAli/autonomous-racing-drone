"""Mencari sudut gate dengan teliti di topeng GateNet, seperti QuAdGate di paper MonoRace.

Perkiraan pose dan peta gate menentukan bagian gambar yang dibaca (View) dan letak kira-kira tiap sudut. Letak telitinya
adalah perpotongan garis tepi topeng.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .gatenet import SIZE

INNER, OUTER, DEPTH = 1.5, 2.7, 0.2     # lubang, sisi luar, dan tebal bingkai, meter
SIDES = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])     # kanan dan atas: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah
MAX_DISTANCE = 30.0
MIN_FACING = 0.25       # kosinus; gate yang dilihat terlalu miring dilewati
REACH = 5               # piksel dari sudut ke titik yang diperiksa isinya
MAX_SHIFT = 60          # piksel antara perkiraan dan sudut yang ditemukan
TOLERANCE = 3.0         # piksel, sesudah semua perkiraan digeser, diputar, dan diperbesar bersama


@dataclass(frozen=True)
class View:
    """Kamera lurus maya yang menghadap gate dan tegak terhadap lantai, SIZE x SIZE piksel."""
    rotation: np.ndarray     # optik -> dunia
    focal: float

    def project(self, points, position):
        p = (np.asarray(points) - position) @ self.rotation
        return self.focal * p[..., :2] / p[..., 2:] + SIZE / 2

    def directions(self):
        """Arah tiap piksel di frame optik."""
        line = (np.arange(SIZE, dtype=np.float32) + 0.5 - SIZE / 2) / np.float32(self.focal)
        x, y = np.meshgrid(line, line)
        return np.stack([x, y, np.ones_like(x)], -1)

    def cut(self, image, camera, cam_rot):
        """Bagian gambar kamera yang terlihat dari sini. Di luar gambar menjadi hitam."""
        pixels = camera.pixels(self.directions() @ (self.rotation.T @ cam_rot).astype(np.float32)) - 0.5
        return cv2.remap(image, pixels[..., 0].astype(np.float32), pixels[..., 1].astype(np.float32), cv2.INTER_LINEAR)


def corner_points(gate, position):
    """Titik 3D delapan sudut yang tampak dari `position`: 4 sudut lubang lalu 4 sudut luar, urutan menurut gambar.

    Bingkai setebal 20 cm, jadi tepi yang tampak berasal dari muka depan atau belakang, tergantung arah pandang.
    """
    offset = gate.center - position
    ahead = offset @ gate.normal
    right = gate.right if ahead > 0 else -gate.right
    ahead = max(abs(ahead), DEPTH)
    points = []
    for size, pick in ((INNER, np.min), (OUTER, np.max)):
        for side in SIDES:
            edge = side * (size / 2) + [offset @ right, offset[2]]
            slope = side * pick([side * edge / (ahead + d) for d in (-DEPTH / 2, DEPTH / 2)], axis=0)
            lateral = slope * ahead
            points.append(position + ahead * (gate.normal if offset @ gate.normal > 0 else -gate.normal)
                          + lateral[0] * right + [0, 0, lateral[1]])
    return np.array(points)


def visible_gates(gates, camera, cam_pos, cam_rot):
    """Nomor gate yang pusatnya ada di gambar dan tidak terlalu miring, dari yang terdekat."""
    found = []
    for k, gate in enumerate(gates):
        offset = gate.center - cam_pos
        distance = np.linalg.norm(offset)
        if not 0.8 < distance < MAX_DISTANCE or abs(offset @ gate.normal) < MIN_FACING * distance:
            continue
        if camera.inside(camera.project([gate.center], cam_pos, cam_rot)).all():
            found.append((distance, k))
    return [k for _, k in sorted(found)]


def aim(gates, camera, cam_pos):
    """View yang memuat semua gate ini, atau None kalau terlalu lebar untuk kamera lurus."""
    points = np.concatenate([gate.corners(OUTER) for gate in gates]) - cam_pos
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    forward = points.mean(0)
    forward /= np.linalg.norm(forward)
    if abs(forward[2]) > 0.95:
        return None
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward], 1)
    local = points @ rotation
    if local[:, 2].min() < math.cos(math.radians(65)):
        return None
    extent = np.abs(local[:, :2] / local[:, 2:]).max()
    return View(rotation, min(0.8 * SIZE / 2 / extent, 1.5 * camera.focal))


def crossings(mask):
    """Perpotongan garis tepi topeng: titik (n, 2), arah mendatar, dan arah tegak."""
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 0.8, 0.8, 25.0, 30.0).detect(mask)[0]
    if lines is None:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2))
    a, b = lines[:, 0, :2].astype(float) + 0.5, lines[:, 0, 2:].astype(float) + 0.5
    flat = np.abs(b - a)[:, 0] > np.abs(b - a)[:, 1]
    turned = np.where(flat, a[:, 0] > b[:, 0], a[:, 1] > b[:, 1])[:, None]      # semua garis ke kanan atau ke bawah
    a, b = np.where(turned, b, a), np.where(turned, a, b)
    long = np.linalg.norm(b - a, axis=1) > 5
    (p, u), (q, v) = ((a[m & long], (b - a)[m & long]) for m in (flat, ~flat))
    det = u[:, None, 0] * v[None, :, 1] - u[:, None, 1] * v[None, :, 0]
    det = np.where(np.abs(det) < 1e-6, np.nan, det)
    gap = q[None] - p[:, None]
    s = (gap[..., 0] * v[None, :, 1] - gap[..., 1] * v[None, :, 0]) / det     # 0..1 = di dalam garis
    t = (gap[..., 0] * u[:, None, 1] - gap[..., 1] * u[:, None, 0]) / det
    i, j = np.nonzero((np.abs(s - 0.5) < 5 / 6) & (np.abs(t - 0.5) < 5 / 6))      # garis dipanjangkan 5/3 kali
    unit = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in (u, v)]
    return p[i] + s[i, j, None] * u[i], unit[0][i], unit[1][j]


def find_corners(mask, priors):
    """priors (n, 8, 2): perkiraan sudut tiap gate di topeng. Hasil sebentuk itu; NaN = tidak ditemukan."""
    found = np.full(priors.shape, np.nan)
    points, u, v = crossings(mask)
    if not len(points):
        return found
    # Isi topeng di empat sisi titik, urutan SIDES. Sudut lubang: hanya sisi ke dalam yang kosong; sudut luar: kebalikannya
    around = np.rint(points[None] + REACH * (SIDES[:, None, :1] * u - SIDES[:, None, 1:] * v) - 0.5).astype(int)
    ok = ((around >= 0) & (around < SIZE)).all((0, 2))
    around = around.clip(0, SIZE - 1)
    filled = (mask[around[..., 1], around[..., 0]] > 127).T
    source, target, where = [], [], []
    for g, corners in enumerate(priors):
        for k, prior in enumerate(corners):
            inward = np.arange(4) == (k + 2) % 4
            same = ok & (filled == (~inward if k < 4 else inward)).all(1)
            for m in np.nonzero(same & (np.linalg.norm(points - prior, axis=1) < MAX_SHIFT))[0]:
                source.append(prior)
                target.append(points[m])
                where.append((g, k))
    if len(source) < 3:
        return found
    source, target = np.array(source), np.array(target)
    matrix, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=TOLERANCE * 2)
    if matrix is None or not 0.6 < math.hypot(*matrix[:, 0]) < 1.6:
        return found
    error = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    for m in np.argsort(-error):        # yang paling cocok ditulis terakhir
        if error[m] < TOLERANCE * 2:
            found[where[m]] = target[m]
    return found if np.isfinite(found[..., 0]).sum() >= 3 else np.full(priors.shape, np.nan)
