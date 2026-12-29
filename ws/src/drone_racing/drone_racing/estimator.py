"""Posisi, kecepatan, dan sikap drone dari sudut gate dan IMU, tanpa GPS: filter Kalman seperti di paper MonoRace.

Gambar selalu datang terlambat. Filter disimpan pada waktu gambar terakhir dan dikoreksi di sana; keadaan sekarang
didapat dengan memajukannya memakai data IMU yang datang sesudah gambar itu.
"""
from collections import deque
import math

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.8])      # sama dengan gravitasi world Gazebo
ACCEL_NOISE = 0.05          # m/s2 per akar Hz; sengaja lebih besar dari sensor karena getaran dan pembulatan waktu
GYRO_NOISE = 0.003          # rad/s per akar Hz
ACCEL_DRIFT, GYRO_DRIFT = 0.01, 0.0005
PIXEL_NOISE = 1.0           # piksel kamera
GATE_LIMIT = 16.0           # jarak kuadrat (dalam simpangan baku) sebelum sebuah sudut dianggap salah
POS, VEL, ATT, ACC, GYR = (slice(k, k + 3) for k in range(0, 15, 3))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def turn(vector):
    """Vektor putaran (rad) -> matriks rotasi."""
    angle = np.linalg.norm(vector)
    K = skew(vector)
    if angle < 1e-8:
        return np.eye(3) + K
    return np.eye(3) + math.sin(angle) / angle * K + (1 - math.cos(angle)) / angle ** 2 * K @ K


class Estimator:
    """Titik yang diikuti adalah base_link, tempat IMU. Sikap: rotasi badan (FLU) -> dunia (ENU)."""

    def __init__(self, camera, t, position, rotation, sigma=(0.1, 0.05, 0.03, 0.1, 0.01)):
        self.camera, self.t = camera, t
        self.pos, self.vel, self.rot = np.array(position, float), np.zeros(3), np.array(rotation, float)
        self.accel_bias, self.gyro_bias = np.zeros(3), np.zeros(3)
        self.P = np.diag(np.repeat(np.square(sigma), 3))
        self.imu = deque()       # (waktu, percepatan, laju putar) sesudah self.t

    def add_imu(self, t, accel, gyro):
        """Pengukuran berlaku dari cap waktu sebelumnya sampai t."""
        if t > (self.imu[-1][0] if self.imu else self.t):
            self.imu.append((t, np.array(accel, float), np.array(gyro, float)))

    def _advance(self, pos, vel, rot, accel, gyro, dt):
        force = rot @ turn((gyro - self.gyro_bias) * dt / 2) @ (accel - self.accel_bias)
        new = vel + (force + GRAVITY) * dt
        return pos + (vel + new) / 2 * dt, new, rot @ turn((gyro - self.gyro_bias) * dt)

    def _predict(self, accel, gyro, dt):
        F = np.eye(15)
        F[POS, VEL] = np.eye(3) * dt
        F[VEL, ATT] = -self.rot @ skew(accel - self.accel_bias) * dt
        F[VEL, ACC] = -self.rot * dt
        F[ATT, ATT] = turn(-(gyro - self.gyro_bias) * dt)
        F[ATT, GYR] = -np.eye(3) * dt
        noise = np.repeat(np.square([0.0, ACCEL_NOISE, GYRO_NOISE, ACCEL_DRIFT, GYRO_DRIFT]), 3) * dt
        self.P = F @ self.P @ F.T + np.diag(noise)
        self.pos, self.vel, self.rot = self._advance(self.pos, self.vel, self.rot, accel, gyro, dt)

    def advance_to(self, t):
        """Majukan filter ke waktu gambar. False kalau gambar lebih tua dari koreksi terakhir atau IMU belum sampai."""
        if t < self.t or not self.imu or self.imu[-1][0] < t - 1e-6:
            return False
        while self.t < t - 1e-6:
            end, accel, gyro = self.imu[0]
            until = min(end, t)
            self._predict(accel, gyro, until - self.t)
            self.t = until
            if end <= t + 1e-6:
                self.imu.popleft()
        return True

    def camera_pose(self):
        return self.camera.pose_in_world(self.pos, self.rot)

    def correct(self, points, pixels):
        """Koreksi pada waktu filter. points (n, 3) = sudut di peta gate, pixels (n, 2) = letaknya di gambar.

        Hasil: berapa sudut yang dipakai.
        """
        camera = self.camera
        body = (np.asarray(points) - self.pos) @ self.rot
        optical = (body - camera.offset) @ camera.body_from_optical
        expected = camera.pixels(optical)
        slope = np.stack([(camera.pixels(optical + 1e-5 * axis) - expected) / 1e-5 for axis in np.eye(3)], -1)
        slope = slope @ camera.body_from_optical.T
        H, error = np.zeros((len(body), 2, 15)), np.asarray(pixels) - expected
        H[:, :, POS] = -slope @ self.rot.T
        H[:, :, ATT] = slope @ np.array([skew(b) for b in body])
        R = np.eye(2) * PIXEL_NOISE ** 2
        good = np.isfinite(error).all(1)
        for k in np.nonzero(good)[0]:
            good[k] = error[k] @ np.linalg.solve(H[k] @ self.P @ H[k].T + R, error[k]) < GATE_LIMIT
        if not good.any():
            return 0
        H, error = H[good].reshape(-1, 15), error[good].ravel()
        K = np.linalg.solve(H @ self.P @ H.T + np.eye(len(H)) * PIXEL_NOISE ** 2, H @ self.P).T
        change = K @ error
        left = np.eye(15) - K @ H
        self.P = left @ self.P @ left.T + K @ K.T * PIXEL_NOISE ** 2
        self.pos, self.vel = self.pos + change[POS], self.vel + change[VEL]
        self.rot = self.rot @ turn(change[ATT])
        self.accel_bias, self.gyro_bias = self.accel_bias + change[ACC], self.gyro_bias + change[GYR]
        return int(good.sum())

    def now(self):
        """Posisi, kecepatan, sikap, dan laju putar badan pada data IMU terakhir."""
        t, pos, vel, rot, rate = self.t, self.pos, self.vel, self.rot, np.zeros(3)
        for end, accel, gyro in self.imu:
            pos, vel, rot = self._advance(pos, vel, rot, accel, gyro, end - t)
            t, rate = end, gyro - self.gyro_bias
        return pos, vel, rot, rate
