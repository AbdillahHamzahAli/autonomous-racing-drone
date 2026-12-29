"""Membuat gambar Gazebo menyerupai kamera sungguhan.

Gazebo merender kamera lubang jarum yang sempurna. Node ini mengubahnya menjadi gambar lensa fisheye, lalu
(dengan realism:=camera) menambah blur gerak, derau sensor, dan keterlambatan. Posisi asli drone hanya dipakai untuk
menghitung arah blur dan tidak diteruskan ke sistem terbang.

Kamera lubang jarum tidak bisa melihat 90 derajat dari sumbunya. Untuk lensa selebar itu (Camera.wide) Gazebo merender
gambar fisheye langsung, dan node ini hanya menambah blur, derau, dan keterlambatan.
"""
from array import array
from collections import deque
from functools import lru_cache
import math

import cv2
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .gate_pose import load_camera
from .geometry import quat_to_matrix

SOURCE_WIDTH = 1440     # piksel; gambar Gazebo harus lebih besar karena lensa lubang jarum meregangkan tepi
EXPOSURE = 0.005        # detik
READ_NOISE = 2.0        # simpangan baku di daerah gelap, skala 0-255
SHOT_NOISE = 0.12       # tambahan varians per satuan terang
LATENCY = 0.03          # detik dari pemotretan sampai gambar diterima
MAX_SAMPLES = 8         # potongan waktu per gambar untuk blur


def source_view(camera):
    """Lebar, tinggi, dan focal kamera lubang jarum yang mencakup seluruh gambar lensa."""
    reach = camera.rays([camera.width, camera.height])[0]
    return SOURCE_WIDTH, round(SOURCE_WIDTH * camera.height / camera.width), SOURCE_WIDTH / 2 / reach


def sensor_sdf(camera, topic, rate):
    if camera.wide:
        return f'''<sensor name="fpv" type="wideanglecamera">
        <topic>{topic}</topic>
        <always_on>1</always_on>
        <update_rate>{rate}</update_rate>
        <camera>
          <horizontal_fov>{camera.width / camera.focal:.6f}</horizontal_fov>
          <image><width>{camera.width}</width><height>{camera.height}</height></image>
          <clip><near>0.02</near><far>200</far></clip>
          <lens>
            <type>equidistant</type>
            <scale_to_hfov>true</scale_to_hfov>
            <cutoff_angle>3.1415</cutoff_angle>
            <env_texture_size>1024</env_texture_size>
          </lens>
        </camera>
      </sensor>'''
    width, height, focal = source_view(camera)
    return f'''<sensor name="fpv" type="camera">
        <topic>{topic}</topic>
        <always_on>1</always_on>
        <update_rate>{rate}</update_rate>
        <camera>
          <horizontal_fov>{2 * math.atan(width / 2 / focal):.6f}</horizontal_fov>
          <image><width>{width}</width><height>{height}</height></image>
          <clip><near>0.02</near><far>200</far></clip>
        </camera>
      </sensor>'''


class Lens:
    def __init__(self, camera):
        self.camera = camera
        if not camera.wide:
            width, height, self.source_focal = source_view(camera)
            self.center = np.array([width / 2, height / 2])
        # Gazebo dan OpenCV: titik tengah piksel pertama ada di 0.5 menurut rumus proyeksi, tetapi 0 menurut remap
        u, v = np.meshgrid(np.arange(camera.width) + 0.5, np.arange(camera.height) + 0.5)
        self.directions = camera.directions(np.stack([u, v], axis=-1))
        self.map = self._source_pixels(self.directions)
        # Pergeseran piksel sumber per radian putaran kamera di tiap sumbu, untuk blur
        self.shift = [np.subtract(self._source_pixels(self.directions + 1e-3 * np.cross(self.directions, axis)),
                                  self.map) * 1e3 for axis in np.eye(3)]

    def _source_pixels(self, directions):
        """Arah di frame optik -> tempatnya di gambar Gazebo."""
        if self.camera.wide:
            pixels = self.camera.pixels(directions)
        else:
            pixels = directions[..., :2] / directions[..., 2:] * self.source_focal + self.center
        return tuple((pixels[..., k] - 0.5).astype(np.float32) for k in (0, 1))

    def view(self, source, rate=(0.0, 0.0, 0.0), exposure=0.0):
        """Gambar lewat lensa. rate = kecepatan sudut kamera (rad/s, frame optik) untuk blur selama exposure."""
        length = np.linalg.norm(rate) * exposure * self.camera.focal     # piksel
        samples = min(max(math.ceil(length), 1), MAX_SAMPLES)
        if samples == 1:
            return cv2.remap(source, *self.map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dx, dy = sum(np.float32(w) * shift for w, shift in zip(rate, self.shift))
        total = np.zeros((*dx.shape, 3), np.float32)
        for k in range(samples):
            t = np.float32(exposure * ((k + 0.5) / samples - 0.5))
            cv2.accumulate(cv2.remap(source, self.map[0] + t * dx, self.map[1] + t * dy, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE), total)
        return cv2.convertScaleAbs(total, alpha=1 / samples)


@lru_cache(1)
def noise_sheet(height, width):
    return cv2.randn(np.empty((height, width, 3), np.float32), 0, 1)


def add_noise(image, strength=1.0):
    """Derau sensor: bagian terang lebih berderau daripada bagian gelap."""
    levels = np.arange(256, dtype=np.float32)
    sigma = cv2.LUT(image, strength * np.sqrt(READ_NOISE ** 2 + SHOT_NOISE * levels))
    # Potongan acak dari selembar derau yang dibuat sekali: membuat derau baru terlalu lambat untuk 90 gambar per detik
    height, width = image.shape[:2]
    sheet = noise_sheet(height + 256, width + 256)
    y, x = np.random.randint(0, 256, 2)
    noise = sheet[y:y + height, x:x + width].copy()
    return cv2.add(image, cv2.multiply(noise, sigma), dtype=cv2.CV_8U)


def rotation_rate(R0, R1, dt):
    """Kecepatan sudut di frame badan dari dua sikap yang berdekatan."""
    D = R0.T @ R1
    return np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (2 * dt)


class CameraSim(Node):
    def __init__(self):
        super().__init__('camera_sim')
        self.lens = Lens(load_camera(self.declare_parameter('camera', '').value))
        self.effects = self.declare_parameter('effects', False).value
        self.waiting, self.ready = deque(), deque()
        self.last_pose = None      # (waktu, rotasi badan -> dunia)
        self.pub = self.create_publisher(Image, 'camera/image', 5)
        self.create_subscription(Image, 'camera/image_raw', self.on_image, 5)   # tanpa jaminan sampai, 10% gambar hilang
        if self.effects:
            self.create_subscription(Odometry, 'ground_truth', self.on_pose, qos_profile_sensor_data)

    def on_image(self, msg):
        if self.effects:
            self.waiting.append(msg)
        else:
            self.pub.publish(self.to_msg(msg, self.lens.view(self.pixels(msg))))

    def on_pose(self, msg):
        """Posisi asli datang 250 Hz, jadi sekaligus menjadi jam untuk keterlambatan."""
        now, q = seconds(msg), msg.pose.pose.orientation
        rotation = quat_to_matrix([q.w, q.x, q.y, q.z])
        previous, self.last_pose = self.last_pose, (now, rotation)
        if previous is None or now <= previous[0]:
            return
        body_rate = rotation_rate(previous[1], rotation, now - previous[0])
        while self.waiting and seconds(self.waiting[0]) <= now:
            raw = self.waiting.popleft()
            blurred = self.lens.view(self.pixels(raw), self.lens.camera.body_from_optical.T @ body_rate, EXPOSURE)
            self.ready.append((seconds(raw) + LATENCY, self.to_msg(raw, add_noise(blurred))))
        while self.ready and self.ready[0][0] <= now + 1e-6:
            self.pub.publish(self.ready.popleft()[1])

    @staticmethod
    def pixels(msg):
        return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)

    @staticmethod
    def to_msg(raw, image):
        height, width = image.shape[:2]
        return Image(header=raw.header, height=height, width=width, encoding=raw.encoding, step=width * 3,
                     data=array('B', image.tobytes()))


def seconds(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main():
    rclpy.init()
    try:
        rclpy.spin(CameraSim())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
