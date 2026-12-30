"""Kamera -> GateNet -> sudut gate di gambar. Dijalankan dengan Python di /opt/yolo.

Perkiraan pose dari neural_racer menentukan bagian gambar yang dibaca. Hasilnya kembali ke sana untuk mengoreksi
perkiraan itu.
"""
import cv2
from geometry_msgs.msg import Point32, PolygonStamped, PoseStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
import torch

from .gate_detector import IMAGE_QOS, PoseHistory
from .gate_pose import load_camera
from .gatenet import SIZE, load_gatenet
from .geometry import quat_to_matrix
from .quadgate import aim, corner_points, find_corners, visible_gates
from .track import load_track

CORNERS = 8     # per gate
COLORS = ((0, 255, 0), (0, 200, 255))      # BGR: lubang, sisi luar


def read_corners(net, image, camera, gates, position, rotation):
    """Sudut (gate, 8, 2) dalam piksel kamera; NaN = tidak ditemukan. image = BGR, pose kamera = perkiraan.

    Tiap gate mendapat potongan gambarnya sendiri, supaya gate yang jauh tidak mengecil karena gate yang dekat.
    """
    found = np.full((len(gates), CORNERS, 2), np.nan)
    views = {k: view for k, gate in enumerate(gates) if (view := aim([gate], camera, position))}
    if not views:
        return found
    crops = np.stack([view.cut(image, camera, rotation) for view in views.values()])
    batch = torch.from_numpy(crops).to(next(net.parameters()).device).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad(), torch.autocast('cuda'):
        masks = (net(batch)[:, 0] > 0).byte().mul(255).cpu().numpy()
    for (k, view), mask in zip(views.items(), masks):
        prior = view.project(corner_points(gates[k], position), position)
        corners = find_corners(mask, prior[None])[0]
        rays = np.concatenate([(corners - SIZE / 2) / view.focal, np.ones((CORNERS, 1))], -1)
        found[k] = camera.pixels(rays @ view.rotation.T @ rotation)
    return found


def draw_corners(image, numbers, corners):
    """Salinan gambar dengan sudut yang ditemukan, garis antara sudut yang bersebelahan, dan nomor gate."""
    canvas = image.copy()
    for number, found in zip(numbers, corners):
        for square, color in zip((found[:4], found[4:]), COLORS):
            for a, b in zip(square, np.roll(square, -1, 0)):
                if np.isfinite([a, b]).all():
                    cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), color, 1)
            for u, v in square[np.isfinite(square[:, 0])]:
                cv2.circle(canvas, (int(u), int(v)), 3, color, -1)
        seen = found[np.isfinite(found[:, 0])]
        if len(seen):
            u, v = seen.min(0)
            cv2.putText(canvas, f'gate {number}', (max(int(u), 0), max(int(v) - 8, 12)), 0, 0.5, COLORS[0], 1, cv2.LINE_AA)
    return canvas


class CornerFinder(Node):
    def __init__(self):
        super().__init__('corner_finder')
        cv2.setNumThreads(2)
        self.camera = load_camera(self.declare_parameter('camera', '').value)
        self.gates = load_track(self.declare_parameter('track', '').value).gates
        self.net = load_gatenet(self.declare_parameter('weights', '').value)
        blank = np.zeros((self.camera.height, self.camera.width, 3), np.uint8)
        for _ in range(5):      # pemanasan: gambar pertama jauh lebih lambat
            read_corners(self.net, blank, self.camera, self.gates[:1], self.gates[0].center - [5.0, 0, 0], np.eye(3))
        self.history = PoseHistory()
        self.pub = self.create_publisher(PolygonStamped, 'gate_corners', 10)
        self.debug_pub = self.create_publisher(Image, 'camera/detections', 1)
        self.create_subscription(PoseStamped, 'estimated_pose', self.on_pose, qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/image', self.on_image, IMAGE_QOS)
        self.get_logger().info('GateNet siap')

    def on_pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        self.history.add(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, [p.x, p.y, p.z], [q.w, q.x, q.y, q.z])

    def on_image(self, msg):
        image = np.ascontiguousarray(np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)[:, :, ::-1])
        near, corners = [], []
        pose = self.history.at(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        if pose is not None:
            near, corners = self.find(msg.header, image, pose)
        if self.debug_pub.get_subscription_count():     # sesudah sudut terkirim, supaya tidak menambah keterlambatan
            self.debug_pub.publish(Image(header=msg.header, height=msg.height, width=msg.width, encoding='bgr8',
                                         step=msg.width * 3, data=draw_corners(image, near, corners).tobytes()))

    def find(self, header, image, pose):
        cam_pos, cam_rot = self.camera.pose_in_world(pose[0], quat_to_matrix(pose[1]))
        near = visible_gates(self.gates, self.camera, cam_pos, cam_rot)[:2]
        corners = read_corners(self.net, image, self.camera, [self.gates[k] for k in near], cam_pos, cam_rot)
        out = PolygonStamped(header=header)     # x, y = piksel; z = nomor gate x 8 + nomor sudut
        for gate, found in zip(near, corners):
            out.polygon.points += [Point32(x=float(u), y=float(v), z=float(gate * CORNERS + k))
                                   for k, (u, v) in enumerate(found) if np.isfinite(u)]
        self.pub.publish(out)
        return near, corners


def main():
    rclpy.init()
    try:
        rclpy.spin(CornerFinder())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
