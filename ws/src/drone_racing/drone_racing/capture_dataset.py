"""Membuat dataset YOLO-pose dari Gazebo. Label dihitung dari posisi gate, tanpa pelabelan manual.

Tiap world punya susunan gate (sebagian bertumpuk), warna, tanah, dan pencahayaan acak. World untuk `val` tidak pernah
dipakai di `train`.

--arena: gate ungu dengan letak acak di dalam aula sim/worlds/arena.sdf, bukan susunan lintasan a2rl.
"""
import argparse
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import Pose
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import ControlWorld, SetEntityPose
from sensor_msgs.msg import Image

from .gate_pose import load_camera
from .make_world import gate_sdf, renamed_world, scenery_sdf, world_sdf
from .track import Gate

INNER, BAR, DEPTH = 1.5, 0.25, 0.12
STACKED = 0.35   # peluang sebuah gate punya pasangan yang menempel di atasnya
ARENA_BAR, ARENA_DEPTH = 0.6, 0.2
ARENA_LOW, ARENA_HIGH = np.array([-7.0, -20.0]), np.array([86.0, 4.0])   # daerah gate; dinding 3 m di luarnya
STEP = 0.004   # langkah fisika world, detik


def random_world(rng):
    gates = []
    while len(gates) < rng.integers(4, 8):
        center = np.array([*rng.uniform(-12, 12, 2), rng.uniform(1.2, 3.2)])
        if all(np.linalg.norm(center[:2] - g.center[:2]) > 4.0 for g in gates):
            yaw, stacked = rng.uniform(-math.pi, math.pi), rng.random() < STACKED
            if stacked:
                center[2] = rng.uniform(1.1, 1.6)
                gates.append(Gate(center + [0, 0, INNER + 2 * BAR], yaw))
            gates.append(Gate(center, yaw))
    body = ''
    for i, gate in enumerate(gates):
        color = np.clip(np.array([1.0, 0.33, 0.02]) * rng.uniform(0.6, 1.1) + rng.uniform(-0.08, 0.08, 3), 0, 1)
        body += gate_sdf(f'gate_{i}', gate, INNER, BAR, DEPTH, color)
    body += scenery_sdf(gates, rng, count=int(rng.integers(5, 25)))
    body += '<include><uri>model://capture_camera</uri><name>capture_camera</name><pose>0 0 2 0 0 0</pose></include>'
    sun_dir = [*rng.uniform(-0.8, 0.8, 2), -rng.uniform(0.4, 1.0)]
    base = rng.uniform(0.2, 0.7)
    sdf = world_sdf(body, ground=np.clip(base + rng.uniform(-0.12, 0.12, 3), 0, 1), sky=rng.uniform(0.35, 1.0, 3),
                    ambient=round(rng.uniform(0.25, 0.8), 2), sun=round(rng.uniform(0.4, 1.0), 2),
                    sun_dir=sun_dir, name='capture')
    return gates, sdf


def random_arena(rng, sdf):
    """Aula arena.sdf dengan gate di tempat acak. Gate atas tergantung tepat di atas gate bawah."""
    gates, body = [], ''
    while len(gates) < 14:
        center = np.array([*rng.uniform(ARENA_LOW, ARENA_HIGH), INNER / 2 + ARENA_BAR + 0.1])
        if any(np.linalg.norm(center[:2] - g.center[:2]) < 5.0 for g in gates):
            continue
        yaw = rng.uniform(-math.pi, math.pi)
        stack = [('arena_gate', center)]
        if rng.random() < STACKED:
            stack.append(('arena_gate_atas', center + [0, 0, INNER + 2 * ARENA_BAR]))
        for model, position in stack:
            body += f'<include><name>gate_{len(gates)}</name><uri>model://{model}</uri>' \
                    f'<pose>{" ".join(f"{v:.4f}" for v in position)} 0 0 {yaw:.5f}</pose></include>'
            gates.append(Gate(position, yaw))
    body += '<include><uri>model://capture_camera</uri><name>capture_camera</name><pose>0 0 2 0 0 0</pose></include>'
    sdf = re.sub(r'<include>(?:(?!</include>).)*model://arena_gate.*?</include>', '', sdf, flags=re.DOTALL)
    ambient, lamp = rng.uniform(0.5, 1.0), rng.uniform(0.8, 2.0)   # Gazebo menolak ambient di atas 1
    sdf = re.sub(r'<ambient>.*?</ambient>', f'<ambient>{ambient:.2f} {ambient:.2f} {ambient:.2f} 1</ambient>', sdf)
    sdf = re.sub(r'<intensity>.*?</intensity>', f'<intensity>{lamp:.2f}</intensity>', sdf)
    return gates, renamed_world(sdf, 'capture').replace('</world>', body + '</world>')


def random_arena_view(gates, rng):
    """Seperti random_view, tetapi di dalam aula dan lebih sering miring seperti saat balapan."""
    while True:
        pos, rpy = random_view(gates, rng, roll=0.35)
        if (pos[:2] > ARENA_LOW - 2).all() and (pos[:2] < ARENA_HIGH + 2).all():
            return pos, rpy


def random_view(gates, rng, roll=0.2):
    """Posisi dan rotasi FLU kamera: kira-kira menghadap salah satu gate, seperti saat terbang."""
    gate = gates[rng.integers(len(gates))]
    side = rng.choice([-1, 1])
    angle = gate.yaw + (0 if side > 0 else math.pi) + rng.uniform(-1.0, 1.0)
    dist = rng.uniform(1.0, 15.0)
    pos = gate.center - dist * np.array([math.cos(angle), math.sin(angle), 0])
    pos[2] = np.clip(gate.center[2] + rng.normal(0, 0.6), 0.4, 4.5)
    to_gate = gate.center - pos
    yaw = math.atan2(to_gate[1], to_gate[0]) + rng.normal(0, 0.3)
    pitch = -math.atan2(to_gate[2], np.linalg.norm(to_gate[:2])) + rng.normal(0, 0.18)
    return pos, np.array([rng.normal(0, roll), pitch, yaw])


def rpy_matrix(rpy):
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rpy_quaternion(rpy):
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.array(rpy) / 2), np.sin(np.array(rpy) / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def hidden(points, others, cam_pos, bar):
    """Titik mana yang tertutup bingkai gate lain yang lebih dekat ke kamera."""
    result = np.zeros(len(points), bool)
    for other in others:
        rays = points - cam_pos
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (other.center - cam_pos) @ other.normal / (rays @ other.normal)
        hit = cam_pos + t[:, None] * rays - other.center
        reach = np.maximum(np.abs(hit @ other.right), np.abs(hit[:, 2]))
        result |= (t > 0) & (t < 0.98) & (reach > INNER / 2) & (reach < INNER / 2 + bar)
    return result


def label_lines(gates, camera, cam_pos, cam_rot, bar=BAR, depth=DEPTH):
    """Satu baris per gate: kelas, kotak, lalu 4 sudut (x, y, terlihat), semuanya ternormalisasi."""
    lines = []
    scale = np.array([camera.width, camera.height])
    for gate in gates:
        offset = gate.center - cam_pos
        dist = np.linalg.norm(offset)
        if dist > 30 or abs(offset @ gate.normal) / dist < 0.12:
            continue
        if offset @ gate.normal < 0:    # dilihat dari belakang: urutan sudut mengikuti sisi kamera
            gate = Gate(gate.center, gate.yaw + math.pi)
        inner = camera.project(gate.corners(INNER), cam_pos, cam_rot)
        faces = np.concatenate([gate.corners(INNER + 2 * bar) + s * depth / 2 * gate.normal for s in (-1, 1)])
        outer = camera.project(faces, cam_pos, cam_rot)
        if not (np.isfinite(inner).all() and np.isfinite(outer).all()):
            continue
        others = [g for g in gates if np.linalg.norm(g.center - gate.center) > 0.01]
        visible = camera.inside(inner) & ~hidden(gate.corners(INNER), others, cam_pos, bar)
        if visible.sum() < 2:
            continue
        low, high = np.clip(outer.min(0), 0, scale) / scale, np.clip(outer.max(0), 0, scale) / scale
        size = high - low
        if (size * scale).min() < 6:
            continue
        values = [0, *((low + high) / 2), *size]
        for point, seen in zip(inner / scale, visible):
            values += [*point, 2] if seen else [0, 0, 0]
        lines.append(' '.join(f'{v:.6f}' if i else '0' for i, v in enumerate(values)))
    return lines


class Capture(Node):
    def __init__(self):
        super().__init__('capture_dataset')
        self.reset()
        self.create_subscription(Image, '/capture/image', lambda m: setattr(self, 'image', m), qos_profile_sensor_data)
        self.set_pose = self.create_client(SetEntityPose, '/world/capture/set_pose')
        self.control = self.create_client(ControlWorld, '/world/capture/control')

    def reset(self):
        self.image = None
        self.sim_time = 0.0

    def call(self, client, request, timeout=5.0):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        return future.done() and future.result() is not None and future.result().success

    def step(self, count):
        request = ControlWorld.Request()
        request.world_control.pause = True
        request.world_control.multi_step = count
        ok = self.call(self.control, request)
        self.sim_time += count * STEP if ok else 0.0
        return ok

    def stamp(self):
        return self.image.header.stamp.sec + self.image.header.stamp.nanosec * 1e-9 if self.image else -1.0

    def shoot(self, pos, rpy):
        """Pindahkan kamera, majukan simulasi, lalu ambil gambar yang pasti dibuat setelah pindah."""
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, pos)
        q = pose.orientation
        q.x, q.y, q.z, q.w = map(float, rpy_quaternion(rpy))
        moved_at = self.sim_time
        request = SetEntityPose.Request(entity=Entity(name='capture_camera', type=Entity.MODEL), pose=pose)
        if not self.call(self.set_pose, request) or not self.step(12):   # 12 x 4 ms > 2 periode kamera
            return None
        for _ in range(100):
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.stamp() > moved_at + 0.02:
                m = self.image
                return np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1]
        return None


def main():
    project = Path(os.environ.get('PROJECT_DIR', '/project'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arena', action='store_true', help='gate ungu di dalam aula arena.sdf')
    parser.add_argument('--output', type=Path, help='bawaan: data/gates atau data/gates_arena')
    parser.add_argument('--train', type=int, default=1600)
    parser.add_argument('--val', type=int, default=240)
    parser.add_argument('--per-world', type=int, default=40)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    args.output = args.output or project / ('data/gates_arena' if args.arena else 'data/gates')
    arena = (project / 'sim/worlds/arena.sdf').read_text() if args.arena else None
    view = random_arena_view if arena else random_view
    frame_size = (ARENA_BAR, ARENA_DEPTH) if arena else (BAR, DEPTH)
    if args.output.exists():
        if not (args.output / 'data.yaml').exists():
            parser.error(f'{args.output} sudah ada dan bukan dataset; pilih folder lain')
        shutil.rmtree(args.output)
    for split in ('train', 'val'):
        for kind in ('images', 'labels'):
            (args.output / kind / split).mkdir(parents=True)
    (args.output / 'data.yaml').write_text(
        f'path: {args.output}\ntrain: images/train\nval: images/val\nnames: {{0: gate}}\n'
        'kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\n')

    camera = load_camera(Path(get_package_share_directory('drone_racing')) / 'config/camera.yaml')
    optical = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    rng = np.random.default_rng(args.seed)
    rclpy.init()
    bridge = subprocess.Popen(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                               '/capture/image@sensor_msgs/msg/Image[gz.msgs.Image',
                               '/world/capture/set_pose@ros_gz_interfaces/srv/SetEntityPose',
                               '/world/capture/control@ros_gz_interfaces/srv/ControlWorld'],
                              start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    node = Capture()
    world_file = Path('/tmp/capture_world.sdf')
    try:
        for split, wanted in (('train', args.train), ('val', args.val)):
            done = 0
            while done < wanted:
                gates, sdf = random_arena(rng, arena) if arena else random_world(rng)
                world_file.write_text(sdf)
                gazebo = subprocess.Popen(['gz', 'sim', '-s', '-v1', str(world_file)], start_new_session=True)
                try:
                    node.reset()
                    ready = False
                    for _ in range(40):
                        if gazebo.poll() is not None:
                            raise RuntimeError(f'Gazebo berhenti, periksa {world_file}')
                        ready = node.control.wait_for_service(1.0) and node.step(12)
                        if ready:
                            break
                    # Beberapa render pertama lambat; buang hasilnya
                    ready = ready and any(node.shoot(*view(gates, rng)) is not None for _ in range(10))
                    failures = 0
                    for _ in range(min(args.per_world, wanted - done)):
                        pos, rpy = view(gates, rng)
                        frame = node.shoot(pos, rpy) if ready else None
                        if frame is None:
                            failures += 1
                            if failures > 3:
                                break
                            continue
                        name = f'{split}_{done:05d}'
                        cv2.imwrite(str(args.output / f'images/{split}/{name}.jpg'), frame,
                                    [cv2.IMWRITE_JPEG_QUALITY, 93])
                        lines = label_lines(gates, camera, pos, rpy_matrix(rpy) @ optical, *frame_size)
                        (args.output / f'labels/{split}/{name}.txt').write_text('\n'.join(lines))
                        done += 1
                finally:
                    if gazebo.poll() is None:
                        os.killpg(gazebo.pid, signal.SIGINT)
                    try:
                        gazebo.wait(10)
                    except subprocess.TimeoutExpired:
                        os.killpg(gazebo.pid, signal.SIGKILL)
                        gazebo.wait()
                print(f'{split}: {done}/{wanted}', flush=True)
    finally:
        os.killpg(bridge.pid, signal.SIGINT)
    print(f'Selesai: {args.output}')


if __name__ == '__main__':
    main()
