"""Lomba dengan pengendali jaringan saraf (pilot.py): lepas landas dengan PX4, lalu jaringan memerintah motor langsung.

Posisi drone diambil dari simulator, atau (by_camera) diperkirakan dari sudut gate di gambar dan IMU. PX4 memakai sensornya
sendiri untuk lepas landas dan mendarat.
"""
import math

from geometry_msgs.msg import PolygonStamped, PoseStamped
from nav_msgs.msg import Odometry
import numpy as np
from px4_msgs.msg import ActuatorMotors, OffboardControlMode
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Empty
import torch
import yaml

from . import drone, quad
from .camera_sim import seconds
from .corner_finder import CORNERS
from .estimator import Estimator
from .gate_pose import Camera
from .geometry import matrix_to_quat
from .messages import px4_topic
from .pilot import PERIOD, load_gates, load_pilot, observe
from .planner import plan_to_point
from .quadgate import corner_points
from .racer import Racer
from .track import load_track

BRAKING = 5.0       # m/s2, perlambatan rata-rata saat PX4 mengambil alih
MAX_HOVER = 8.0     # detik menunggu drone diam sebelum mendarat
MAX_BLIND = 0.1     # detik data IMU yang disimpan untuk gambar yang terlambat
TICKS = round(PERIOD / quad.STEP)      # pesan posisi asli per perintah


class NeuralRacer(Racer):
    def __init__(self):
        super().__init__()
        self.track_gates = load_gates(self.declare_parameter('track', '').value)
        camera = yaml.safe_load(open(self.declare_parameter('camera', '').value))
        self.pilot = load_pilot(self.declare_parameter('pilot', '').value)
        self.slow_pilot = load_pilot(self.declare_parameter('slow_pilot', '').value)
        self.frame = quad.airframe(camera, 1)
        center = quad.center_of_mass(camera)[1] + [0, 0, drone.BASE_HEIGHT]
        self.center = torch.tensor(center, dtype=torch.float64)[None]
        self.to_fly = len(self.track_gates) * self.course.laps
        self.truth = None                              # (waktu, posisi, quaternion) terakhir
        self.rotor = torch.full((1, 4), drone.HOVER_SPEED)
        self.target = torch.zeros(1, dtype=torch.long)
        self.gates_passed = self.messages = 0
        self.last_action = torch.full((1, 4), 2 * (drone.HOVER_SPEED - drone.IDLE_SPEED)
                                      / (drone.MAX_SPEED - drone.IDLE_SPEED) - 1)
        self.motor_pub = self.create_publisher(ActuatorMotors, px4_topic('in', 'actuator_motors', ActuatorMotors), 1)
        if self.declare_parameter('by_camera', False).value:
            self.camera = Camera.from_params(**camera)
            self.gate_map = load_track(self.get_parameter('track').value).gates
            self.estimator = None
            self.center = self.center - torch.tensor([0, 0, drone.BASE_HEIGHT])     # dihitung dari IMU, bukan dari lantai
            self.pose_pub = self.create_publisher(PoseStamped, 'estimated_pose', qos_profile_sensor_data)
            self.create_subscription(Imu, 'imu', self.on_imu, qos_profile_sensor_data)
            self.create_subscription(PolygonStamped, 'gate_corners', self.on_corners, 10)
        else:
            self.create_subscription(Odometry, 'ground_truth', self.on_truth, qos_profile_sensor_data)

    def on_truth(self, msg):
        """Kecepatan dihitung dari dua posisi berurutan: Gazebo menghaluskan kecepatan yang dilaporkannya."""
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        quat = torch.tensor([[q.w, q.x, q.y, q.z]], dtype=torch.float64)
        pos = torch.tensor([[p.x, p.y, p.z]], dtype=torch.float64) + quad.rotate(quat, self.center)
        previous, self.truth = self.truth, (seconds(msg), pos, quat)
        if previous is None or self.truth[0] <= previous[0]:
            return
        dt = self.truth[0] - previous[0]
        self.fly(dt, lambda: quad.State(pos.float(), ((pos - previous[1]) / dt).float(), quat.float(),
                                        quad.body_rate(previous[2], quat, dt).float(), self.rotor))

    def on_imu(self, msg):
        now, a, w = seconds(msg), msg.linear_acceleration, msg.angular_velocity
        if self.estimator is None:      # drone diam di titik start, yang letaknya diketahui
            self.estimator = Estimator(self.camera, now, [0.0, 0.0, drone.BASE_HEIGHT], np.eye(3))
            return
        previous = self.estimator.imu[-1][0] if self.estimator.imu else self.estimator.t
        if now <= previous:
            return
        self.estimator.add_imu(now, [a.x, a.y, a.z], [w.x, w.y, w.z])
        if now - self.estimator.t > MAX_BLIND:
            self.estimator.advance_to(now - MAX_BLIND)
        pos, vel, rot, rate = self.estimator.now()
        quat = matrix_to_quat(rot)
        pose = PoseStamped(header=msg.header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, pos)
        q = pose.pose.orientation
        q.w, q.x, q.y, q.z = map(float, quat)
        self.pose_pub.publish(pose)
        center = self.center[0].numpy()
        self.fly(now - previous, lambda: quad.State(*(torch.tensor(np.array(v), dtype=torch.float32)[None] for v in (
            pos + rot @ center, vel + rot @ np.cross(rate, center), quat, rate)), self.rotor))

    def on_corners(self, msg):
        """Sudut gate dari corner_finder: koreksi perkiraan pada waktu gambar diambil."""
        if self.estimator is None or not self.estimator.advance_to(seconds(msg)) or not msg.polygon.points:
            return
        position = self.estimator.camera_pose()[0]
        ids = [divmod(round(p.z), CORNERS) for p in msg.polygon.points]
        corners = {gate: corner_points(self.gate_map[gate], position) for gate, _ in ids}
        self.estimator.correct([corners[gate][k] for gate, k in ids], [[p.x, p.y] for p in msg.polygon.points])

    def fly(self, dt, state_now):
        """Dipanggil tiap langkah fisika; jaringan memberi perintah baru tiap PERIOD."""
        if self.state != 'NEURAL':
            return
        self.rotor = quad.spin(self.rotor, quad.rotor_target(self.frame, self.last_action), self.frame.lag, dt)
        self.messages += 1
        if self.messages % TICKS:
            return
        state = state_now()
        self.count_gate(state)
        if self.state == 'NEURAL':
            with torch.no_grad():
                self.last_action = self.pilot(
                    observe(state, self.track_gates, self.target, self.last_action)).clamp(-1, 1)
            self.send_motors()

    def count_gate(self, state):
        ahead = self.track_gates.to_gate(state.pos, self.target)[0]
        if self.approaching and ahead[0] >= 0 and ahead[1:].abs().max() < 1.35:
            self.gates_passed += 1
            self.target = (self.target + 1) % len(self.track_gates)
            if self.gates_passed == self.to_fly:
                self.pilot = self.slow_pilot    # PX4 tidak sanggup mengerem dari kecepatan balap
            ahead = self.track_gates.to_gate(state.pos, self.target)[0]
        self.approaching = ahead[0] < 0
        if self.gates_passed > self.to_fly:
            self.brake(state)

    def brake(self, state):
        """Kembalikan kendali ke PX4: berhenti ke arah gate berikutnya, jauh sebelum sampai di sana."""
        pos, vel = state.pos[0].numpy().astype(float), state.vel[0].numpy().astype(float)
        speed = max(np.linalg.norm(vel), 1.0)
        ahead = self.track_gates.center[self.target[0]].numpy() - pos
        self.yaw = math.atan2(ahead[1], ahead[0])
        goal = pos + speed ** 2 / (2 * BRAKING) * np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        goal[2] = self.height
        self.start(plan_to_point(pos, vel, np.zeros(3), goal, speed))
        self.done_pub.publish(Empty())
        self.still_since = self.now()
        self.set_state('BRAKE')

    def send_motors(self):
        stamp = self.get_clock().now().nanoseconds // 1000
        self.mode_pub.publish(OffboardControlMode(timestamp=stamp, direct_actuator=True))
        # PX4 mengakarkan perintah motor (THR_MDL_FAC = 1), jadi dikuadratkan dulu
        speed = (self.last_action[0] + 1) / 2
        control = np.full(12, np.nan, dtype=np.float32)
        control[:4] = (speed ** 2).numpy()
        self.motor_pub.publish(ActuatorMotors(timestamp=stamp, timestamp_sample=stamp, control=control))

    def send_setpoint(self):
        if self.state != 'NEURAL':
            super().send_setpoint()

    def do_race(self):
        self.approaching = False
        self.set_state('NEURAL')

    def do_neural(self):
        """Perintahnya dikirim dari on_truth, seirama dengan fisika Gazebo."""

    def do_brake(self):
        if not self.follow():
            return
        still = np.linalg.norm(self.vel) < 0.3 and np.linalg.norm(self.pos - self.ref_pos) < 0.5
        self.still_since = self.still_since if still else self.now()
        # Mendarat sambil bergeser membuat drone terguling
        if self.now() - self.still_since > 0.5 or self.now() - self.traj_start - self.traj.duration > MAX_HOVER:
            self.land()


def main():
    torch.set_num_threads(1)
    rclpy.init()
    try:
        rclpy.spin(NeuralRacer())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
