"""Lomba dengan pengendali jaringan saraf (pilot.py): lepas landas dengan PX4, lalu jaringan memerintah motor langsung.

Posisi drone masih diambil dari simulator, jadi ini menguji pengendalinya saja, bukan penglihatannya.
"""
import math

from nav_msgs.msg import Odometry
import numpy as np
from px4_msgs.msg import ActuatorMotors, OffboardControlMode
import rclpy
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Empty
import torch
import yaml

from . import drone, quad
from .messages import px4_topic
from .pilot import PERIOD, Pilot, load_gates, observe
from .planner import plan_to_point
from .racer import Racer

TICKS = round(PERIOD / quad.STEP)      # pesan posisi asli per perintah


class NeuralRacer(Racer):
    def __init__(self):
        super().__init__()
        self.track_gates = load_gates(self.declare_parameter('track', '').value)
        camera = yaml.safe_load(open(self.declare_parameter('camera', '').value))
        weights = torch.load(self.declare_parameter('pilot', '').value, map_location='cpu')['agent']
        self.pilot = Pilot()
        self.pilot.load_state_dict({k.removeprefix('pilot.'): v for k, v in weights.items() if k.startswith('pilot.')})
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
        self.create_subscription(Odometry, 'ground_truth', self.on_truth, qos_profile_sensor_data)

    def on_truth(self, msg):
        """Kecepatan dihitung dari dua posisi berurutan: Gazebo menghaluskan kecepatan yang dilaporkannya."""
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        quat = torch.tensor([[q.w, q.x, q.y, q.z]], dtype=torch.float64)
        pos = torch.tensor([[p.x, p.y, p.z]], dtype=torch.float64) + quad.rotate(quat, self.center)
        previous, self.truth = self.truth, (now, pos, quat)
        if previous is None or now <= previous[0] or self.state != 'NEURAL':
            return
        dt = now - previous[0]
        self.rotor = quad.spin(self.rotor, quad.rotor_target(self.frame, self.last_action), self.frame.lag, dt)
        self.messages += 1
        if self.messages % TICKS:
            return
        state = quad.State(pos.float(), ((pos - previous[1]) / dt).float(), quat.float(),
                           quad.body_rate(previous[2], quat, dt).float(), self.rotor)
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
            ahead = self.track_gates.to_gate(state.pos, self.target)[0]
        self.approaching = ahead[0] < 0
        if self.gates_passed == self.to_fly:
            self.brake(state)

    def brake(self, state):
        """Kembalikan kendali ke PX4 dan berhenti di depan sana."""
        vel = state.vel[0].numpy().astype(float)
        speed = np.linalg.norm(vel)
        goal = state.pos[0].numpy() + vel * 0.6
        goal[2] = self.height
        self.yaw = math.atan2(vel[1], vel[0])
        self.start(plan_to_point(state.pos[0].numpy().astype(float), vel, np.zeros(3), goal, max(speed, 2.0)))
        self.done_pub.publish(Empty())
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
        if self.follow():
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
