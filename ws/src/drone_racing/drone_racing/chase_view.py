"""Menaruh kamera jendela Gazebo di belakang drone, searah terbangnya.

Fitur follow bawaan Gazebo menaruh kamera menurut badan drone, jadi kamera ikut terayun saat drone miring. Di sini
letaknya dihitung dari jalur terbang, lalu diubah ke badan drone karena hanya itu yang diterima Gazebo.
"""
import argparse
import threading
import time

from gz.msgs10.cameratrack_pb2 import CameraTrack
from gz.msgs10.odometry_pb2 import Odometry
from gz.transport13 import Node
import numpy as np

from .geometry import quat_to_matrix

BACK, UP = 1.2, 0.35    # meter
PERIOD = 1 / 60         # detik


def pulled(camera, drone):
    """Letak mendatar kamera sesudah drone bergerak: ditarik drone seperti dengan tali sepanjang BACK."""
    gap = camera - drone
    distance = np.linalg.norm(gap)
    return camera if distance <= BACK else drone + gap * BACK / distance


class ChaseView:
    def __init__(self, target):
        self.message = CameraTrack(track_mode=CameraTrack.FOLLOW, follow_pgain=1.0, track_pgain=1.0)
        self.message.follow_target.name = target
        self.camera = None
        self.offset = None
        self.lock = threading.Lock()

    def on_pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        position = np.array([p.x, p.y, p.z])
        rotation = quat_to_matrix([q.w, q.x, q.y, q.z])
        if self.camera is None or np.linalg.norm(self.camera - position[:2]) > 5 * BACK:     # baru mulai
            nose = rotation[:2, 0] / np.linalg.norm(rotation[:2, 0])
            self.camera = position[:2] - BACK * nose
        self.camera = pulled(self.camera, position[:2])
        with self.lock:
            self.offset = rotation.T @ [*(self.camera - position[:2]), UP]

    def next_message(self):
        with self.lock:
            offset = self.offset
        if offset is None:
            return None
        o = self.message.follow_offset
        o.x, o.y, o.z = map(float, offset)
        return self.message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', help='nama model drone di Gazebo')
    view = ChaseView(parser.parse_args().target)
    node = Node()
    publisher = node.advertise('/gui/track', CameraTrack)
    node.subscribe(Odometry, '/ground_truth', view.on_pose)
    try:
        while True:
            message = view.next_message()
            if message is not None:
                publisher.publish(message)
            time.sleep(PERIOD)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
