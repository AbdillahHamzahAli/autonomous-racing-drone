import math

from gz.msgs10.odometry_pb2 import Odometry
import numpy as np
import pytest

from drone_racing.chase_view import BACK, ChaseView, UP


def fly(view, positions, roll=0.0):
    """Letak kamera di dunia, relatif terhadap drone, sesudah terbang lewat `positions` sambil berguling."""
    for x, y, z in positions:
        msg = Odometry()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, (x, y, z))
        msg.pose.orientation.w, msg.pose.orientation.x = math.cos(roll / 2), math.sin(roll / 2)
        view.on_pose(msg)
    o = view.next_message().follow_offset
    c, s = math.cos(roll), math.sin(roll)
    return np.array([o.x, c * o.y - s * o.z, s * o.y + c * o.z])


@pytest.mark.parametrize('roll', [0.0, 1.0, math.pi])
def test_camera_is_behind_the_flight_direction_whatever_the_tilt(roll):
    path = [(0, y, 1.5) for y in np.arange(0, 10, 0.1)]     # hidung ke +x, terbang ke +y
    assert np.allclose(fly(ChaseView('drone'), path, roll), [0, -BACK, UP], atol=0.01)


def test_camera_starts_behind_the_nose_and_stays_there_during_takeoff():
    path = [(0, 0, z) for z in np.arange(0, 2, 0.1)]
    assert np.allclose(fly(ChaseView('drone'), path), [-BACK, 0, UP])


def test_nothing_is_sent_before_the_drone_exists():
    assert ChaseView('drone').next_message() is None
