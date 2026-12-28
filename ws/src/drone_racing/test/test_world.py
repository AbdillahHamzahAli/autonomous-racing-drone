import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from drone_racing.geometry import wrap
from drone_racing.make_world import renamed_world
from drone_racing.track import load_track

ROOT = Path(__file__).resolve().parents[4]
TRACK = load_track(Path(__file__).parents[1] / 'config' / 'track_a2rl.yaml')


def test_ready_made_world_matches_track_file():
    """Wasit menilai dari YAML, sedangkan gate yang terlihat dan bisa ditabrak berasal dari SDF."""
    world = ET.fromstring(renamed_world((ROOT / 'sim/worlds' / TRACK.world).read_text())).find('world')
    assert world.get('name') == 'race'
    poses = [list(map(float, i.find('pose').text.split())) for i in world.findall('include')
             if 'gate' in i.find('uri').text]
    for gate in TRACK.gates:
        x, y, z, _, _, yaw = min(poses, key=lambda p: np.linalg.norm(gate.center - p[:3]))
        assert np.allclose([x, y, z], gate.center, atol=0.01)
        assert abs(math.sin(wrap(yaw - gate.yaw))) < 0.01     # bingkai simetris depan-belakang


def test_world_needs_exactly_one_name():
    with pytest.raises(ValueError):
        renamed_world('<sdf></sdf>')
