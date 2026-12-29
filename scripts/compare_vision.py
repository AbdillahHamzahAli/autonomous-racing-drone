"""Bandingkan GateNet + pencari sudut dengan YOLO-pose pada foto val yang sama.

Untuk tiap foto: dua gate terdekat yang tampak, seperti di paper. GateNet diberi perkiraan pose yang sengaja meleset.
Dijalankan dengan: ./dronectl /opt/yolo/bin/python /project/scripts/compare_vision.py
"""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'ws/src/drone_racing'))
from drone_racing.capture_dataset import hidden  # noqa: E402
from drone_racing.corner_finder import read_corners  # noqa: E402
from drone_racing.gate_pose import load_camera  # noqa: E402
from drone_racing.gatenet import load_gatenet  # noqa: E402
from drone_racing.quadgate import corner_points, visible_gates  # noqa: E402
from drone_racing.track import Gate  # noqa: E402

RANGES = (0, 5, 10, 20, 30)     # meter


def turned(rotation, rng, degrees):
    return cv2.Rodrigues(np.radians(rng.normal(0, degrees, 3)))[0] @ rotation


def with_yolo(model, image, truths, limit):
    """Sudut lubang dari deteksi yang paling dekat dengan tiap gate."""
    result = model.predict(image, conf=limit, verbose=False)[0]
    found = np.full((len(truths), 4, 2), np.nan)
    if result.keypoints is None or not len(result.boxes):
        return found
    corners, seen = result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy()
    for k, truth in enumerate(truths):
        best = np.nanargmin(np.nanmean(np.linalg.norm(corners - truth[:4], axis=2), axis=1))
        found[k] = np.where(seen[best][:, None] > 0.5, corners[best], np.nan)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=PROJECT / 'data/gates_wide')
    parser.add_argument('--gatenet', type=Path, default=PROJECT / 'models/gatenet.pt')
    parser.add_argument('--yolo', type=Path, default=PROJECT / 'models/gate_pose_wide.pt')
    parser.add_argument('--shift', type=float, default=0.2, help='meter per sumbu, galat perkiraan posisi')
    parser.add_argument('--turn', type=float, default=1.5, help='derajat per sumbu, galat perkiraan sikap')
    parser.add_argument('--near', type=float, default=3.0, help='piksel, batas sudut dianggap ditemukan')
    args = parser.parse_args()
    camera = load_camera(PROJECT / 'ws/src/drone_racing/config/camera_wide.yaml')
    net, yolo = load_gatenet(args.gatenet), YOLO(str(args.yolo))
    rng, rows, clock = np.random.default_rng(0), [], {'GateNet': 0.0, 'YOLO': 0.0}
    names = sorted((args.data / 'scenes/val').glob('*.npz'))
    for path in names:
        scene = np.load(path)
        position, rotation = scene['position'], scene['rotation']
        everything = [Gate(g[:3], g[3]) for g in scene['gates']]
        gates = [everything[k] for k in visible_gates(everything, camera, position, rotation)[:2]]
        if not gates:
            continue
        image = cv2.imread(str(args.data / f'images/val/{path.stem}.jpg'))
        points = [corner_points(g, position) for g in gates]
        truths = np.stack([camera.project(p, position, rotation) for p in points])
        seen = np.stack([camera.inside(t, margin=3) & ~hidden(p, [o for o in everything if o is not g], position)
                         for g, p, t in zip(gates, points, truths)])
        start = time.perf_counter()
        ours = read_corners(net, image, camera, gates, position + rng.normal(0, args.shift, 3),
                            turned(rotation, rng, args.turn))
        middle = time.perf_counter()
        theirs = with_yolo(yolo, image, truths, 0.6)
        clock['GateNet'] += middle - start
        clock['YOLO'] += time.perf_counter() - middle
        for k, gate in enumerate(gates):
            missing = np.full((8, 2), np.nan)
            for name, found in (('GateNet', ours[k]),
                                ('YOLO', np.concatenate([theirs[k], missing[4:]]))):
                error = np.linalg.norm(found - truths[k], axis=1)
                rows += [(name, np.linalg.norm(gate.center - position), c, error[c], seen[k, c]) for c in range(8)]
    print(f'{len(names)} foto; sudut ditemukan = galat di bawah {args.near} piksel kamera')
    for name in clock:
        table = np.array([r[1:] for r in rows if r[0] == name], float)
        distance, corner, error, seen = table.T
        inner, good = corner < 4, error < args.near
        parts = [f'{a}-{b} m {good[m].sum()}/{m.sum()}' for a, b in zip(RANGES, RANGES[1:])
                 for m in [inner & (seen > 0) & (distance >= a) & (distance < b)]]
        print(f'{name}: lubang {good[inner & (seen > 0)].sum()}/{(inner & (seen > 0)).sum()} ({", ".join(parts)}); '
              f'luar {good[~inner & (seen > 0)].sum()}/{(~inner & (seen > 0)).sum()}; '
              f'galat tengah {np.median(error[good]):.2f} piksel; '
              f'salah tempat {(np.isfinite(error) & ~good).sum()}; {clock[name] / len(names) * 1000:.1f} ms per foto')


if __name__ == '__main__':
    main()
