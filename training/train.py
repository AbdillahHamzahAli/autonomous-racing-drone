"""Melatih YOLO-pose untuk mencari 4 sudut gate, lalu menyimpan bobot terbaik ke models/."""
import argparse
from pathlib import Path
import shutil

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(PROJECT / 'data/gates_arena/data.yaml'))
    parser.add_argument('--base', default='yolo26n-pose.pt', help='bobot awal, diunduh otomatis')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch', type=int, default=8, help='8 aman untuk VRAM 4 GB')
    parser.add_argument('--name', default='gate_pose', help='folder catatan latihan di runs/, ditimpa kalau sudah ada')
    parser.add_argument('--output', default='gate_pose.pt', help='nama bobot di models/')
    args = parser.parse_args()

    weights = PROJECT / 'models'
    weights.mkdir(exist_ok=True)
    base = Path(args.base)
    model = YOLO(str(weights / base) if base.parent == Path('.') else str(base))
    model.train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=640, workers=4, patience=20,
                project=str(PROJECT / 'runs'), name=args.name, exist_ok=True,
                degrees=0.0, perspective=0.0, mosaic=0.5, close_mosaic=10, hsv_h=0.02, hsv_s=0.6, hsv_v=0.5)
    best = Path(model.trainer.best)
    shutil.copy(best, weights / args.output)
    metrics = YOLO(str(best)).val(data=args.data, imgsz=640, batch=args.batch, project=str(PROJECT / 'runs'),
                                  name=f'{args.name}_val', exist_ok=True)
    print(f'pose mAP50 {metrics.pose.map50:.3f}, mAP50-95 {metrics.pose.map:.3f}')
    print(f'Bobot disimpan di {weights / args.output}')


if __name__ == '__main__':
    main()
