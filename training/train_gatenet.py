"""Melatih GateNet dari foto dan topeng hasil `./dronectl dataset`, dengan resep paper MonoRace.

./dronectl gatenet --name gatenet                 # → runs/gatenet/gatenet.pt
./dronectl gatenet --name gatenet --test          # ukur bobot itu pada foto val
"""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'ws/src/drone_racing'))
from drone_racing.gatenet import SIZE, GateNet, load_gatenet  # noqa: E402

WEIGHTS = (1, 1, 1, 2, 4)       # bobot kerugian tiap peta, dari kasar ke halus


def load(folder, split, device):
    """Semua foto dan topeng disimpan di memori, supaya kartu grafis tidak menunggu disk."""
    names = sorted((folder / 'images' / split).glob('*.jpg'))
    images = np.stack([cv2.imread(str(p)) for p in names])
    masks = np.stack([cv2.imread(str(folder / 'masks' / split / f'{p.stem}.png'), 0) for p in names])
    return torch.from_numpy(images).permute(0, 3, 1, 2).pin_memory(), torch.from_numpy(masks)[:, None].pin_memory()


def augment(images, masks):
    """Potongan acak SIZE x SIZE yang diputar, diperbesar, dan digeser, lalu warna, blur, dan derau acak."""
    n, _, height, width = images.shape
    device = images.device

    def draw(low, high, *shape):
        return low + (high - low) * torch.rand(n, *shape, device=device)
    angle, scale = draw(-0.5, 0.5), torch.exp(draw(-0.7, 0.5))
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    # Grid: satuan piksel dulu supaya tidak penyok, baru diubah ke -1..1
    line = (torch.arange(SIZE, device=device) + 0.5 - SIZE / 2)
    y, x = torch.meshgrid(line, line, indexing='ij')
    cos, sin = (f(angle)[:, None, None] * scale[:, None, None] for f in (torch.cos, torch.sin))
    u = (cos * x - sin * y) * flip[:, None, None] + draw(-0.5, 0.5, 1, 1) * width * 0.7
    v = sin * x + cos * y + draw(-0.5, 0.5, 1, 1) * height * 0.7
    grid = torch.stack([u / width * 2, v / height * 2], 3)
    images = F.grid_sample(images, grid, padding_mode='zeros', align_corners=False)
    masks = F.grid_sample(masks, grid, padding_mode='zeros', align_corners=False)
    gray = images.mean(1, keepdim=True)
    images = gray + (images - gray) * draw(0.4, 1.5, 1, 1, 1)
    images = images * draw(0.5, 1.6, 1, 1, 1) * draw(0.9, 1.1, 3, 1, 1)
    blurred = torch.rand(n, device=device) < 0.3
    if blurred.any():       # blur gerak lurus ke arah acak
        way, length = draw(0, torch.pi), draw(2, 7)
        shifts = torch.linspace(-0.5, 0.5, 7, device=device)
        base = F.affine_grid(torch.eye(2, 3, device=device).expand(n, 2, 3), images.shape, align_corners=False)
        move = torch.stack([torch.cos(way), torch.sin(way)], 1) * length[:, None] * 2 / SIZE
        smooth = sum(F.grid_sample(images, base + s * move[:, None, None], align_corners=False) for s in shifts) / 7
        images = torch.where(blurred[:, None, None, None], smooth, images)
    images = images + torch.randn_like(images) * draw(0, 0.04, 1, 1, 1)
    return images.clamp(0, 1), masks


def loss_of(logits, target):
    probability = logits.sigmoid()
    overlap = 2 * (probability * target).sum((1, 2, 3)) + 1
    dice = 1 - overlap / (probability.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return dice.mean() + 2 * F.binary_cross_entropy_with_logits(logits, target)


def evaluate(net, images, masks, device):
    """IoU seluruh foto val pada ukuran penuh, dan waktu baca satu potongan."""
    shared = union = 0
    with torch.no_grad(), torch.autocast('cuda'):
        for a, b in zip(images.split(8), masks.split(8)):
            found, truth = net(a.to(device).float() / 255) > 0, b.to(device) > 127
            shared += (found & truth).sum().item()
            union += (found | truth).sum().item()
        crop = torch.zeros(1, 3, SIZE, SIZE, device=device)
        for k in range(60):
            if k == 10:
                torch.cuda.synchronize()
                start = time.perf_counter()
            net(crop)
        torch.cuda.synchronize()
    return shared / union, (time.perf_counter() - start) / 50 * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=PROJECT / 'data/gates_wide')
    parser.add_argument('--name', default='gatenet')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    device = 'cuda'
    path = PROJECT / 'runs/gatenet' / f'{args.name}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    val = load(args.data, 'val', device)
    if args.test:
        print('IoU %.4f, %.1f ms per potongan' % evaluate(load_gatenet(path, device), *val, device))
        return
    images, masks = load(args.data, 'train', device)
    torch.backends.cudnn.benchmark = True
    net = GateNet().to(device, memory_format=torch.channels_last)
    for module in net.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            torch.nn.init.xavier_uniform_(module.weight)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    steps = [round(args.epochs * k) for k in (0.10, 0.33, 0.66, 0.90)]
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, steps, 0.1 ** 0.5)
    scaler, began = torch.amp.GradScaler(), time.time()
    for epoch in range(args.epochs):
        net.train()
        total = 0.0
        for pick in torch.randperm(len(images)).split(args.batch):
            with torch.no_grad():
                x, y = augment(images[pick].to(device).float() / 255, masks[pick].to(device).float() / 255)
            with torch.autocast('cuda'):
                maps = net(x.contiguous(memory_format=torch.channels_last))
            loss = sum(w * loss_of(m.float(), F.interpolate(y, m.shape[2:], mode='area'))
                       for w, m in zip(WEIGHTS, maps))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(pick)
        schedule.step()
        if epoch % 5 == 4 or epoch + 1 == args.epochs:
            iou, speed = evaluate(net.eval(), *val, device)
            print(f'{epoch + 1}/{args.epochs}: kerugian {total / len(images):.3f}, IoU val {iou:.4f}, '
                  f'{speed:.1f} ms, {time.time() - began:.0f} s', flush=True)
            torch.save(net.state_dict(), path)


if __name__ == '__main__':
    main()
