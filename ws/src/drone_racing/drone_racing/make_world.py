"""Menyiapkan world Gazebo milik sebuah lintasan untuk PX4."""
import argparse
from pathlib import Path
import re

from .track import load_track


def renamed_world(sdf, name='race'):
    """World jadi dengan nama yang dicari PX4 (PX4_GZ_WORLD)."""
    renamed, count = re.subn(r'<world name="[^"]*">', f'<world name="{name}">', sdf)
    if count != 1:
        raise ValueError(f'butuh tepat satu <world>, ditemukan {count}')
    return renamed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    track = load_track(args.track)
    args.output.write_text(renamed_world((args.output.parent / track.world).read_text()))
    print(f'{args.output}: dari {track.world}, {len(track.gates)} gate')


if __name__ == '__main__':
    main()
