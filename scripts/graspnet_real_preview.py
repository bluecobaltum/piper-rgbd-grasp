#!/usr/bin/env python3
"""Capture one real frame and produce a non-executable GraspNet pose preview."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='New local result directory')
    p.add_argument('--timeout', type=float, default=30.)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    capture = args.out / 'capture'
    commands = [
        [sys.executable, str(ROOT / 'scripts/capture_real_grasp_frame.py'),
         '--out', str(capture), '--timeout', str(args.timeout)],
        [sys.executable, str(ROOT / 'scripts/graspnet_pipeline.py'), '--source', 'real',
         '--frame', str(capture / 'frame.npz'), '--metadata', str(capture / 'metadata.json'),
         '--out', str(args.out / 'pipeline')],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            print('Stopped before motion: capture or preview failed.', file=sys.stderr)
            return result.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
