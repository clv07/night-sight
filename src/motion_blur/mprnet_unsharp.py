"""Condition E: Unsharp masking after pretrained MPRNet.

Place in: src/motion_blur/mprnet_unsharp.py
Run from project root:
    python src/motion_blur/mprnet_unsharp.py --split development --limit 2
    python src/motion_blur/mprnet_unsharp.py --split test

Reads mprnet outputs (condition D), writes mprnet_unsharp (condition E).
Preserves input filenames so existing evaluation scripts work unchanged.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path, PureWindowsPath
from time import perf_counter

import cv2

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / 'dataset' / 'motion_blur'


def unsharp_mask(image, sigma: float, amount: float):
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    # Float arithmetic, clip once at the end to avoid early saturation.
    sharp = (1.0 + amount) * image.astype('float32') - amount * blurred.astype('float32')
    return sharp.clip(0, 255).round().astype('uint8')


def process_split(split: str, args) -> None:
    split_dir = args.data_dir / split
    csv_path = split_dir / 'metadata.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No rows in {csv_path}')
    if 'blurred_path' not in rows[0] or 'image_id' not in rows[0]:
        raise ValueError('metadata requires image_id, blurred_path')
    if args.limit is not None:
        ids = set(list(dict.fromkeys(r['image_id'] for r in rows))[:args.limit])
        rows = [r for r in rows if r['image_id'] in ids]

    source_dir = split_dir / 'mprnet'
    dest_dir = split_dir / 'mprnet_unsharp'
    dest_dir.mkdir(parents=True, exist_ok=True)
    logs = []
    for idx, row in enumerate(rows, 1):
        # Same basename as the original blurred image, even on Windows metadata.
        name = PureWindowsPath(row['blurred_path']).name
        src = source_dir / name
        dst = dest_dir / name
        if not src.is_file():
            raise FileNotFoundError(f'MPRNet must run first: missing {src}')
        if dst.is_file() and not args.overwrite:
            status, runtime = 'skipped', ''
        else:
            image = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f'Cannot read {src}')
            start = perf_counter()
            result = unsharp_mask(image, args.sigma, args.amount)
            runtime = round((perf_counter() - start) * 1000, 3)
            params = [cv2.IMWRITE_JPEG_QUALITY, 100] if dst.suffix.lower() in ('.jpg','.jpeg') else []
            if not cv2.imwrite(str(dst), result, params):
                raise OSError(f'Cannot write {dst}')
            status = 'ok'
        logs.append(dict(image_id=row['image_id'], image_name=name, sigma=args.sigma,
                         amount=args.amount, runtime_ms=runtime, status=status))
        if idx % 100 == 0 or idx == len(rows):
            print(f'{split}: {idx}/{len(rows)} images')

    out_csv = split_dir / 'mprnet_unsharp_runtime.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    print(f'Saved condition E to: {dest_dir}')
    print(f'Processing-time log: {out_csv}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    p.add_argument('--split', choices=['development','test','both'], default='development')
    p.add_argument('--sigma', type=float, default=1.0)
    p.add_argument('--amount', type=float, default=0.5)
    p.add_argument('--limit', type=int, default=None, help='Number of distinct source images')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if args.sigma <= 0 or args.amount < 0:
        p.error('--sigma must be > 0 and --amount must be >= 0')
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    for split in ('development','test') if args.split == 'both' else (args.split,):
        process_split(split, args)


if __name__ == '__main__':
    main()
