"""Tune MPRNet + unsharp masking (Condition E) on DEVELOPMENT images only.

Install at: night-sight/src/motion_blur/tune_mprnet_unsharp.py
Requires: development/mprnet/* outputs, development/metadata.csv and sharp COCO references.
Run from the night-sight project root:

    python src/motion_blur/tune_mprnet_unsharp.py --limit 5
    python src/motion_blur/tune_mprnet_unsharp.py
    python src/motion_blur/tune_mprnet_unsharp.py --sigmas 0.5 1.0 1.5 --amounts 0 0.1 0.2 0.3 0.5

The search NEVER reads test images, runs in memory, and never overwrites
existing mprnet/ or mprnet_unsharp/ outputs. After full development tuning,
apply the selected sigma/amount to test using mprnet_unsharp.py --overwrite.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path, PureWindowsPath
from time import perf_counter

import cv2
import numpy as np
from skimage.metrics import structural_similarity
from mprnet_unsharp import unsharp_mask

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / 'dataset' / 'motion_blur'
DEFAULT_RESULTS = ROOT / 'results' / 'motion_blur'


def locate_sharp(raw: str, data_dir: Path, image_id: str) -> Path:
    p = Path(raw.replace('\\', '/')).expanduser()
    candidates = [p, ROOT / p, Path.cwd() / p,
                  data_dir / 'development' / p,
                  data_dir / 'development' / 'sharp' / p.name,
                  ROOT / 'dataset' / 'coco' / 'val2017' / p.name]
    if image_id.isdigit():
        candidates.append(ROOT / 'dataset' / 'coco' / 'val2017' / f'{int(image_id):012d}.jpg')
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Missing sharp reference: {raw} (image_id={image_id})')


def read_rows(data_dir: Path, limit: int | None) -> list[dict[str, str]]:
    meta = data_dir / 'development' / 'metadata.csv'
    if not meta.is_file():
        raise FileNotFoundError(f'Development metadata not found: {meta}')
    with meta.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No rows in {meta}')
    required = {'image_id', 'blurred_path', 'sharp_path'}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f'Missing metadata columns: {sorted(missing)}')
    if limit is not None:
        selected = set(list(dict.fromkeys(row['image_id'] for row in rows))[:limit])
        rows = [row for row in rows if row['image_id'] in selected]
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    p.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS)
    p.add_argument('--sigmas', type=float, nargs='+', default=[0.5, 1.0, 1.5])
    p.add_argument('--amounts', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.3, 0.5])
    p.add_argument('--selection-metric', choices=('psnr', 'ssim'), default='psnr')
    p.add_argument('--limit', type=int, default=None, help='Number of distinct development source images (12 blur variants each)')
    p.add_argument('--save-per-image', action='store_true')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be >= 1')
    if any(not math.isfinite(s) or s <= 0 for s in args.sigmas):
        p.error('--sigmas must be finite positive numbers')
    if any(not math.isfinite(a) or a < 0 for a in args.amounts):
        p.error('--amounts must be finite nonnegative numbers')

    configs = list(dict.fromkeys(product(args.sigmas, args.amounts)))
    rows = read_rows(args.data_dir, args.limit)
    dev_dir = args.data_dir / 'development'
    stats = {cfg: defaultdict(float) for cfg in configs}
    per_image = {cfg: [] for cfg in configs} if args.save_per_image else None
    sharp_cache: dict[str, np.ndarray] = {}
    print(f'Tuning {len(configs)} configurations on {len(rows)} DEVELOPMENT blur variants', flush=True)
    for idx, row in enumerate(rows, start=1):
        # Filename conventions match mprnet.py and mprnet_unsharp.py on Windows.
        name = PureWindowsPath(row['blurred_path'].replace('/', '\\')).name
        input_path = dev_dir / 'mprnet' / name
        if not input_path.is_file():
            raise FileNotFoundError(f'Run MPRNet on development first; missing {input_path}')
        input_image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if input_image is None:
            raise OSError(f'Cannot decode {input_path}')
        sharp_path = locate_sharp(row['sharp_path'], args.data_dir, row['image_id'])
        cache_key = str(sharp_path.resolve())
        if cache_key not in sharp_cache:
            reference = cv2.imread(str(sharp_path), cv2.IMREAD_COLOR)
            if reference is None:
                raise OSError(f'Cannot decode {sharp_path}')
            sharp_cache[cache_key] = reference
        sharp = sharp_cache[cache_key]
        if sharp.shape != input_image.shape:
            raise ValueError(f'Shape mismatch: sharp {sharp.shape} vs MPRNet {input_image.shape} for {name}')

        # Reuse blurred image at each sigma for all amounts, keeping the exact
        # same float/clipping semantics as the production mprnet_unsharp.py.
        for sigma in dict.fromkeys(args.sigmas):
            for amount in dict.fromkeys(args.amounts):
                cfg = (sigma, amount)
                start = perf_counter()
                output = unsharp_mask(input_image, sigma=sigma, amount=amount)
                elapsed_ms = (perf_counter() - start) * 1000
                psnr = float(cv2.PSNR(sharp, output))
                ssim = float(structural_similarity(sharp, output, channel_axis=2, data_range=255))
                s = stats[cfg]
                s['count'] += 1
                s['psnr_sum'] += psnr
                s['ssim_sum'] += ssim
                s['runtime_sum_ms'] += elapsed_ms
                if per_image is not None:
                    per_image[cfg].append({'image_id': row['image_id'], 'image_name': name,
                                           'sigma': sigma, 'amount': amount,
                                           'psnr': round(psnr, 6), 'ssim': round(ssim, 6),
                                           'runtime_ms': round(elapsed_ms, 3)})
        # Cache only one sharp source at a time to bound memory usage.
        if idx < len(rows) and rows[idx]['image_id'] != row['image_id']:
            sharp_cache.clear()
        if idx % 25 == 0 or idx == len(rows):
            print(f'  {idx}/{len(rows)} development variants', flush=True)

    summaries = []
    for sigma, amount in configs:
        s = stats[(sigma, amount)]
        count = int(s['count'])
        record = {'sigma': sigma, 'amount': amount, 'count': count,
                  'mean_psnr': round(s['psnr_sum'] / count, 6),
                  'mean_ssim': round(s['ssim_sum'] / count, 6),
                  'mean_runtime_ms': round(s['runtime_sum_ms'] / count, 3)}
        summaries.append(record)
        print(f"  sigma={sigma:g} amount={amount:g} PSNR={record['mean_psnr']:.4f} "
              f"SSIM={record['mean_ssim']:.5f}")
        if per_image is not None:
            label = f'sigma{sigma:g}_amount{amount:g}'.replace('.', 'p')
            write_csv(args.results_dir / 'unsharp_tuning_details' / f'{label}.csv', per_image[(sigma, amount)])

    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.results_dir / 'unsharp_tuning_search.csv'
    write_csv(csv_out, summaries)
    primary = 'mean_psnr' if args.selection_metric == 'psnr' else 'mean_ssim'
    secondary = 'mean_ssim' if args.selection_metric == 'psnr' else 'mean_psnr'
    # Smaller amount wins exact ties to avoid unnecessary extra sharpening.
    best = max(summaries, key=lambda s: (s[primary], s[secondary], -s['amount'], -s['sigma']))
    payload = {'selection_split': 'development',
               'selection_metric': primary,
               'development_rows_used': len(rows),
               'development_is_subset': args.limit is not None,
               **best}
    best_json = args.results_dir / 'unsharp_best_params.json'
    with best_json.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')
    print(f"\nBest: sigma={best['sigma']:g}, amount={best['amount']:g} "
          f"PSNR={best['mean_psnr']:.4f}, SSIM={best['mean_ssim']:.5f}")
    print(f'Saved: {csv_out}\nSaved: {best_json}')
    if args.limit is not None:
        print('NOTE: pilot tuning uses a subset; run again WITHOUT --limit before final TEST evaluation.')
    else:
        print('\nTo regenerate final TEST images with these development-selected parameters:')
        print('python src/motion_blur/mprnet_unsharp.py --split test '
              f"--sigma {best['sigma']:g} --amount {best['amount']:g} --overwrite")
        print('Then rerun image quality and YOLO evaluation for mprnet_unsharp.')


if __name__ == '__main__':
    main()
