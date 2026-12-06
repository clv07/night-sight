"""Tune Condition-C blind motion-PSF estimation on DEVELOPMENT images only.

Place alongside psf_estimation.py and wiener.py at src/motion_blur/.
Run from the night-sight repository root:

    python src/motion_blur/tune_psf_estimation.py --limit 5
    python src/motion_blur/tune_psf_estimation.py --fft-sizes 256 512 --angle-steps 3 1
    python src/motion_blur/tune_psf_estimation.py --fft-sizes 256 512 --angle-steps 3 1 --run-development

Never uses the test split. Candidate images are restored in memory; existing
wiener_estimated_psf/ images and psf_estimation_results.csv are NOT overwritten
by the search. --run-development optionally creates the final development
outputs with the chosen settings, after all candidate results are saved.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from skimage.metrics import structural_similarity

import psf_estimation as psf_mod
from wiener import wiener_deconvolution

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'dataset' / 'motion_blur'
RESULTS_DIR = ROOT / 'results' / 'motion_blur'


def read_lambda(path: Path, override: float | None) -> float:
    if override is not None:
        lam = override
    else:
        if not path.is_file():
            raise FileNotFoundError(f'Best-lambda JSON missing: {path}; provide --lambda-reg')
        with path.open(encoding='utf-8') as f:
            obj = json.load(f)
        lam = float(obj['selected_lambda'])
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError('lambda must be positive and finite')
    return lam


def read_development(data_dir: Path, limit: int | None) -> list[dict]:
    meta = data_dir / 'development' / 'metadata.csv'
    with meta.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No development rows in {meta}')
    required = {'image_id', 'blurred_path', 'sharp_path', 'blur_length', 'blur_angle'}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f'Missing metadata columns: {sorted(missing)}')
    if limit is not None:
        ids = set(list(dict.fromkeys(r['image_id'] for r in rows))[:limit])
        rows = [r for r in rows if r['image_id'] in ids]
    return rows


def resolve_image(raw: str, data_dir: Path, kind: str) -> Path:
    raw_path = Path(raw).expanduser()
    candidates = [raw_path, ROOT / raw_path, Path.cwd() / raw_path,
                  data_dir / 'development' / raw_path,
                  data_dir / 'development' / kind / raw_path.name]
    if kind == 'sharp':
        candidates.extend([ROOT / 'dataset' / 'coco' / 'val2017' / raw_path.name,
                           data_dir.parent / 'coco' / 'val2017' / raw_path.name])
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f'Cannot find {kind}: {raw}')


def image_psnr(sharp: np.ndarray, restored: np.ndarray) -> float:
    return float(cv2.PSNR(sharp, restored))


def angle_error(pred: float, true: float) -> float:
    d = abs((pred - true) % 180.0)
    return min(d, 180 - d)


def evaluate_configuration(rows: list[dict], data_dir: Path, fft_size: int,
                           angle_step: float, min_length: int, max_length: int,
                           lam: float, pad: int | None,
                           show_progress: bool = True) -> tuple[dict, list[dict]]:
    records: list[dict] = []
    cache_sharp: dict[str, np.ndarray] = {}
    for i, row in enumerate(rows, 1):
        blurred_path = resolve_image(row['blurred_path'], data_dir, 'blurred')
        sharp_path = resolve_image(row['sharp_path'], data_dir, 'sharp')
        blurred = cv2.imread(str(blurred_path), cv2.IMREAD_COLOR)
        if blurred is None:
            raise OSError(f'Cannot decode blurred image: {blurred_path}')
        if str(sharp_path) not in cache_sharp:
            sharp = cv2.imread(str(sharp_path), cv2.IMREAD_COLOR)
            if sharp is None:
                raise OSError(f'Cannot decode sharp image: {sharp_path}')
            cache_sharp[str(sharp_path)] = sharp
        sharp = cache_sharp[str(sharp_path)]
        if sharp.shape != blurred.shape:
            raise ValueError(f'Image dimensions do not match: {blurred_path}')
        start = perf_counter()
        psf, est_l, est_a, notch_score = psf_mod.estimate_motion_psf(
            blurred, fft_size=fft_size, angle_step=angle_step,
            min_length=min_length, max_length=max_length)
        restored = wiener_deconvolution(blurred, psf, regularization=lam, pad=pad)
        elapsed_ms = (perf_counter() - start) * 1000
        psnr = image_psnr(sharp, restored)
        ssim = float(structural_similarity(sharp, restored, channel_axis=2, data_range=255))
        records.append({
            'image_id': row['image_id'], 'file_name': blurred_path.name,
            'true_length': row['blur_length'], 'true_angle': row['blur_angle'],
            'estimated_length': est_l, 'estimated_angle': round(est_a, 4),
            'length_error': abs(est_l - float(row['blur_length'])),
            'angle_error': round(angle_error(est_a, float(row['blur_angle'])), 4),
            'psnr': round(psnr, 6), 'ssim': round(ssim, 6),
            'runtime_ms': round(elapsed_ms, 3), 'spectral_score': round(float(notch_score), 6),
        })
        if show_progress and (i % 25 == 0 or i == len(rows)):
            print(f'  {i}/{len(rows)} images', flush=True)
    summary = {
        'fft_size': fft_size, 'angle_step': angle_step,
        'min_length': min_length, 'max_length': max_length, 'lambda_reg': lam,
        'count': len(records),
        'mean_psnr': round(float(np.mean([r['psnr'] for r in records])), 5),
        'mean_ssim': round(float(np.mean([r['ssim'] for r in records])), 6),
        'mean_length_error': round(float(np.mean([r['length_error'] for r in records])), 4),
        'mean_angle_error': round(float(np.mean([r['angle_error'] for r in records])), 4),
        'mean_runtime_ms': round(float(np.mean([r['runtime_ms'] for r in records])), 3),
    }
    return summary, records


def save_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', type=Path, default=DATA_DIR)
    p.add_argument('--results-dir', type=Path, default=RESULTS_DIR)
    p.add_argument('--lambda-json', type=Path, default=RESULTS_DIR / 'wiener_best_lambda.json')
    p.add_argument('--lambda-reg', type=float, default=None)
    p.add_argument('--fft-sizes', type=int, nargs='+', default=[256, 512])
    p.add_argument('--angle-steps', type=float, nargs='+', default=[3.0, 1.0])
    p.add_argument('--min-length', type=int, default=3)
    p.add_argument('--max-length', type=int, default=25)
    p.add_argument('--pad', type=int, default=None)
    p.add_argument('--limit', type=int, default=None, help='Number of original development images, not blurred variants')
    p.add_argument('--run-development', action='store_true', help='Run psf_estimation.py on all development images using the winning settings')
    p.add_argument('--save-per-image', action='store_true', help='Store a per-image diagnostics CSV for every candidate')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    if any(size < 128 or size % 2 for size in args.fft_sizes):
        p.error('--fft-sizes must be even integers >= 128')
    if any(step <= 0 or step > 30 for step in args.angle_steps):
        p.error('--angle-steps must be >0 and <=30')
    if args.min_length < 3 or args.max_length < args.min_length:
        p.error('Invalid length bounds')
    if args.pad is not None and args.pad < 0:
        p.error('--pad must be >= 0')
    if args.run_development and args.limit is not None:
        p.error('--run-development requires full development tuning; omit --limit')
    lam = read_lambda(args.lambda_json, args.lambda_reg)
    rows = read_development(args.data_dir, args.limit)
    configs = list(dict.fromkeys(product(args.fft_sizes, args.angle_steps)))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    print(f'Tuning on {len(rows)} development blur variants, {len(configs)} parameter combinations; fixed lambda={lam:g}', flush=True)
    summaries: list[dict] = []
    for idx, (size, step) in enumerate(configs, 1):
        print(f'[{idx}/{len(configs)}] fft_size={size}, angle_step={step:g}', flush=True)
        summary, records = evaluate_configuration(
            rows, args.data_dir, size, step, args.min_length, args.max_length, lam, args.pad)
        summaries.append(summary)
        print(f"  PSNR={summary['mean_psnr']:.3f} SSIM={summary['mean_ssim']:.4f} "
              f"angle_MAE={summary['mean_angle_error']:.2f}° "
              f"length_MAE={summary['mean_length_error']:.2f}px", flush=True)
        if args.save_per_image:
            save_csv(args.results_dir / 'psf_tuning_details' / f'fft{size}_step{step:g}.csv', records)
    save_csv(args.results_dir / 'psf_tuning_search.csv', summaries)
    # Main criterion: development mean PSNR; deterministic ties prefer SSIM,
    # then cheaper processing and coarser search (defined before inspecting test).
    best = max(summaries, key=lambda s: (s['mean_psnr'], s['mean_ssim'],
                                         -s['mean_runtime_ms'], s['angle_step']))
    best_json = args.results_dir / 'psf_best_params.json'
    payload = {
        'selection_split': 'development', 'selection_metric': 'mean_psnr',
        'development_rows_used': len(rows), 'development_is_subset': args.limit is not None,
        'fft_size': best['fft_size'], 'angle_step': best['angle_step'],
        'min_length': args.min_length, 'max_length': args.max_length,
        'lambda_reg': lam, 'pad': args.pad,
        'mean_psnr': best['mean_psnr'], 'mean_ssim': best['mean_ssim'],
        'mean_length_error': best['mean_length_error'],
        'mean_angle_error': best['mean_angle_error'],
    }
    with best_json.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')
    print(f'\nBest: FFT={best["fft_size"]}, angle-step={best["angle_step"]:g} | '
          f'PSNR={best["mean_psnr"]:.3f} dB')
    print(f'Saved: {args.results_dir / "psf_tuning_search.csv"}')
    print(f'Saved: {best_json}')
    print('\nTo generate final TEST images (only after full development tuning):')
    print('python src/motion_blur/psf_estimation.py --split test '
          f'--fft-size {best["fft_size"]} --angle-step {best["angle_step"]:g} '
          f'--min-length {args.min_length} --max-length {args.max_length} '
          f'--lambda-reg {lam:g}' + (f' --pad {args.pad}' if args.pad is not None else ''))
    if args.run_development:
        ns = argparse.Namespace(data_dir=args.data_dir, limit=None,
                                fft_size=int(best['fft_size']), angle_step=float(best['angle_step']),
                                min_length=args.min_length, max_length=args.max_length,
                                lambda_reg=lam, pad=args.pad)
        print('\nRunning final development restoration...', flush=True)
        psf_mod.run_split(ns, 'development')


if __name__ == '__main__':
    main()
