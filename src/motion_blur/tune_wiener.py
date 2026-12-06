"""Tune Wiener regularization on DEVELOPMENT data only, optionally run TEST.

Place at night-sight/src/motion_blur/tune_wiener.py.
Run from repository root:
  python src/motion_blur/tune_wiener.py --limit 5
  python src/motion_blur/tune_wiener.py --run-test

Requires src/motion_blur/wiener.py and src/evaluation/evaluate.py from the project.
The selection criterion is mean PSNR across development blur configurations;
the test set is NEVER used for lambda selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset" / "motion_blur"
COCO_DIR = ROOT / "dataset" / "coco" / "val2017"
RESULTS_DIR = ROOT / "results" / "motion_blur"

# Import the exact Wiener implementation that will later restore the test set.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wiener import wiener_deconvolution, resolve_input  # noqa: E402


def read_development_rows(data_dir: Path, limit: int | None) -> list[dict[str, str]]:
    metadata = data_dir / "development" / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing development metadata: {metadata}")
    with metadata.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {metadata}")
    required = {"image_id", "sharp_path", "blurred_path", "psf_path"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Missing metadata columns: {required - rows[0].keys()}")
    if limit is not None:
        ids = set(list(dict.fromkeys(r["image_id"] for r in rows))[:limit])
        rows = [r for r in rows if r["image_id"] in ids]
    return rows


def resolve_sharp(row: dict[str, str], coco_dir: Path) -> Path:
    p = Path(row["sharp_path"]).expanduser()
    if p.is_file():
        return p
    fallback = coco_dir / f"{int(row['image_id']):012d}.jpg"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Cannot locate sharp image for ID {row['image_id']}: {p}")


def read_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read image: {path}")
    return image


def tune(args: argparse.Namespace) -> tuple[float, list[dict[str, float | int]]]:
    rows = read_development_rows(args.data_dir, args.limit)
    print(f"Development configurations: {len(rows)}; lambda candidates: {args.lambda_values}", flush=True)
    totals = np.zeros(len(args.lambda_values), dtype=np.float64)
    psf_cache: dict[Path, np.ndarray] = {}
    # Only retain one pair of images at a time: safe for hundreds of COCO originals.
    for index, row in enumerate(rows, 1):
        sharp = read_color(resolve_sharp(row, args.coco_dir))
        blurred_path = resolve_input(row["blurred_path"], args.data_dir / "development", args.data_dir)
        blurred = read_color(blurred_path)
        if sharp.shape != blurred.shape:
            raise ValueError(f"Image size mismatch for {blurred_path.name}")
        psf_path = resolve_input(row["psf_path"], args.data_dir / "development", args.data_dir)
        if psf_path not in psf_cache:
            psf_cache[psf_path] = np.load(psf_path, allow_pickle=False)
        psf = psf_cache[psf_path]
        for j, lam in enumerate(args.lambda_values):
            restored = wiener_deconvolution(blurred, psf, lam, args.pad)
            # cv2.PSNR uses 8-bit image scale, same as evaluate.py.
            score = float(cv2.PSNR(sharp, restored))
            if not math.isfinite(score):
                raise ValueError(f"Non-finite PSNR for {blurred_path.name}, lambda={lam}")
            totals[j] += score
        if index % 50 == 0 or index == len(rows):
            print(f"Tuning: {index}/{len(rows)} configurations", flush=True)

    scores = totals / len(rows)
    results = [
        {"lambda_reg": lam, "mean_psnr": round(float(score), 6), "count": len(rows)}
        for lam, score in zip(args.lambda_values, scores)
    ]
    # Prefer smaller lambda on exact ties, deterministically.
    best_index = max(range(len(scores)), key=lambda i: (float(scores[i]), -args.lambda_values[i]))
    best_lambda = args.lambda_values[best_index]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "wiener_lambda_search.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["lambda_reg", "mean_psnr", "count"])
        writer.writeheader()
        writer.writerows(results)
    json_path = args.output_dir / "wiener_best_lambda.json"
    json_path.write_text(json.dumps({
        "selected_lambda": best_lambda,
        "selection_metric": "mean development PSNR (dB)",
        "development_configurations": len(rows),
        "is_partial_run": args.limit is not None,
        "pad": args.pad,
        "candidates": results,
    }, indent=2) + "\n", encoding="utf-8")
    print("\nDevelopment PSNR:")
    for item in results:
        print(f"  lambda={item['lambda_reg']:g}  mean PSNR={item['mean_psnr']:.4f} dB")
    print(f"Selected lambda: {best_lambda:g}")
    print(f"Saved: {csv_path}\nSaved: {json_path}")
    return best_lambda, results


def run_test(args: argparse.Namespace, best_lambda: float) -> None:
    if args.limit is not None:
        raise ValueError("Refusing --run-test with --limit: tune on full development data first")
    if not (args.data_dir / "test" / "metadata.csv").is_file():
        raise FileNotFoundError("Missing test metadata.csv")
    wiener_script = ROOT / "src" / "motion_blur" / "wiener.py"
    evaluate_script = ROOT / "src" / "evaluation" / "evaluate.py"
    for file in (wiener_script, evaluate_script):
        if not file.is_file():
            raise FileNotFoundError(f"Missing script: {file}")
    restore_cmd = [sys.executable, str(wiener_script), "--data-dir", str(args.data_dir),
                   "--split", "test", "--lambda-reg", str(best_lambda)]
    if args.pad is not None:
        restore_cmd += ["--pad", str(args.pad)]
    print("\nRestoring TEST images with fixed development-selected lambda...", flush=True)
    subprocess.run(restore_cmd, cwd=ROOT, check=True)
    eval_cmd = [sys.executable, str(evaluate_script),
                "--data-dir", str(args.data_dir), "--coco-dir", str(args.coco_dir),
                "--output-dir", str(args.output_dir), "--split", "test",
                "--methods", "blurred", "wiener_true_psf",
                "--comparisons", str(args.comparisons)]
    print("\nEvaluating TEST images (no parameter tuning)...", flush=True)
    subprocess.run(eval_cmd, cwd=ROOT, check=True)
    print(f"\nDone. Test evaluation: {args.output_dir / 'test' / 'summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--coco-dir", type=Path, default=COCO_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--lambda-values", type=float, nargs="+", default=[0.0001, 0.001, 0.01, 0.1])
    parser.add_argument("--limit", type=int, default=None, help="Development source-image count for smoke testing")
    parser.add_argument("--pad", type=int, default=None, help="Use same padding in tuning and final restoration")
    parser.add_argument("--run-test", action="store_true", help="After FULL tuning, restore and evaluate test data")
    parser.add_argument("--comparisons", type=int, default=10, help="Comparison figures in test evaluation")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.pad is not None and args.pad < 0:
        parser.error("--pad must be nonnegative")
    if args.comparisons < 0:
        parser.error("--comparisons must be nonnegative")
    if (not args.lambda_values or any(not math.isfinite(v) or v <= 0 for v in args.lambda_values)):
        parser.error("All lambda candidates must be positive finite numbers")
    if len(set(args.lambda_values)) != len(args.lambda_values):
        parser.error("Duplicate lambda values are not allowed")
    if args.run_test and args.limit is not None:
        parser.error("--run-test requires the full development set; omit --limit")
    best_lambda, _ = tune(args)
    if args.run_test:
        run_test(args, best_lambda)
    else:
        print("\nTune-only mode: no test images were touched. Add --run-test to complete the workflow.")

if __name__ == "__main__":
    main()
