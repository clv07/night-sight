"""Condition C: blind linear-motion PSF estimation + Wiener restoration.

Place at: night-sight/src/motion_blur/psf_estimation.py
Run from the repository root (no ground-truth PSF is read for restoration):

    python src/motion_blur/psf_estimation.py --split development --limit 10 --lambda-reg 0.001
    python src/motion_blur/psf_estimation.py --split test  # reads best-lambda JSON

Estimation: log FFT magnitude -> spectral detrending -> Radon orientation
-> spectral minima spacing -> discrete line kernel. Ground-truth length/angle
in metadata are used ONLY to report errors on synthetic images.

This is a heuristic blind estimator. Tune estimator parameters on the
DEVELOPMENT split only; never change them based on the TEST results.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.transform import radon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "dataset" / "motion_blur"

# Import the shared Condition B Wiener implementation, not another copy.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wiener import wiener_deconvolution  # noqa: E402


def make_motion_psf(length: int, angle: float) -> np.ndarray:
    """Reproduce synthetic_blur.py's discrete cv2.line kernel construction.

    Important: the angle uses image (x right, y down) coordinates. No
    true-PSF metadata or saved PSF file is used by this function.
    """
    length = int(length)
    if length < 3 or length % 2 != 1:
        raise ValueError("Estimated PSF length must be an odd integer >= 3")
    k = np.zeros((length, length), np.float32)
    center = (length - 1) / 2
    theta = np.deg2rad(angle)
    dx, dy = center * np.cos(theta), center * np.sin(theta)
    p1 = (round(center - dx), round(center - dy))
    p2 = (round(center + dx), round(center + dy))
    cv2.line(k, p1, p2, 1.0, thickness=1, lineType=cv2.LINE_8)
    k /= k.sum()
    return k


def spectral_profile(image: np.ndarray, fft_size: int = 256) -> np.ndarray:
    """Make a detrended, centered log-FFT spectrum for orientation analysis."""
    if image is None or image.ndim not in (2, 3):
        raise ValueError("Expected a grayscale or BGR image")
    if fft_size < 128 or fft_size % 2:
        raise ValueError("fft_size must be even and >=128")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Resize to a square before the FFT, rather than resizing a spectrum
    # after the FFT. Use a centered square crop to avoid anisotropic scaling.
    h, w = gray.shape
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    cropped = gray[top:top + side, left:left + side]
    # Maintain the actual pixel-frequency axis when image is large: a
    # centered spatial patch is preferable to shrinking away blur pixels.
    if side >= fft_size:
        off = (side - fft_size) // 2
        patch = cropped[off:off + fft_size, off:off + fft_size]
    else:
        patch = cv2.resize(cropped, (fft_size, fft_size), interpolation=cv2.INTER_LINEAR)
    x = patch.astype(np.float32)
    x = (x - float(x.mean())) * np.outer(np.hanning(fft_size), np.hanning(fft_size))
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x))))
    # Remove the general radial/low-frequency decay that dominates the Radon
    # projection, leaving approximately narrow stripes/zeros of the PSF.
    lowpass = cv2.GaussianBlur(spectrum.astype(np.float32), (0, 0), sigmaX=9)
    detail = (spectrum - lowpass).astype(np.float32)
    yy, xx = np.ogrid[:fft_size, :fft_size]
    inside = (xx - fft_size // 2) ** 2 + (yy - fft_size // 2) ** 2 <= (fft_size // 2 - 1) ** 2
    detail[~inside] = 0
    return detail


def _profile_scores(spectrum: np.ndarray, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radon projections indexed by normal angles and their stripe scores."""
    projections = radon(spectrum, theta=angles, circle=True, preserve_range=True)
    # A repeated dark stripe pattern produces strong changes along the
    # direction normal to the stripes (Radon detector coordinate).
    c = projections.shape[0] // 2
    detail = projections - gaussian_filter1d(projections, sigma=9, axis=0)
    # Ignore DC and the very high frequencies where scene noise dominates.
    lo, hi = max(5, int(0.035 * projections.shape[0])), int(0.42 * projections.shape[0])
    distances = np.abs(np.arange(projections.shape[0]) - c)
    mask = (distances >= lo) & (distances <= hi)
    scores = np.mean(detail[mask] ** 2, axis=0)
    # Score may favor scene content; report it, don't claim infallibility.
    return projections, scores


def estimate_blur_angle(image: np.ndarray, fft_size: int = 256,
                        angle_step: float = 3.0) -> tuple[float, np.ndarray]:
    """Estimate blur direction in [0,180) via a Radon transform.

    Radon theta is the normal of each line in the log spectrum: the dark
    stripes are perpendicular to the motion direction, so their normal
    corresponds to the motion angle. In image coordinates, the y-axis
    points down, which is the convention of the blur generator.
    """
    if angle_step <= 0 or angle_step > 30:
        raise ValueError("angle_step must be >0 and <=30")
    spec = spectral_profile(image, fft_size)
    angles = np.arange(0, 180, angle_step, dtype=float)
    _, scores = _profile_scores(spec, angles)
    best = float(angles[int(np.argmax(scores))])
    # A small local sweep reduces 3-degree grid quantization errors.
    refine = (best + np.linspace(-angle_step, angle_step, 7)) % 180
    _, local_scores = _profile_scores(spec, refine)
    radon_normal = float(refine[int(np.argmax(local_scores))])
    # Radon theta uses a Cartesian normal (y upward), whereas OpenCV
    # blur angles use image coordinates (y downward).
    return float((180.0 - radon_normal) % 180.0), spec


def estimate_blur_length(spectrum: np.ndarray, angle: float,
                         min_length: int = 3, max_length: int = 25) -> tuple[int, float]:
    """Estimate effective blur span from periodic minima of Radon projections.

    Frequency of the first approximate sinc zero is 1 / effective_length.
    Discrete diagonal lines may have effective length different from the
    nominal PSF matrix size; the returned odd length is approximate.
    """
    if min_length < 3 or max_length < min_length:
        raise ValueError("Invalid length bounds")
    if min_length % 2 == 0:
        min_length += 1
    if max_length % 2 == 0:
        max_length -= 1
    if max_length < min_length:
        raise ValueError("No odd length candidates in bounds")
    radon_angle = (180.0 - angle) % 180.0
    proj = radon(spectrum, theta=[radon_angle], circle=True, preserve_range=True)[:, 0]
    smooth = gaussian_filter1d(proj, sigma=1.5)
    trend = gaussian_filter1d(smooth, sigma=12)
    detail = smooth - trend
    n = len(detail)
    c = n // 2
    # Match dark notches at multiples of the spatial-frequency period:
    # Δf ~= 1/L, or Δbin ~= n/L. Use a contrast (between-notch minus
    # at-notch) to avoid selecting arbitrary low-power regions.
    best_score, best_len = -float("inf"), min_length
    for length in range(min_length, max_length + 1, 2):
        spacing = n / float(length)
        notches = []
        between = []
        for m in range(1, min(4, max(2, int(0.43 * length)))):
            d = m * spacing
            if d >= n * 0.44:
                break
            for sign in (-1, +1):
                i = int(round(c + sign * d))
                j = int(round(c + sign * (d - 0.5 * spacing)))
                if 1 <= i < n - 1 and 1 <= j < n - 1:
                    notches.append(float(detail[i - 1:i + 2].mean()))
                    between.append(float(detail[j - 1:j + 2].mean()))
        if not notches:
            continue
        score = float(np.mean(between) - np.mean(notches))
        if score > best_score:
            best_score, best_len = score, length
    return best_len, best_score


def estimate_motion_psf(image: np.ndarray, fft_size: int = 256,
                        angle_step: float = 3.0, min_length: int = 3,
                        max_length: int = 25) -> tuple[np.ndarray, int, float, float]:
    """Return (kernel, estimated_length, estimated_angle, notch_score)."""
    angle, spectrum = estimate_blur_angle(image, fft_size, angle_step)
    length, score = estimate_blur_length(spectrum, angle, min_length, max_length)
    return make_motion_psf(length, angle), length, angle, score


def _resolve_blurred(row: dict, data_dir: Path, split: str) -> Path:
    raw = Path(row["blurred_path"]).expanduser()
    for candidate in (raw, PROJECT_ROOT / raw, data_dir / split / raw,
                      data_dir / split / "blurred" / raw.name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot locate blurred image {raw}")


def _angle_error(estimate: float, truth: float) -> float:
    # Linear motion is 180-degree periodic.
    delta = abs((estimate - truth) % 180)
    return min(delta, 180 - delta)


def run_split(args: argparse.Namespace, split: str) -> None:
    metadata = args.data_dir / split / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing {metadata}")
    with metadata.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"image_id", "blurred_path"}.issubset(rows[0]):
        raise ValueError(f"Missing required columns in {metadata}")
    if args.limit is not None:
        ids = set(list(dict.fromkeys(r["image_id"] for r in rows))[:args.limit])
        rows = [r for r in rows if r["image_id"] in ids]

    out_dir = args.data_dir / split / "wiener_estimated_psf"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(rows, 1):
        path = _resolve_blurred(row, args.data_dir, split)
        blurred = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if blurred is None:
            raise OSError(f"Unable to decode {path}")
        start = perf_counter()
        estimated_psf, length, angle, score = estimate_motion_psf(
            blurred, args.fft_size, args.angle_step,
            args.min_length, args.max_length)
        restored = wiener_deconvolution(blurred, estimated_psf,
                                        regularization=args.lambda_reg, pad=args.pad)
        runtime_ms = (perf_counter() - start) * 1000
        target = out_dir / path.name
        if not cv2.imwrite(str(target), restored):
            raise OSError(f"Cannot write {target}")
        record = {
            "image_id": row["image_id"], "split": split,
            "blurred_path": str(path), "restored_path": str(target.resolve()),
            "estimated_length": length, "estimated_angle": round(angle, 3),
            "spectral_score": round(score, 5), "lambda_reg": args.lambda_reg,
            "runtime_ms": round(runtime_ms, 3),
            "true_length": row.get("blur_length", ""),
            "true_angle": row.get("blur_angle", ""),
            "length_error": "", "angle_error": "",
        }
        # Truth is used only AFTER estimation/restoration, for diagnostics.
        if row.get("blur_length") and row.get("blur_angle"):
            record["length_error"] = abs(length - float(row["blur_length"]))
            record["angle_error"] = round(_angle_error(angle, float(row["blur_angle"])), 3)
        records.append(record)
        if i % 25 == 0 or i == len(rows):
            print(f"{split}: processed {i}/{len(rows)} | last L={length}, A={angle:.1f}", flush=True)

    out_csv = args.data_dir / split / "psf_estimation_results.csv"
    if records:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    errors = [float(r["angle_error"]) for r in records if r["angle_error"] != ""]
    print(f"Saved {len(records)} restorations to {out_dir}")
    print(f"Saved estimated PSF diagnostics to {out_csv}")
    if errors:
        print(f"Mean angular error (diagnostic only): {np.mean(errors):.2f} degrees")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--split", choices=("development", "test", "both"), default="development")
    p.add_argument("--limit", type=int, default=None, help="Number of distinct source images, not blur variants")
    p.add_argument("--lambda-reg", type=float, default=None, help="Fixed lambda selected on development; overrides JSON")
    p.add_argument("--lambda-json", type=Path, default=PROJECT_ROOT / "results" / "motion_blur" / "wiener_best_lambda.json", help="JSON with selected_lambda from tune_wiener.py")
    p.add_argument("--pad", type=int, default=None, help="Wiener reflect padding; default shared wiener.py behavior")
    p.add_argument("--fft-size", type=int, default=256)
    p.add_argument("--angle-step", type=float, default=3.0)
    p.add_argument("--min-length", type=int, default=3)
    p.add_argument("--max-length", type=int, default=25)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >=1")
    if args.lambda_reg is None:
        if not args.lambda_json.is_file():
            p.error(f"No --lambda-reg supplied and no best-lambda file found: {args.lambda_json}")
        with args.lambda_json.open(encoding="utf-8") as f:
            args.lambda_reg = float(json.load(f)["selected_lambda"])
        print(f"Loaded development-selected lambda={args.lambda_reg:g} from {args.lambda_json}")
    if args.lambda_reg <= 0 or not np.isfinite(args.lambda_reg):
        p.error("--lambda-reg must be positive and finite")
    for split in (("development", "test") if args.split == "both" else (args.split,)):
        run_split(args, split)


if __name__ == "__main__":
    main()
