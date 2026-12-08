"""Memory-conscious, resumable combined-artifact restoration.

Run from repository root:
  python scripts/run_combined.py --split dev --limit 3
  python scripts/run_combined.py --split test --methods A B C D E F G H I

Runs method-by-method, with exactly one neural model loaded at a time.
Intermediate outputs are reused from disk; each completed image is checkpointed.
MPRNet defaults to overlapping tiled inference (full-size outputs, no resizing).
NOTE: tiled MPRNet changes the inference protocol versus whole-image MPRNet;
report this, and keep tile settings fixed for dev and test comparisons.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from low_light.methods import build_methods, load_settings
from motion_blur.wiener import wiener_deconvolution
from motion_blur.psf_estimation import estimate_motion_psf
from motion_blur.mprnet import (DEFAULT_MODEL_FILE, DEFAULT_CHECKPOINT,
                                choose_device, load_model, restore_image)
from degradation.synthetic_blur import generate_motion_psf

METHODS = {
    "A": "input", "B": "wiener", "C": "clahe",
    "D": "wiener_clahe", "E": "clahe_wiener",
    "F": "mprnet", "G": "zero_dce",
    "H": "mprnet_zero_dce", "I": "zero_dce_mprnet",
}
# Persist dependencies to disk; no need to hold MPRNet and Zero-DCE concurrently.
DEPENDENCIES = {"D": ("B",), "E": ("C",), "H": ("F",), "I": ("G",)}
FIELDS = ("id", "dataset", "method", "runtime_ms", "stage_runtime_ms", "output_path", "signature")


def read_metadata(path: Path, limit: int | None) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; generate combined dataset first")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows in {path}")
    if limit is not None:
        ids = set(list(dict.fromkeys(r["source_path"] for r in rows))[:limit])
        rows = [r for r in rows if r["source_path"] in ids]
    return rows


def check_image(img: np.ndarray, original: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.shape != original.shape or img.dtype != np.uint8:
        raise ValueError(f"{name}: expected {original.shape}/uint8, got {getattr(img, 'shape', None)}/{getattr(img, 'dtype', None)}")
    return img


def method_path(base: Path, key: str, row: dict[str, str]) -> Path:
    return base / METHODS[key] / f"{row['id']}.png"


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Unreadable image: {path}")
    return img


def atomic_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".partial.png")
    try:
        if not cv2.imwrite(str(temp), img):
            raise OSError(f"Cannot save {temp}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_csv(path: Path, values: dict[tuple[str, str], dict]) -> None:
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(values.values())
    os.replace(temp, path)


def load_timings(path: Path) -> dict[tuple[str, str], dict]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    return {(r["id"], r["method"]): {field: r.get(field, "") for field in FIELDS} for r in records}


def tiled_mprnet(model, image: np.ndarray, device, tile: int, overlap: int) -> np.ndarray:
    """Restore same-sized image in overlapping patches with feathered seams.

    The model never sees more than tile x tile pixels (except on small images).
    This reduces peak activation memory, at the cost of local-only context.
    """
    h, w = image.shape[:2]
    if tile == 0 or (h <= tile and w <= tile):
        return restore_image(model, image, device)
    step = tile - overlap
    if step <= 0:
        raise ValueError("mprnet-overlap must be smaller than mprnet-tile")

    def starts(n: int) -> list[int]:
        if n <= tile:
            return [0]
        positions = list(range(0, n - tile + 1, step))
        if positions[-1] != n - tile:
            positions.append(n - tile)
        return positions

    result = np.zeros((h, w, 3), dtype=np.float32)
    total = np.zeros((h, w, 1), dtype=np.float32)
    for top in starts(h):
        for left in starts(w):
            patch = image[top:min(top + tile, h), left:min(left + tile, w)]
            restored = restore_image(model, patch, device)
            ph, pw = patch.shape[:2]
            wy = np.ones(ph, np.float32)
            wx = np.ones(pw, np.float32)
            feather_y = min(overlap, ph // 2)
            feather_x = min(overlap, pw // 2)
            if feather_y:
                ramp = np.linspace(0.0, 1.0, feather_y + 2, dtype=np.float32)[1:-1]
                if top > 0: wy[:feather_y] = ramp
                if top + ph < h: wy[-feather_y:] = ramp[::-1]
            if feather_x:
                ramp = np.linspace(0.0, 1.0, feather_x + 2, dtype=np.float32)[1:-1]
                if left > 0: wx[:feather_x] = ramp
                if left + pw < w: wx[-feather_x:] = ramp[::-1]
            weights = (wy[:, None] * wx[None, :])[:, :, None]
            result[top:top + ph, left:left + pw] += restored.astype(np.float32) * weights
            total[top:top + ph, left:left + pw] += weights
    return np.clip(np.rint(result / np.maximum(total, 1e-7)), 0, 255).astype(np.uint8)


def expanded_methods(requested: list[str]) -> list[str]:
    needed = set(requested)
    def add(k: str) -> None:
        for dep in DEPENDENCIES.get(k, ()):
            if dep not in needed:
                needed.add(dep)
                add(dep)
    for k in requested:
        add(k)
    return [k for k in METHODS if k in needed]


def clear_device_cache(device) -> None:
    """Call only after model/function references have been released."""
    gc.collect()
    if device is not None:
        if device.type == "cuda":
            import torch
            torch.cuda.empty_cache()
        elif device.type == "mps":
            import torch
            torch.mps.empty_cache()


def model_identity(path: Path) -> dict:
    """Cheap model identity for avoiding unsafe reuse after checkpoint changes."""
    if not path.is_file():
        return {"path": str(path), "missing": True}
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def image_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def signature_for(key: str, row: dict, args, settings: dict, base: Path) -> str:
    """Hash settings + source/dependency file identities to invalidate stale results."""
    current_input = Path(row["input_path"])
    dependencies = {METHODS[k]: image_identity(method_path(base, k, row))
                    for k in DEPENDENCIES.get(key, ())}
    method_settings = {"key": key, "source": image_identity(current_input),
                       "dependency_files": dependencies}
    if key in ("B", "E"):
        method_settings.update({"wiener_psf": args.wiener_psf, "wiener_lambda": args.wiener_lambda,
                               "fft_size": args.fft_size, "angle_step": args.angle_step,
                               "min_length": args.min_length, "max_length": args.max_length,
                               "length": row["length"], "angle": row["angle"]})
    if key in ("C", "D"):
        method_settings["clahe"] = {"clip": 2.0, "tiles": [8, 8]}
    if key in ("G", "H"):
        method_settings.update({"zero_dce": settings, "weight": model_identity(ROOT / "weights" / "zero_dce" / "Epoch99.pth")})
    if key in ("F", "I"):
        method_settings.update({"mprnet_tile": args.mprnet_tile, "mprnet_overlap": args.mprnet_overlap,
                                "checkpoint": model_identity(args.checkpoint), "architecture": model_identity(args.model_file)})
    # The old file is recomputed because it has no signature. The new file is safely resumable.
    return hashlib.sha256(json.dumps(method_settings, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def run(args: argparse.Namespace) -> None:
    settings, source = load_settings(args.params)
    print(f"Low-light parameters from {source}: {settings}", flush=True)
    plan = expanded_methods(args.methods)
    print("Method order (including prerequisites): " + " ".join(plan), flush=True)
    needs_wiener = any(k in plan for k in "BE")
    if needs_wiener and args.wiener_lambda is None:
        if not args.lambda_json.is_file():
            raise FileNotFoundError(f"Missing Wiener lambda: {args.lambda_json}; pass --wiener-lambda VALUE")
        args.wiener_lambda = float(json.loads(args.lambda_json.read_text(encoding="utf-8"))["selected_lambda"])
    if needs_wiener and (not np.isfinite(args.wiener_lambda) or args.wiener_lambda <= 0):
        raise ValueError("Wiener lambda must be positive")
    manifests = {}
    timings = {}
    for dataset in args.datasets:
        base = args.data_dir / args.split / dataset
        manifests[dataset] = (base, read_metadata(base / "metadata.csv", args.limit))
        timings[dataset] = load_timings(base / "runtime.csv")

    # A method at a time: load only its relevant neural model, process both datasets,
    # then free it before starting the next method.
    for key in plan:
        print(f"\n== {key}: {METHODS[key]} ==", flush=True)
        # Critical on memory-constrained machines: do not load a neural model at
        # all when all outputs from a previous run match the current protocol.
        pending = 0
        for dataset, (base, rows) in manifests.items():
            for row in rows:
                dest = method_path(base, key, row)
                record = timings[dataset].get((row["id"], METHODS[key]), {})
                if (args.overwrite or not dest.is_file() or not record.get("stage_runtime_ms")
                        or record.get("signature") != signature_for(key, row, args, settings, base)):
                    pending += 1
        if pending == 0:
            print(" All outputs match current settings; skipping model load.", flush=True)
            continue
        print(f" Pending outputs: {pending}", flush=True)
        model, device, ll_methods = None, None, {}
        try:
            if key in ("F", "I", "H"):
                # H only applies Zero-DCE to already saved F; no MPRNet needed.
                if key in ("F", "I"):
                    device = choose_device(args.device)
                    model = load_model(args.model_file, args.checkpoint, device)
                    print(f"MPRNet device: {device}, tile={args.mprnet_tile}, overlap={args.mprnet_overlap}", flush=True)
            if key in ("C", "D", "E"):
                ll_methods = build_methods(["B"], **settings, device=None if args.device == "auto" else args.device)
            elif key in ("G", "H"):
                ll_methods = build_methods(["D"], **settings, device=None if args.device == "auto" else args.device)
            # I reads already enhanced G from disk; no Zero-DCE loaded here.

            def wiener(img: np.ndarray, row: dict[str, str]) -> np.ndarray:
                if args.wiener_psf == "true":
                    psf = generate_motion_psf(int(row["length"]), float(row["angle"]))
                else:
                    psf, *_ = estimate_motion_psf(img, args.fft_size, args.angle_step,
                                                  args.min_length, args.max_length)
                return wiener_deconvolution(img, psf, regularization=args.wiener_lambda)

            def apply(inp: np.ndarray, row: dict[str, str], base: Path) -> np.ndarray:
                if key == "A": return inp.copy()
                if key == "B": return wiener(inp, row)
                if key == "C": return ll_methods["B"](inp)
                if key == "D": return ll_methods["B"](read_image(method_path(base, "B", row)))
                if key == "E": return wiener(read_image(method_path(base, "C", row)), row)
                if key == "F": return tiled_mprnet(model, inp, device, args.mprnet_tile, args.mprnet_overlap)
                if key == "G": return ll_methods["D"](inp)
                if key == "H": return ll_methods["D"](read_image(method_path(base, "F", row)))
                if key == "I": return tiled_mprnet(model, read_image(method_path(base, "G", row)), device,
                                                      args.mprnet_tile, args.mprnet_overlap)
                raise KeyError(key)

            for dataset, (base, rows) in manifests.items():
                history = timings[dataset]
                processed, skipped = 0, 0
                for index, row in enumerate(rows, 1):
                    dest = method_path(base, key, row)
                    record_key = (row["id"], METHODS[key])
                    signature = signature_for(key, row, args, settings, base)
                    if (dest.is_file() and not args.overwrite and record_key in history
                            and history[record_key].get("stage_runtime_ms")
                            and history[record_key].get("signature") == signature):
                        skipped += 1
                        continue
                    # If output exists without timing record (e.g. interrupted old run),
                    # recalculate it once to preserve consistent runtime statistics.
                    inp = read_image(Path(row["input_path"]))
                    start = perf_counter()
                    out = check_image(apply(inp, row, base), inp, METHODS[key])
                    elapsed = (perf_counter() - start) * 1000
                    # Cascade runtime is cumulative across its two required stages,
                    # not merely the time spent on its second-stage operation.
                    dependency_ms = sum(float(history[(row["id"], METHODS[d])]["runtime_ms"])
                                        for d in DEPENDENCIES.get(key, ()))
                    total_ms = elapsed + dependency_ms
                    atomic_png(dest, out)
                    history[record_key] = {
                        "id": row["id"], "dataset": dataset, "method": METHODS[key],
                        "runtime_ms": round(total_ms, 3),
                        "stage_runtime_ms": round(elapsed, 3),
                        "output_path": str(dest.resolve()),
                        "signature": signature,
                    }
                    atomic_csv(base / "runtime.csv", history)
                    processed += 1
                    if index % 10 == 0 or index == len(rows):
                        print(f" {dataset}: {index}/{len(rows)} processed={processed} skipped={skipped}", flush=True)
                print(f" {dataset}: finished {len(rows)} | new={processed} reused={skipped}", flush=True)
        finally:
            # `apply` closes over both the model and bound Zero-DCE functions.
            # Drop that closure before clearing the GPU allocator cache.
            if "apply" in locals():
                del apply
            if "wiener" in locals():
                del wiener
            ll_methods.clear()
            model = None
            ll_methods = None
            clear_device_cache(device)

    meta = {
        "schema": "combined_methodwise_v2", "requested_methods": args.methods,
        "executed_methods": plan, "low_light_params": settings,
        "wiener_psf": args.wiener_psf, "wiener_lambda": args.wiener_lambda,
        "fft_size": args.fft_size, "angle_step": args.angle_step,
        "min_length": args.min_length, "max_length": args.max_length,
        "mprnet_tile": args.mprnet_tile, "mprnet_overlap": args.mprnet_overlap,
        "device": args.device, "model_file": str(args.model_file),
        "checkpoint": str(args.checkpoint),
        "note": "MPRNet tiled inference (if tile > 0); runtime_ms for cascades sums the operation timings; stage_runtime_ms measures its final stage (includes reading any intermediate PNG).",
    }
    for dataset, (base, _) in manifests.items():
        (base / "run_settings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Completed. Existing outputs are reused by default; --overwrite recomputes them.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--datasets", nargs="+", choices=("lol", "exdark"), default=["lol", "exdark"])
    p.add_argument("--data-dir", type=Path, default=ROOT / "dataset" / "combined")
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--params", type=Path, default=ROOT / "configs" / "low_light_tuned.json")
    p.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    p.add_argument("--mprnet-tile", type=int, default=256, help="MPRNet tile size in pixels; 0 disables tiling")
    p.add_argument("--mprnet-overlap", type=int, default=32, help="Feather overlap between adjacent tiles")
    p.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--lambda-json", type=Path, default=ROOT / "results" / "motion_blur" / "wiener_best_lambda.json")
    p.add_argument("--wiener-lambda", type=float, default=None)
    p.add_argument("--wiener-psf", choices=("estimated", "true"), default="estimated")
    p.add_argument("--fft-size", type=int, default=256)
    p.add_argument("--angle-step", type=float, default=3.0)
    p.add_argument("--min-length", type=int, default=3)
    p.add_argument("--max-length", type=int, default=25)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1: p.error("--limit must be positive")
    if len(set(args.methods)) != len(args.methods): p.error("Duplicate methods")
    if args.mprnet_tile != 0 and (args.mprnet_tile < 64 or args.mprnet_tile % 8 != 0):
        p.error("--mprnet-tile must be 0 or a multiple of 8 >=64")
    if args.mprnet_overlap < 0 or (args.mprnet_tile and args.mprnet_overlap >= args.mprnet_tile):
        p.error("--mprnet-overlap must be >=0 and smaller than --mprnet-tile")
    run(args)


if __name__ == "__main__":
    main()
