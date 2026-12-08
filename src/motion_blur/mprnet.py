"""MPRNet deblurring for synthetic and real motion blur, with memory-safe tiled inference.

Drop-in replacement for src/motion_blur/mprnet.py in clv07/night-sight.

Examples (from repository root):
  python src/motion_blur/mprnet.py --data-dir dataset/real_motion_blur --split test --limit 1 --device cpu --tile-size 256 --overlap 32
  python src/motion_blur/mprnet.py --data-dir dataset/real_motion_blur --split test --device cuda --tile-size 256 --overlap 32

Outputs remain at <data-dir>/<split>/mprnet/<original-name>.
Inference-time records are appended per image to <data-dir>/<split>/mprnet_runtime.csv.

Tiled inference changes the receptive-field context relative to original full-image inference;
do not mix tiled and full-image outputs in the same scientific comparison.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path, PureWindowsPath
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset" / "motion_blur"
DEFAULT_MODEL_FILE = PROJECT_ROOT / "third_party" / "MPRNet" / "Deblurring" / "MPRNet.py"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "third_party" / "MPRNet" / "Deblurring" / "pretrained_models" / "model_deblurring.pth"

RUNTIME_COLUMNS = ["image_id", "split", "blur_length", "blur_angle", "device", "tile_size",
                   "overlap", "runtime_ms", "status", "blurred_path", "restored_path"]


def choose_device(choice: str) -> torch.device:
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu.")
    if choice == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS unavailable. Use --device cpu.")
    return torch.device(choice)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def load_architecture(model_file: Path):
    if not model_file.is_file():
        raise FileNotFoundError(f"Missing MPRNet source {model_file}; clone https://github.com/swz30/MPRNet into third_party/MPRNet")
    spec = importlib.util.spec_from_file_location("official_mprnet_deblurring", model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MPRNet


def load_model(model_file: Path, checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing pretrained Deblurring checkpoint {checkpoint_path}")
    model = load_architecture(model_file)()
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("PyTorch version must support weights_only=True") from exc
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise ValueError("Checkpoint missing state_dict")
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()


def resolve_blurred(raw_path: str, data_dir: Path, split: str) -> Path:
    source = Path(raw_path).expanduser()
    name = PureWindowsPath(raw_path).name
    choices = [source, PROJECT_ROOT / source, Path.cwd() / source,
               data_dir / split / source, data_dir / source, data_dir / split / "blurred" / name]
    for path in choices:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Cannot locate blurred image: {raw_path}")


def restore_image(model, bgr: np.ndarray, device: torch.device) -> np.ndarray:
    """Original implementation on ONE input patch, with official 8-pixel padding."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR image")
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device=device, dtype=torch.float32) / 255.0
    pad_h, pad_w = (-height) % 8, (-width) % 8
    if pad_h or pad_w:
        mode = "reflect" if pad_h < height and pad_w < width else "replicate"
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    with torch.inference_mode():
        outputs = model(tensor)
        prediction = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        if prediction.ndim != 4 or tuple(prediction.shape[:2]) != (1, 3):
            raise RuntimeError(f"Unexpected MPRNet output: {tuple(prediction.shape)}")
        prediction = prediction[..., :height, :width].clamp(0, 1)
        output = (prediction[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
    del tensor, outputs, prediction
    return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)


def restore_tiled(model, bgr: np.ndarray, device: torch.device, tile_size: int = 256, overlap: int = 32) -> np.ndarray:
    """Run at most tile_size x tile_size per model call; discard overlapped context margins.

    Image is split into non-overlapping cores of tile_size - 2 * overlap pixels;
    each core is inferred with up to 'overlap' surrounding input context.
    The output is assembled without changing the original resolution.
    """
    if tile_size == 0:
        return restore_image(model, bgr, device)
    if tile_size < 64 or tile_size % 8:
        raise ValueError("--tile-size must be 0 (full image) or a multiple of 8 >= 64")
    if overlap < 0 or overlap * 2 >= tile_size:
        raise ValueError("--overlap must be >= 0 and less than half the tile size")
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR image")
    h, w = bgr.shape[:2]
    core_size = tile_size - 2 * overlap
    out = np.empty_like(bgr)
    # Each output pixel is written exactly once, from a tile with nearby context.
    for y0 in range(0, h, core_size):
        y1 = min(y0 + core_size, h)
        for x0 in range(0, w, core_size):
            x1 = min(x0 + core_size, w)
            py0, py1 = max(0, y0 - overlap), min(h, y1 + overlap)
            px0, px1 = max(0, x0 - overlap), min(w, x1 + overlap)
            patch = bgr[py0:py1, px0:px1]
            restored = restore_image(model, patch, device)
            out[y0:y1, x0:x1] = restored[y0-py0:y1-py0, x0-px0:x1-px0]
            del restored
    return out


def load_rows(metadata_path: Path, limit: int | None) -> list[dict[str, str]]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing {metadata_path}")
    # utf-8-sig handles CSVs generated by Windows PowerShell 5.1.
    with metadata_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"image_id", "blurred_path"}.issubset(reader.fieldnames):
            raise ValueError(f"metadata.csv must contain image_id and blurred_path; got {reader.fieldnames}")
        rows = list(reader)
    if limit is not None:
        ids = set(list(dict.fromkeys(r["image_id"] for r in rows))[:limit])
        rows = [r for r in rows if r["image_id"] in ids]
    if not rows:
        raise ValueError(f"No image records in {metadata_path}")
    return rows


def save_image_atomic(path: Path, image: np.ndarray) -> None:
    """Write image to .partial.jpg/.partial.png then replace after complete encoding."""
    tmp = path.with_name(path.stem + ".partial" + path.suffix)
    params = [cv2.IMWRITE_JPEG_QUALITY, 100] if path.suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(tmp), image, params):
        raise OSError(f"Cannot write {tmp}")
    os.replace(tmp, path)


def log_runtime(path: Path, record: dict) -> None:
    """Append and flush one completed image immediately, preserving logs on interruption."""
    first = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUNTIME_COLUMNS)
        if first:
            writer.writeheader()
        writer.writerow(record)
        f.flush()
        os.fsync(f.fileno())


def process_split(model, device: torch.device, data_dir: Path, split: str,
                  limit: int | None, overwrite: bool, tile_size: int, overlap: int,
                  model_file: Path, checkpoint: Path) -> None:
    rows = load_rows(data_dir / split / "metadata.csv", limit)
    split_dir = data_dir / split
    out_dir = split_dir / "mprnet"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings_path = split_dir / "mprnet_inference.json"
    current = {"tile_size": tile_size, "overlap": overlap, "model_file": str(model_file.resolve()),
               "checkpoint": str(checkpoint.resolve()), "method": "core-with-overlapping-context"}
    # Prevent silently mixing old full-image and tiled inference outputs.
    old = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else None
    exists = any(out_dir.iterdir())
    if exists and not overwrite and old != current:
        raise RuntimeError("Existing MPRNet outputs have unknown/different inference settings. "
                           "Use --overwrite once to regenerate with current tiled settings; "
                           f"check {settings_path}.")
    settings_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    runtime_path = split_dir / "mprnet_runtime.csv"
    for index, row in enumerate(rows, 1):
        input_path = resolve_blurred(row["blurred_path"], data_dir, split)
        output_path = out_dir / input_path.name
        if output_path.is_file() and not overwrite:
            print(f"{split} {index}/{len(rows)} skipped existing {input_path.name}", flush=True)
            continue
        bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Failed to decode {input_path}")
        synchronize(device)
        start = perf_counter()
        result = restore_tiled(model, bgr, device, tile_size, overlap)
        synchronize(device)
        runtime_ms = round((perf_counter() - start) * 1000, 3)
        save_image_atomic(output_path, result)
        log_runtime(runtime_path, {
            "image_id": row["image_id"], "split": split,
            "blur_length": row.get("blur_length", ""), "blur_angle": row.get("blur_angle", ""),
            "device": str(device), "tile_size": tile_size, "overlap": overlap,
            "runtime_ms": runtime_ms, "status": "ok", "blurred_path": str(input_path),
            "restored_path": str(output_path.resolve()),
        })
        print(f"{split} {index}/{len(rows)} saved {output_path.name} ({runtime_ms:.1f} ms)", flush=True)
    print(f"Outputs: {out_dir}\nTiming log: {runtime_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("development", "test", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Process first N unique image IDs")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tile-size", type=int, default=256, help="Patch size; 0 = legacy full-image inference")
    parser.add_argument("--overlap", type=int, default=32, help="Context margin in pixels on each side of tile core")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.tile_size != 0 and (args.tile_size < 64 or args.tile_size % 8 or 2*args.overlap >= args.tile_size):
        parser.error("--tile-size must be multiple of 8 >=64 and overlap < tile-size/2")
    if args.overlap < 0:
        parser.error("--overlap must be >=0")
    if args.tile_size == 0 and args.overlap:
        parser.error("--tile-size 0 requires --overlap 0")
    device = choose_device(args.device)
    print(f"Device: {device}; tile size: {args.tile_size}; overlap: {args.overlap}", flush=True)
    model = load_model(args.model_file, args.checkpoint, device)
    for split in ("development", "test") if args.split == "both" else (args.split,):
        process_split(model, device, args.data_dir, split, args.limit, args.overwrite,
                      args.tile_size, args.overlap, args.model_file, args.checkpoint)


if __name__ == "__main__":
    main()
