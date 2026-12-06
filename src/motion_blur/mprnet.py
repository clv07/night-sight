"""Condition D: pretrained MPRNet (GoPro Deblurring) inference.

Place at: night-sight/src/motion_blur/mprnet.py
Run from the night-sight root, e.g.:
    python src/motion_blur/mprnet.py --split development --limit 2
    python src/motion_blur/mprnet.py --split both

Requires official model architecture and a downloaded Deblurring checkpoint:
    git clone https://github.com/swz30/MPRNet.git third_party/MPRNet
    # Download official Deblurring pretrained model (GoPro) and put it at
    # third_party/MPRNet/Deblurring/pretrained_models/model_deblurring.pth

Only restores images and records inference timings. Image quality / YOLO
metrics and comparison figures belong in src/evaluation/evaluate.py.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path, PureWindowsPath
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset" / "motion_blur"
DEFAULT_MODEL_FILE = PROJECT_ROOT / "third_party" / "MPRNet" / "Deblurring" / "MPRNet.py"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "third_party" / "MPRNet" / "Deblurring"
    / "pretrained_models" / "model_deblurring.pth"
)


def choose_device(choice: str) -> torch.device:
    if choice == "auto":
        if torch.cuda.is_available():
            choice = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            choice = "mps"
        else:
            choice = "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if choice == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but unavailable; try --device cpu")
    return torch.device(choice)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def load_architecture(model_file: Path):
    if not model_file.is_file():
        raise FileNotFoundError(
            f"Missing official architecture: {model_file}\n"
            "Clone https://github.com/swz30/MPRNet to third_party/MPRNet"
        )
    spec = importlib.util.spec_from_file_location("official_mprnet_deblurring", model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MPRNet architecture from {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MPRNet


def load_model(model_file: Path, checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}\n"
            "Download the official *Deblurring* pretrained checkpoint "
            "linked from https://github.com/swz30/MPRNet"
        )
    MPRNet = load_architecture(model_file)
    model = MPRNet()
    # Only load checkpoints you trust. weights_only avoids arbitrary pickle classes.
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("Use a modern PyTorch build supporting weights_only=True") from exc
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a valid state_dict")
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def resolve_blurred(raw_path: str, data_dir: Path, split: str) -> Path:
    # metadata may have been generated on another OS.
    source = Path(raw_path).expanduser()
    portable_name = PureWindowsPath(raw_path).name
    candidates = [source]
    if not source.is_absolute():
        candidates.extend((PROJECT_ROOT / source, Path.cwd() / source,
                           data_dir / split / source, data_dir / source))
    # Handles old absolute paths and moved repositories.
    candidates.append(data_dir / split / "blurred" / portable_name)
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Cannot find blurred image from metadata: {raw_path}")


def restore_image(model, bgr: np.ndarray, device: torch.device) -> np.ndarray:
    """One inference at original resolution, returning BGR uint8 image."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR image")
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device=device, dtype=torch.float32) / 255.0

    pad_h = (-height) % 8
    pad_w = (-width) % 8
    if pad_h or pad_w:
        # Match official reflect-padding approach; replicate for tiny images.
        mode = "reflect" if (pad_h < height and pad_w < width) else "replicate"
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)

    with torch.inference_mode():
        outputs = model(tensor)
        prediction = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        if prediction.ndim != 4 or prediction.shape[0] != 1 or prediction.shape[1] != 3:
            raise RuntimeError(f"Unexpected model output shape: {tuple(prediction.shape)}")
        prediction = prediction[..., :height, :width].clamp(0, 1)
        output = (prediction[0].permute(1, 2, 0).float().cpu().numpy() * 255).round()
    return cv2.cvtColor(output.astype(np.uint8), cv2.COLOR_RGB2BGR)


def load_rows(metadata_path: Path, limit: int | None) -> list[dict[str, str]]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    with metadata_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"image_id", "blurred_path"}.issubset(reader.fieldnames):
            raise ValueError("metadata.csv must include image_id and blurred_path")
        rows = list(reader)
    if limit is not None:
        ids = set(list(dict.fromkeys(row["image_id"] for row in rows))[:limit])
        rows = [row for row in rows if row["image_id"] in ids]
    if not rows:
        raise ValueError(f"No rows in {metadata_path}")
    return rows


def process_split(
    model, device: torch.device, data_dir: Path, split: str,
    limit: int | None, overwrite: bool,
) -> None:
    rows = load_rows(data_dir / split / "metadata.csv", limit)
    out_dir = data_dir / split / "mprnet"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    for index, row in enumerate(rows, 1):
        input_path = resolve_blurred(row["blurred_path"], data_dir, split)
        # Preserve original filename/suffix: existing evaluate.py and evaluate_yolo.py
        # expect exact filename matches across methods. Synthetic COCO uses .png.
        output_path = out_dir / input_path.name
        if output_path.is_file() and not overwrite:
            status = "skipped"
            runtime_ms: float | str = ""
        else:
            bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Failed to decode image: {input_path}")
            synchronize(device)
            start = perf_counter()
            restored = restore_image(model, bgr, device)
            synchronize(device)
            runtime_ms = round((perf_counter() - start) * 1000, 3)
            save_params = [cv2.IMWRITE_JPEG_QUALITY, 100] if output_path.suffix.lower() in (".jpg", ".jpeg") else []
            if not cv2.imwrite(str(output_path), restored, save_params):
                raise OSError(f"Cannot save image: {output_path}")
            status = "ok"
        results.append({
            "image_id": row["image_id"],
            "split": split,
            "blur_length": row.get("blur_length", ""),
            "blur_angle": row.get("blur_angle", ""),
            "device": str(device),
            "runtime_ms": runtime_ms,
            "status": status,
            "blurred_path": str(input_path),
            "restored_path": str(output_path.resolve()),
        })
        if index % 25 == 0 or index == len(rows):
            print(f"{split}: {index}/{len(rows)} processed")

    runtime_path = data_dir / split / "mprnet_runtime.csv"
    with runtime_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Restored images: {out_dir}\nTiming records: {runtime_path}")
    print("Note: skipped images have no new runtime measurement.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("development", "test", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Number of distinct COCO image IDs per split")
    parser.add_argument("--overwrite", action="store_true", help="Re-run and overwrite existing MPRNet outputs")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    device = choose_device(args.device)
    print(f"Using device: {device}")
    model = load_model(args.model_file, args.checkpoint, device)
    for split in ("development", "test") if args.split == "both" else (args.split,):
        process_split(model, device, args.data_dir, split, args.limit, args.overwrite)


if __name__ == "__main__":
    main()
