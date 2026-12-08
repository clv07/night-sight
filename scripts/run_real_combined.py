"""Run A-I on real combined low-light/motion-blur photos.

Place in scripts/ alongside the existing resumable run_combined.py.
Input: dataset/real_combined/test/input/*.jpg|jpeg|png

From repo root:
  python scripts/run_real_combined.py --limit 1 --device cpu --only-prepare
  python scripts/run_real_combined.py --limit 1 --device cpu --methods A B C D E
  python scripts/run_real_combined.py --device cuda --mprnet-tile 256 --mprnet-overlap 32
  python scripts/run_real_combined.py --visualize-only --yolo --weights yolov8n.pt --device cuda

Reuses existing run_combined.py exactly; does NOT generate artificial blur.
All images are real, without a ground-truth sharp reference or annotations;
visualization is qualitative, not PSNR/SSIM or mAP evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from run_combined import (  # noqa: E402
    DEFAULT_MODEL_FILE, DEFAULT_CHECKPOINT, METHODS, run,
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NAMES = {
    "A": "Input", "B": "Estimated Wiener", "C": "CLAHE",
    "D": "Wiener + CLAHE", "E": "CLAHE + Wiener",
    "F": "MPRNet", "G": "Zero-DCE",
    "H": "MPRNet + Zero-DCE", "I": "Zero-DCE + MPRNet",
}


def prepare(input_dir: Path, base: Path) -> int:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Missing input directory: {input_dir}")
    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images found under {input_dir}")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Input image stems must be unique; e.g., 001.jpg and 001.png collide")
    base.mkdir(parents=True, exist_ok=True)
    manifest = base / "metadata.csv"
    rows = [{
        "id": p.stem,
        "dataset": "real",
        "source_path": str(p.resolve()),
        "input_path": str(p.resolve()),
        "length": "", "angle": "",  # Real-world blur: PSF unknown.
    } for p in paths]
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Real photos: {len(rows)}; manifest: {manifest}", flush=True)
    return len(rows)


def make_panel(img: np.ndarray, title: str, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    ratio = min(width / w, height / h)
    resized = cv2.resize(img, (max(1, round(w * ratio)), max(1, round(h * ratio))),
                         interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    panel = np.full((height + 34, width, 3), 244, dtype=np.uint8)
    y = 34 + (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    panel[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    cv2.putText(panel, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (30, 30, 30), 1, cv2.LINE_AA)
    return panel


def make_visuals(input_dir: Path, base: Path, keys: list[str], limit: int | None,
                 columns: int, width: int, height: int, yolo: bool, weights: Path,
                 device: str, conf: float, imgsz: int) -> None:
    if columns < 1 or width < 100 or height < 80:
        raise ValueError("--columns must be >=1, --panel-width >=100, --panel-height >=80")
    model = None
    if yolo:
        from ultralytics import YOLO
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        model = YOLO(str(weights))
    out_dir = ROOT / "results" / "real_combined" / ("comparisons_yolo" if yolo else "comparisons")
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if limit is not None:
        images = images[:limit]
    if not images:
        raise ValueError("No input images to visualize")
    detections = []
    for i, src in enumerate(images, 1):
        panels = []
        for key in keys:
            path = src if key == "A" else base / METHODS[key] / f"{src.stem}.png"
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(f"Missing/unreadable {path}; run the relevant method first")
            if model is not None:
                device_arg = "0" if device == "cuda" else (None if device == "auto" else device)
                prediction = model.predict(frame, conf=conf, imgsz=imgsz, device=device_arg, verbose=False)[0]
                if prediction.boxes is not None:
                    for box in prediction.boxes:
                        cls = int(box.cls[0].item())
                        detections.append({"image": src.name, "method": METHODS[key],
                                           "class": model.names[cls],
                                           "confidence": round(float(box.conf[0].item()), 5)})
                frame = prediction.plot()  # BGR ndarray with boxes, labels and scores.
            panels.append(make_panel(frame, NAMES[key], width, height))
        blank = np.full_like(panels[0], 244)
        while len(panels) % columns:
            panels.append(blank)
        rows = [np.hstack(panels[j:j + columns]) for j in range(0, len(panels), columns)]
        collage = np.vstack(rows)
        dest = out_dir / f"{src.stem}_comparison{'_yolo' if yolo else ''}.jpg"
        if not cv2.imwrite(str(dest), collage, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Cannot save {dest}")
        print(f"Visualized {i}/{len(images)}: {dest}", flush=True)
    if yolo:
        path = ROOT / "results" / "real_combined" / "yolo_predictions.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "method", "class", "confidence"])
            writer.writeheader()
            writer.writerows(detections)
        print(f"YOLO predictions: {path} (not ground-truth metrics)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "dataset" / "real_combined" / "test" / "input")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset" / "real_combined")
    parser.add_argument("--split", choices=("test",), default="test")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--mprnet-tile", type=int, default=256)
    parser.add_argument("--mprnet-overlap", type=int, default=32)
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--params", type=Path, default=ROOT / "configs" / "low_light_tuned.json")
    parser.add_argument("--lambda-json", type=Path, default=ROOT / "results" / "motion_blur" / "wiener_best_lambda.json")
    parser.add_argument("--wiener-lambda", type=float)
    parser.add_argument("--fft-size", type=int, default=256)
    parser.add_argument("--angle-step", type=float, default=3.0)
    parser.add_argument("--min-length", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-prepare", action="store_true")
    parser.add_argument("--visualize-only", action="store_true")
    parser.add_argument("--no-visualize", action="store_true")
    parser.add_argument("--yolo", action="store_true", help="Also create YOLO-boxed grids")
    parser.add_argument("--weights", type=Path, default=ROOT / "yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--panel-width", type=int, default=420)
    parser.add_argument("--panel-height", type=int, default=280)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.only_prepare and args.visualize_only:
        parser.error("Choose either --only-prepare or --visualize-only")
    if args.mprnet_tile != 0 and (args.mprnet_tile < 64 or args.mprnet_tile % 8):
        parser.error("--mprnet-tile must be 0 or a multiple of 8 >=64")
    if args.mprnet_overlap < 0 or (args.mprnet_tile and args.mprnet_overlap >= args.mprnet_tile):
        parser.error("--mprnet-overlap must be >=0 and smaller than tile")
    base = args.data_dir / "test" / "real"
    count = prepare(args.input_dir, base)
    if args.only_prepare:
        return
    if not args.visualize_only:
        # run_combined.run expects these standard fields; its method implementations
        # and safety/resumption logic are used without modification.
        args.datasets = ["real"]
        args.wiener_psf = "estimated"
        run(args)
    if not args.no_visualize:
        make_visuals(args.input_dir, base, args.methods, args.limit,
                     args.columns, args.panel_width, args.panel_height,
                     False, args.weights, args.device, args.conf, args.imgsz)
        if args.yolo:
            make_visuals(args.input_dir, base, args.methods, args.limit,
                         args.columns, args.panel_width, args.panel_height,
                         True, args.weights, args.device, args.conf, args.imgsz)
    print(f"Completed real combined workflow. Outputs: {base} and results/real_combined/", flush=True)


if __name__ == "__main__":
    main()
