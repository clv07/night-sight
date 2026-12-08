r"""Generate four-column comparisons for real-world motion deblurring.

From the night-sight repository root:
    python scripts/generate_real_motion_comparisons.py
    python scripts/generate_real_motion_comparisons.py --yolo --weights .\yolov8n.pt --device 0

Inputs (same scene stem in all four folders):
    dataset/real_motion_blur/test/{blurred,wiener_estimated_psf,mprnet,mprnet_unsharp}/
Outputs:
    results/real_motion_blur/comparisons/<stem>_comparison.jpg
    results/real_motion_blur/comparisons_yolo/<stem>_comparison_yolo.jpg (with --yolo)

YOLO boxes are predictions for qualitative comparison, NOT ground-truth metrics.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

METHODS = [
    ("blurred", "Blurred input"),
    ("wiener_estimated_psf", "Estimated Wiener"),
    ("mprnet", "MPRNet"),
    ("mprnet_unsharp", "MPRNet + Unsharp"),
]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_matching(folder: Path, source: Path) -> Path | None:
    if not folder.is_dir():
        return None
    exact = folder / source.name
    if exact.is_file():
        return exact
    candidates = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
        and p.stem.casefold() == source.stem.casefold()
    ]
    if len(candidates) > 1:
        raise ValueError(f"Multiple files match {source.stem} in {folder}: {candidates}")
    return candidates[0] if candidates else None


def make_panel(image: np.ndarray, title: str, width: int, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    reduced = cv2.resize(
        image, new_size,
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.full((height + 48, width, 3), 240, dtype=np.uint8)
    y = 48 + (height - reduced.shape[0]) // 2
    x = (width - reduced.shape[1]) // 2
    canvas[y:y + reduced.shape[0], x:x + reduced.shape[1]] = reduced
    cv2.putText(canvas, title, (10, 31), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (30, 30, 30), 2, cv2.LINE_AA)
    return canvas


def save_comparison(images: list[np.ndarray], output: Path, width: int, height: int) -> None:
    panels = [
        make_panel(image, title, width, height)
        for image, (_, title) in zip(images, METHODS)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Unable to save {output}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("dataset/real_motion_blur/test"))
    p.add_argument("--output-dir", type=Path, default=Path("results/real_motion_blur"))
    p.add_argument("--width", type=int, default=480, help="Each panel's width")
    p.add_argument("--height", type=int, default=360, help="Each panel's image area height")
    p.add_argument("--yolo", action="store_true", help="Also save a comparison with YOLO prediction boxes")
    p.add_argument("--weights", type=Path, default=Path("yolov8n.pt"))
    p.add_argument("--device", default="cpu", help="YOLO device: cpu, 0, 1, etc.")
    p.add_argument("--conf", type=float, default=0.25, help="Prediction confidence threshold (not mAP)")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO inference resolution")
    args = p.parse_args()
    if args.width < 100 or args.height < 50:
        p.error("--width must be >=100 and --height >=50")
    if not (0 < args.conf <= 1):
        p.error("--conf must be in (0,1]")

    blurred_dir = args.data_dir / "blurred"
    if not blurred_dir.is_dir():
        raise FileNotFoundError(f"Missing {blurred_dir}")
    inputs = sorted(p for p in blurred_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not inputs:
        raise FileNotFoundError(f"No images found in {blurred_dir}")

    yolo = None
    if args.yolo:
        from ultralytics import YOLO
        if not args.weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {args.weights}")
        yolo = YOLO(str(args.weights))

    records = []
    complete = 0
    for idx, src in enumerate(inputs, 1):
        images = []
        missing = []
        for folder_name, _ in METHODS:
            match = find_matching(args.data_dir / folder_name, src)
            if match is None:
                missing.append(folder_name)
                continue
            image = cv2.imread(str(match), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Failed to read {match}")
            images.append(image)
        if missing:
            print(f"SKIP {src.name}: missing {', '.join(missing)}", flush=True)
            continue

        plain_path = args.output_dir / "comparisons" / f"{src.stem}_comparison.jpg"
        save_comparison(images, plain_path, args.width, args.height)

        if yolo is not None:
            plotted = []
            for image, (method, _) in zip(images, METHODS):
                result = yolo.predict(
                    source=image, imgsz=args.imgsz, conf=args.conf,
                    device=args.device, verbose=False,
                )[0]
                plotted.append(result.plot())  # BGR image with boxes and labels
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    records.append({
                        "image": src.name,
                        "method": method,
                        "class_name": result.names[class_id],
                        "confidence": round(float(box.conf[0].item()), 5),
                    })
            yolo_path = args.output_dir / "comparisons_yolo" / f"{src.stem}_comparison_yolo.jpg"
            save_comparison(plotted, yolo_path, args.width, args.height)
        complete += 1
        print(f"[{idx}/{len(inputs)}] Done: {src.name}", flush=True)

    if yolo is not None:
        csv_path = args.output_dir / "yolo_predictions.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "method", "class_name", "confidence"])
            writer.writeheader()
            writer.writerows(records)
        print(f"YOLO prediction listing: {csv_path}")
    print(f"Completed {complete}/{len(inputs)} four-column comparisons")


if __name__ == "__main__":
    main()
