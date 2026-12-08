"""Evaluate combined restoration outputs (LOL quality, ExDark frozen YOLO, runtime).

Place in scripts/evaluate_combined.py. Must run run_combined.py first.
  python scripts/evaluate_combined.py --split dev --limit 3 --only quality runtime --comparisons 2
  python scripts/evaluate_combined.py --split test --only quality detection runtime --comparisons 8
  python scripts/evaluate_combined.py --split test --only visualization --comparisons 12 --weights ./yolov8n.pt --device 0

Windows-compatible YOLO validation: creates a temporary ordinary copied images/
labels/ directory (not symlinks). Retains original ExDark labels and fixed weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
from evaluation.metrics import DETECTOR_WEIGHTS, DETECT_IMGSZ, DETECT_CONF, DETECT_IOU
from run_combined import METHODS, read_metadata


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {path}")


def read_image(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Cannot load {path}")
    return im


def output_path(base: Path, row: dict, key: str) -> Path:
    path = base / METHODS[key] / (row["id"] + ".png")
    if not path.is_file():
        raise FileNotFoundError(f"Missing method {key} output: {path}; run scripts/run_combined.py first")
    return path


def comparisons(out_dir: Path, base: Path, rows: list[dict], methods: list[str], n: int,
                columns: int = 4, panel_width: int = 400) -> None:
    """Save PPT-friendly multi-row grids (default four columns, three rows for ten panels).

    Reference and input appear first; following panels preserve the selected method order.
    Each image is letterboxed to the same size without changing its aspect ratio.
    """
    if not n:
        return
    chosen = np.linspace(0, len(rows) - 1, min(n, len(rows)), dtype=int)
    folder = out_dir / "comparisons"
    folder.mkdir(parents=True, exist_ok=True)
    header_h, gap = 38, 10
    for i in chosen:
        row = rows[int(i)]
        files = [("Combined Input", Path(row["input_path"]))]
        if row.get("reference_path"):
            files.insert(0, ("Normal-light Reference", Path(row["reference_path"])))
        files.extend((METHODS[k], output_path(base, row, k)) for k in methods if k != "A")

        originals = [(label, read_image(path)) for label, path in files]
        output = folder / (row["id"] + ".jpg")
        save_panel_grid(originals, output, columns, panel_width)
    print(f"Saved {len(chosen)} PPT-friendly comparison grids ({columns} columns) to {folder}")


def save_panel_grid(panels: list[tuple[str, np.ndarray]], output: Path,
                    columns: int = 4, panel_width: int = 400) -> None:
    """Draw a labeled multi-row grid from BGR images without distorting their aspect ratios."""
    if not panels:
        raise ValueError("No images for comparison")
    header_h, gap = 38, 10
    aspect_ratios = [im.shape[0] / im.shape[1] for _, im in panels]
    content_h = max(1, round(panel_width * max(aspect_ratios)))
    cell_h = header_h + content_h
    nrows = (len(panels) + columns - 1) // columns
    canvas = np.full((nrows * cell_h + (nrows - 1) * gap,
                      columns * panel_width + (columns - 1) * gap, 3),
                     245, dtype=np.uint8)
    for idx, (label, img) in enumerate(panels):
        r, c = divmod(idx, columns)
        x0, y0 = c * (panel_width + gap), r * (cell_h + gap)
        # Wrap long labels at spaces to avoid text running into adjacent panels.
        name = label.replace("_", " ")
        if cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)[0][0] > panel_width - 12:
            name = name[:max(6, int(panel_width / 12))] + "..."
        cv2.putText(canvas, name, (x0 + 7, y0 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (25, 25, 25), 1, cv2.LINE_AA)
        h, w = img.shape[:2]
        scale = min(panel_width / w, content_h / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        left = x0 + (panel_width - nw) // 2
        top = y0 + header_h + (content_h - nh) // 2
        canvas[top:top + nh, left:left + nw] = resized
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Failed to write {output}")


def yolo_visualizations(out_dir: Path, base: Path, rows: list[dict], methods: list[str], n: int,
                        weights: Path, device: str, conf: float, iou: float,
                        columns: int = 4, panel_width: int = 400) -> None:
    """Save predicted-box grids for a subset; this is *not* ground-truth AP evaluation.

    One image at a time to keep peak VRAM low. The normal-light reference (LOL)
    remains unannotated, while Combined Input and every selected restoration get
    YOLO boxes, labels and confidence values.
    """
    if n <= 0:
        return
    if not weights.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {weights}; use --weights")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    chosen = np.linspace(0, len(rows) - 1, min(n, len(rows)), dtype=int)
    folder = out_dir / "comparisons_yolo"
    folder.mkdir(parents=True, exist_ok=True)
    predictions: list[dict] = []
    for j, idx in enumerate(chosen, start=1):
        row = rows[int(idx)]
        panels: list[tuple[str, np.ndarray]] = []
        if row.get("reference_path"):
            panels.append(("Normal-light Reference (no boxes)", read_image(Path(row["reference_path"]))))
        # Use exactly the saved outputs that were used in quality/detection evaluation.
        # Keep A (input) and the remaining methods in deterministic order.
        selected = [("Combined Input", "A", output_path(base, row, "A"))]
        selected.extend((METHODS[k], k, output_path(base, row, k)) for k in methods if k != "A")
        for label, key, path in selected:
            image = read_image(path)
            result = model.predict(source=image, imgsz=DETECT_IMGSZ, conf=conf, iou=iou,
                                   device=device, verbose=False, save=False, batch=1)[0]
            # result.plot() returns a BGR ndarray with bounding boxes + class/conf labels.
            marked = result.plot()
            panels.append((label, marked))
            if result.boxes is not None:
                for cls, confidence, coords in zip(
                    result.boxes.cls.cpu().tolist(),
                    result.boxes.conf.cpu().tolist(),
                    result.boxes.xyxy.cpu().tolist(),
                ):
                    predictions.append({"id": row["id"], "method": METHODS[key],
                                        "class_id": int(cls), "class_name": str(model.names[int(cls)]),
                                        "confidence": round(float(confidence), 5),
                                        "x1": round(coords[0], 2), "y1": round(coords[1], 2),
                                        "x2": round(coords[2], 2), "y2": round(coords[3], 2)})
        dest = folder / (row["id"] + "_yolo.jpg")
        save_panel_grid(panels, dest, columns, panel_width)
        print(f"YOLO visualization {j}/{len(chosen)}: {dest.name}", flush=True)
    columns_csv = ["id", "method", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
    csv_path = out_dir / "yolo_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns_csv)
        w.writeheader()
        w.writerows(predictions)
    print(f"Saved {len(chosen)} YOLO comparison grids to {folder}")
    print(f"Saved {len(predictions)} predictions: {csv_path}")


def quality(base: Path, rows: list[dict], methods: list[str], out: Path) -> None:
    records = []
    for row in rows:
        ref = read_image(Path(row["reference_path"]))
        for key in methods:
            im = read_image(output_path(base, row, key))
            if im.shape != ref.shape:
                raise ValueError(f"Size mismatch for {row['id']} and {METHODS[key]}")
            records.append({"id": row["id"], "method": METHODS[key],
                            "psnr": round(float(cv2.PSNR(ref, im)), 6),
                            "ssim": round(float(structural_similarity(ref, im, channel_axis=2, data_range=255)), 6)})
    write_csv(out / "lol_quality.csv", records)
    summary = []
    for k in methods:
        vals = [x for x in records if x["method"] == METHODS[k]]
        summary.append({"method": METHODS[k], "samples": len(vals),
                        "psnr": round(float(np.mean([v["psnr"] for v in vals])), 5),
                        "ssim": round(float(np.mean([v["ssim"] for v in vals])), 5)})
    write_csv(out / "lol_quality_summary.csv", summary)


def detection(base: Path, rows: list[dict], methods: list[str], out: Path, weights: Path,
              device: str, batch: int) -> None:
    from ultralytics import YOLO
    import yaml
    if not weights.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {weights}; pass --weights <existing-yolov8n.pt>")
    model = YOLO(str(weights))
    # Match low-light's native YOLOv8n evaluation settings (all COCO categories).
    class_names = {int(k): str(v) for k, v in model.names.items()}
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for key in methods:
        # TemporaryDirectory deletes staged files only; source images, labels and model are never deleted.
        with tempfile.TemporaryDirectory(prefix="night_sight_yolo_") as tmp:
            tmpdir = Path(tmp)
            images_dir = tmpdir / "images" / "val"
            labels_dir = tmpdir / "labels" / "val"
            images_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            for i, row in enumerate(rows):
                label = Path(row["label_path"])
                if not label.is_file():
                    raise FileNotFoundError(f"Missing ExDark YOLO label {label}")
                file_id = f"{i:05d}_{row['id']}"
                shutil.copyfile(output_path(base, row, key), images_dir / (file_id + ".png"))
                shutil.copyfile(label, labels_dir / (file_id + ".txt"))
            data_yaml = tmpdir / "data.yaml"
            data_yaml.write_text(yaml.safe_dump({"path": str(tmpdir),
                                                 "train": "images/val", "val": "images/val",
                                                 "names": class_names}, sort_keys=False), encoding="utf-8")
            print(f"YOLO validation: {METHODS[key]} ({len(rows)} images)")
            metrics = model.val(data=str(data_yaml), split="val", imgsz=DETECT_IMGSZ,
                                conf=DETECT_CONF, iou=DETECT_IOU, batch=batch,
                                device=device, project=str(out / "yolo_runs"), name=METHODS[key],
                                exist_ok=True, plots=False, verbose=False)
            b = metrics.box
            entries.append({"method": METHODS[key], "samples": len(rows),
                            "map50": round(float(b.map50), 6),
                            "map50_95": round(float(b.map), 6),
                            "precision": round(float(b.mp), 6),
                            "recall": round(float(b.mr), 6)})
            print(f"  AP50={float(b.map50):.4f}, mAP50-95={float(b.map):.4f}")
    write_csv(out / "exdark_detection.csv", entries)
    (out / "detection_settings.json").write_text(json.dumps({"weights": str(weights.resolve()),
        "imgsz": DETECT_IMGSZ, "conf": DETECT_CONF, "nms_iou": DETECT_IOU,
        "batch": batch, "device": device, "classes": "COCO80", "methods": methods}, indent=2), encoding="utf-8")


def runtime(data_dir: Path, split: str, datasets: list[str], methods: list[str], out: Path, limit: int | None) -> None:
    records = []
    for dataset in datasets:
        path = data_dir / split / dataset / "runtime.csv"
        if not path.is_file():
            raise FileNotFoundError(f"No runtime log {path}; run scripts/run_combined.py first")
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        # Check only requested method entries and the selected scene IDs.
        manifest = read_metadata(data_dir / split / dataset / "metadata.csv", limit)
        ids = {row["id"] for row in manifest}
        for key in methods:
            selected = [row for row in rows
                        if row["method"] == METHODS[key] and row["id"] in ids]
            if len(selected) != len(ids):
                raise ValueError(f"Runtime rows missing for {dataset}/{METHODS[key]} ({len(selected)} vs {len(ids)}).")
            values = [float(row["runtime_ms"]) for row in selected]
            stages = [float(row.get("stage_runtime_ms") or row["runtime_ms"]) for row in selected]
            records.append({"dataset": dataset, "method": METHODS[key], "samples": len(values),
                            "mean_ms": round(float(np.mean(values)), 3),
                            "median_ms": round(float(np.median(values)), 3),
                            "final_stage_mean_ms": round(float(np.mean(stages)), 3),
                            "final_stage_median_ms": round(float(np.median(stages)), 3)})
    write_csv(out / "runtime.csv", records)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--datasets", nargs="+", choices=("lol", "exdark"), default=["lol", "exdark"])
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    p.add_argument("--data-dir", type=Path, default=ROOT / "dataset" / "combined")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results" / "combined")
    p.add_argument("--only", nargs="+", choices=("quality", "detection", "runtime", "visualization"),
                   default=["quality", "detection", "runtime"])
    p.add_argument("--comparisons", type=int, default=8)
    p.add_argument("--comparison-cols", type=int, default=4, help="Panels per row (default: 4)")
    p.add_argument("--comparison-width", type=int, default=400, help="Width of each panel in pixels")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--weights", type=Path, default=DETECTOR_WEIGHTS)
    p.add_argument("--device", default="cpu", help="CUDA: 0; MPS: mps; CPU: cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--viz-conf", type=float, default=0.25, help="Confidence threshold for predicted-box visualizations")
    p.add_argument("--viz-iou", type=float, default=0.7, help="NMS IoU threshold for predicted-box visualizations")
    args = p.parse_args()
    if args.comparisons < 0 or args.batch < 1: p.error("--comparisons must be >=0; --batch >=1")
    if not (0 < args.viz_conf <= 1 and 0 < args.viz_iou <= 1): p.error("--viz-conf and --viz-iou must be in (0,1]")
    if args.comparison_cols < 1 or args.comparison_width < 100: p.error("--comparison-cols must be >=1 and --comparison-width >=100")
    if args.limit is not None and args.limit < 1: p.error("--limit must be >=1")
    if len(set(args.methods)) != len(args.methods): p.error("Duplicate methods")
    out = args.output_dir / args.split
    for dataset in args.datasets:
        base = args.data_dir / args.split / dataset
        rows = read_metadata(base / "metadata.csv", args.limit)
        if "visualization" not in args.only or len(args.only) > 1:
            comparisons(out / dataset, base, rows, args.methods, args.comparisons,
                        columns=args.comparison_cols, panel_width=args.comparison_width)
        if "visualization" in args.only:
            yolo_visualizations(out / dataset, base, rows, args.methods, args.comparisons,
                                args.weights, args.device, args.viz_conf, args.viz_iou,
                                columns=args.comparison_cols, panel_width=args.comparison_width)
        if dataset == "lol" and "quality" in args.only:
            quality(base, rows, args.methods, out)
        if dataset == "exdark" and "detection" in args.only:
            detection(base, rows, args.methods, out, args.weights, args.device, args.batch)
    if "runtime" in args.only:
        runtime(args.data_dir, args.split, args.datasets, args.methods, out, args.limit)
    print(f"Evaluation finished: {out}")


if __name__ == "__main__":
    main()
