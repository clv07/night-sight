#!/usr/bin/env python3
"""COCO-format YOLOv8 detection evaluation for night-sight motion blur A/B/C/D/E.

Run from the night-sight repository root, for example:
  python src/evaluation/evaluate_yolo.py --split test --limit 5
  python src/evaluation/evaluate_yolo.py --split test --methods blurred wiener_true_psf wiener_estimated_psf

Requires: pip install ultralytics pycocotools opencv-python numpy

Important: multiple blurred versions of the same COCO image are assigned UNIQUE
synthetic evaluation IDs, with the original annotations duplicated to each one.
This prevents COCOeval from incorrectly merging the 12 blur configurations.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import math
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from time import perf_counter
from contextlib import redirect_stdout
from io import StringIO

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "dataset" / "motion_blur"
DEFAULT_COCO = ROOT / "dataset" / "coco" / "annotations" / "instances_val2017.json"
DEFAULT_OUTPUT = ROOT / "results" / "motion_blur" / "yolo"
DEFAULT_METHODS = ["blurred", "wiener_true_psf", "wiener_estimated_psf"]
TARGET_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "cat", "dog", "bird", "traffic light", "bench", "chair",
    "bottle", "laptop", "cell phone",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["development", "test"], default="test")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--annotations", type=Path, default=DEFAULT_COCO)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--device", default="auto", help="auto, cpu, mps, 0, etc.")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001,
                   help="Detection confidence threshold; low value needed for AP evaluation")
    p.add_argument("--iou-nms", type=float, default=0.7, help="NMS IoU threshold")
    p.add_argument("--pr-conf", type=float, default=0.25,
                   help="Separate fixed threshold for reported precision/recall (default: 0.25)")
    p.add_argument("--max-det", type=int, default=100)
    p.add_argument("--limit", type=int, default=None,
                   help="Max distinct source COCO image IDs (all 12 configurations retained)")
    p.add_argument("--categories", nargs="*", default=TARGET_CLASSES,
                   help="Names of categories evaluated; --all-classes overrides this")
    p.add_argument("--all-classes", action="store_true", help="Evaluate all 80 COCO classes")
    p.add_argument("--group-by", choices=["none", "length", "angle", "configuration"],
                   default="length")
    p.add_argument("--overwrite", action="store_true", help="Explicitly allow replacing existing output CSV/JSON")
    p.add_argument("--visualize", type=int, default=12,
                   help="Number of comparison figures; 12 gives one per blur configuration")
    p.add_argument("--vis-seed", type=int, default=42,
                   help="Reproducible stratified visualization sampling seed")
    p.add_argument("--vis-conf", type=float, default=0.25,
                   help="Confidence threshold for boxes drawn on comparison figures")
    p.add_argument("--visualize-only", action="store_true",
                   help="Render comparisons from saved predictions, without YOLO inference")
    p.add_argument("--vis-width", type=int, default=600,
                   help="Maximum width of each comparison panel")
    a = p.parse_args()
    if a.limit is not None and a.limit < 1: p.error("--limit must be >= 1")
    if a.visualize < 0 or a.vis_width < 100 or not (0 <= a.vis_conf <= 1):
        p.error("invalid visualization settings")
    if not (0 <= a.conf <= 1): p.error("--conf must be in [0,1]")
    if not (0 <= a.pr_conf <= 1) or a.pr_conf < a.conf:
        p.error("--pr-conf must be in [--conf, 1]")
    if not (0 < a.iou_nms <= 1): p.error("--iou-nms must be in (0,1]")
    if a.imgsz <= 0 or a.max_det <= 0: p.error("--imgsz and --max-det must be positive")
    if not a.methods or len(set(a.methods)) != len(a.methods): p.error("--methods must be unique and nonempty")
    for m in a.methods:
        if m != "blurred" and (Path(m).name != m or m in (".", "..")):
            p.error(f"Invalid method directory name: {m}")
    return a


def load_samples(data_dir: Path, split: str, limit: int | None):
    metadata = data_dir / split / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing {metadata}")
    with metadata.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"image_id", "blurred_path", "blur_length", "blur_angle"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"metadata.csv must include {sorted(required)}")
    ids = list(dict.fromkeys(int(r["image_id"]) for r in rows))
    chosen = set(ids[:limit]) if limit else set(ids)
    rows = [r for r in rows if int(r["image_id"]) in chosen]
    seen = set()
    samples = []
    for row in rows:
        raw = Path(row["blurred_path"])
        # A split produced on macOS might contain absolute paths when run on Windows.
        name = PureWindowsPath(row["blurred_path"]).name
        # Stable identity is original COCO id + blur configuration, not image id alone.
        key = (int(row["image_id"]), str(row["blur_length"]), str(row["blur_angle"]))
        if key in seen:
            raise ValueError(f"Duplicate original image/configuration in metadata: {key}")
        seen.add(key)
        samples.append({"source_id": key[0], "length": key[1], "angle": key[2],
                        "filename": name, "raw_blurred": row["blurred_path"]})
    # Assign consecutive synthetic IDs, independent of original COCO image IDs.
    for idx, sample in enumerate(samples, start=1):
        sample["eval_id"] = idx
    return samples


def find_image(sample: dict, method: str, data_dir: Path, split: str) -> Path:
    canonical = data_dir / split / method / sample["filename"]
    if canonical.is_file():
        return canonical
    if method == "blurred":
        raw = Path(sample["raw_blurred"]).expanduser()
        candidates = [raw, ROOT / raw, data_dir / raw, data_dir / split / raw]
        for p in candidates:
            if p.is_file():
                return p
    raise FileNotFoundError(f"Missing {method} image: {canonical}")


def load_ground_truth(annotations: Path, samples: list[dict]):
    from pycocotools.coco import COCO
    original = COCO(str(annotations))
    original_images = {i["id"]: i for i in original.dataset["images"]}
    needed = {s["source_id"] for s in samples}
    missing = needed - original_images.keys()
    if missing:
        raise ValueError(f"Original image IDs missing from COCO annotations: {list(missing)[:5]}")
    annotations_by_id = defaultdict(list)
    for ann in original.dataset["annotations"]:
        if ann["image_id"] in needed:
            annotations_by_id[ann["image_id"]].append(ann)
    duplicated = {"info": original.dataset.get("info", {}),
                  "licenses": original.dataset.get("licenses", []),
                  "categories": copy.deepcopy(original.dataset["categories"]),
                  "images": [], "annotations": []}
    ann_id = 1
    for sample in samples:
        image = copy.deepcopy(original_images[sample["source_id"]])
        image["id"] = sample["eval_id"]
        duplicated["images"].append(image)
        for source_ann in annotations_by_id[sample["source_id"]]:
            new_ann = copy.deepcopy(source_ann)
            new_ann["image_id"] = sample["eval_id"]
            new_ann["id"] = ann_id
            ann_id += 1
            duplicated["annotations"].append(new_ann)
    gt = COCO()
    gt.dataset = duplicated
    gt.createIndex()
    return gt


def category_mapping(gt, names: dict | list):
    # Standard YOLOv8 COCO models have 80 class indices ordered by the 80 COCO IDs.
    cats = sorted(gt.dataset["categories"], key=lambda x: x["id"])
    model_names = [names[i] if isinstance(names, dict) else names[i] for i in range(len(cats))]
    expected = [x["name"] for x in cats]
    normalize = lambda n: str(n).lower().replace(" ", "").replace("_", "")
    if len(model_names) != len(expected) or any(normalize(x) != normalize(y) for x, y in zip(model_names, expected)):
        raise ValueError("Model class names are not the standard COCO-80 order; explicit category mapping needed")
    return {i: c["id"] for i, c in enumerate(cats)}, {c["name"]: c["id"] for c in cats}


def build_detection_gt(gt, predictions: list[dict]):
    # COCO.loadRes([]) fails on an empty list. Build a valid empty-result COCO object.
    if predictions:
        return gt.loadRes(predictions)
    from pycocotools.coco import COCO
    dt = COCO()
    dt.dataset = {"info": gt.dataset.get("info", {}),
                  "images": copy.deepcopy(gt.dataset["images"]),
                  "categories": copy.deepcopy(gt.dataset["categories"]),
                  "annotations": []}
    dt.createIndex()
    return dt


def score(gt, samples: list[dict], predictions: list[dict], cat_ids: list[int], group: str, pr_conf: float):
    from pycocotools.cocoeval import COCOeval
    selected = {s["eval_id"] for s in samples}
    selection = [p for p in predictions if p["image_id"] in selected]
    dt = build_detection_gt(gt, selection)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = sorted(selected)
    ev.params.catIds = sorted(cat_ids)
    # Standard AP metrics: AP50 uses one slice of IoUs 0.50:0.95.
    ev.params.maxDets = [1, 10, 100]
    with redirect_stdout(StringIO()):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    # Precision/recall at a SEPARATE reporting threshold (e.g. .25).
    # COCOeval predictions are sorted by confidence; only predictions >= pr_conf count.
    # Crowd/ignored detections do not count towards FP, matching COCOeval semantics.
    iou_idx = int(np.argmin(np.abs(ev.params.iouThrs - 0.5)))
    tp = fp = gt_count = 0
    for item in ev.evalImgs:
        if item is None:
            continue
        if item["aRng"] != ev.params.areaRng[0] or item["maxDet"] != 100:
            continue
        matches = np.asarray(item["dtMatches"])[iou_idx]
        ignored_dt = np.asarray(item["dtIgnore"])[iou_idx].astype(bool)
        reported = np.asarray(item["dtScores"]) >= pr_conf
        valid_gt = ~np.asarray(item["gtIgnore"]).astype(bool)
        tp += int(np.sum((matches > 0) & ~ignored_dt & reported))
        fp += int(np.sum((matches == 0) & ~ignored_dt & reported))
        gt_count += int(np.sum(valid_gt))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / gt_count if gt_count else 0.0
    return {"group": group, "samples": len(samples), "source_images": len({s['source_id'] for s in samples}),
            "ap50": float(ev.stats[1]), "map50_95": float(ev.stats[0]),
            "precision_at_pr_conf_iou50": precision, "recall_at_pr_conf_iou50": recall,
            "tp": tp, "fp": fp, "gt": gt_count}


def write_csv(path: Path, rows: list[dict]):
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_device(raw):
    if raw != "auto":
        return raw
    import torch
    if torch.cuda.is_available(): return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return "mps"
    return "cpu"


def stratified_sample(samples: list[dict], n: int, seed: int) -> list[dict]:
    """Round-robin random samples across (length, angle) groups.

    A single source image is used only once if the available pool permits it.
    For n=12 on the standard blur grid, covers all 12 configurations.
    """
    if n <= 0:
        return []
    rng = random.Random(seed)
    groups = defaultdict(list)
    for sample in samples:
        groups[(sample["length"], sample["angle"])].append(sample)
    keys = sorted(groups, key=lambda k: (float(k[0]), float(k[1])))
    for key in keys:
        rng.shuffle(groups[key])
    selected, used_ids, used_evals = [], set(), set()
    while len(selected) < min(n, len(samples)):
        made_progress = False
        for key in keys:
            if len(selected) >= min(n, len(samples)):
                break
            pool = groups[key]
            if not pool:
                continue
            different_scene = next((i for i, s in enumerate(pool)
                                    if s["source_id"] not in used_ids), None)
            idx = different_scene if different_scene is not None else 0
            pick = pool.pop(idx)
            if pick["eval_id"] in used_evals:
                continue
            selected.append(pick)
            used_ids.add(pick["source_id"])
            used_evals.add(pick["eval_id"])
            made_progress = True
        if not made_progress:
            break
    return selected


def draw_boxes(image, boxes, name_by_id, threshold, color=(30, 175, 30)):
    result = image.copy()
    for box in boxes:
        if box.get("score", 1.0) < threshold:
            continue
        x, y, w, h = box["bbox"]
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + w)), int(round(y + h))
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        label = name_by_id.get(box["category_id"], str(box["category_id"]))
        if "score" in box:
            label += f" {box['score']:.2f}"
        txt_w, txt_h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .46, 1)[0]
        top = max(0, y1 - txt_h - 8)
        cv2.rectangle(result, (x1, top), (x1 + txt_w + 6, top + txt_h + 7), color, -1)
        cv2.putText(result, label, (x1 + 3, top + txt_h + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def comparison_panel(image, title, target_w, target_h):
    """Letterbox one image to the same size as all other panels."""
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h + 38, target_w, 3), 240, dtype=np.uint8)
    ox, oy = (target_w - nw) // 2, 38 + (target_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    cv2.putText(canvas, title[:65], (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                .63, (25, 25, 25), 2, cv2.LINE_AA)
    return canvas


def write_visualizations(samples, methods, data_dir, split, original_annotations,
                         destination, count, seed, threshold, panel_width):
    if count <= 0:
        return
    chosen = stratified_sample(samples, count, seed)
    source_coco = json.loads(original_annotations.read_text(encoding="utf-8"))
    annotations_by_source = defaultdict(list)
    for ann in source_coco["annotations"]:
        if not ann.get("iscrowd", 0):
            annotations_by_source[int(ann["image_id"])].append(ann)
    category_names = {cat["id"]: cat["name"] for cat in source_coco["categories"]}
    stored_preds = {}
    for method in methods:
        file = destination / f"{method}_predictions.json"
        if not file.is_file():
            raise FileNotFoundError(f"Predictions missing: {file}; run evaluation first")
        pred_by_id = defaultdict(list)
        for pred in json.loads(file.read_text(encoding="utf-8")):
            pred_by_id[int(pred["image_id"])].append(pred)
        stored_preds[method] = pred_by_id
    output_dir = destination / "comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for ix, sample in enumerate(chosen, 1):
        source_id = sample["source_id"]
        sharp = data_dir.parent / "coco" / "val2017" / f"{source_id:012d}.jpg"
        if not sharp.is_file():
            raise FileNotFoundError(f"Sharp COCO image missing for visualization: {sharp}")
        reference = cv2.imread(str(sharp), cv2.IMREAD_COLOR)
        if reference is None:
            raise ValueError(f"Cannot decode {sharp}")
        # GT drawn on the SHARP image, not model predictions on sharp image.
        panels = [("Ground Truth (Sharp)", draw_boxes(reference,
                   annotations_by_source[source_id], category_names, 0,
                   color=(255, 135, 40)))]
        for method in methods:
            path = find_image(sample, method, data_dir, split)
            pic = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if pic is None:
                raise ValueError(f"Cannot decode {path}")
            if pic.shape[:2] != reference.shape[:2]:
                raise ValueError(f"Dimension mismatch for {path}")
            annotated = draw_boxes(pic, stored_preds[method][sample["eval_id"]],
                                   category_names, threshold)
            panels.append((method, annotated))
        target_h = max(1, round(reference.shape[0] * panel_width / reference.shape[1]))
        target_h = min(target_h, 850)
        tiled = np.concatenate([comparison_panel(img, name, panel_width, target_h)
                                for name, img in panels], axis=1)
        output = output_dir / Path(sample["filename"]).with_suffix(".jpg").name
        if not cv2.imwrite(str(output), tiled, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"Could not write comparison: {output}")
        manifest.append({"eval_id": sample["eval_id"], "source_id": source_id,
                         "length": sample["length"], "angle": sample["angle"],
                         "comparison": str(output)})
        if ix % 10 == 0 or ix == len(chosen):
            print(f"  Saved comparisons: {ix}/{len(chosen)}")
    write_csv(destination / "visualization_manifest.csv", manifest)
    print(f"Visualizations saved: {output_dir}")


def main():
    a = parse_args()
    samples = load_samples(a.data_dir, a.split, a.limit)
    if not samples:
        raise ValueError("No samples found")
    destination = a.output_dir / a.split
    destination.mkdir(parents=True, exist_ok=True)
    # Stable mapping across repeated runs, needed for --visualize-only.
    mapping = [{k: item[k] for k in ("eval_id", "source_id", "length", "angle", "filename")}
               for item in samples]
    mapping_path = destination / "sample_manifest.json"
    if a.visualize_only:
        if a.visualize < 1:
            raise ValueError("--visualize-only requires --visualize N (N >= 1)")
        if not mapping_path.exists():
            raise FileNotFoundError(f"Missing {mapping_path}; run full evaluation first")
        old_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        if old_mapping != mapping:
            raise ValueError("The selected samples differ from cached predictions. "
                             "Use the same --split/--limit and unchanged metadata as the evaluation run.")
        old_settings_path = destination / "settings.json"
        old_settings = json.loads(old_settings_path.read_text(encoding="utf-8"))
        if not set(a.methods).issubset(set(old_settings["methods"])):
            raise ValueError("Not all requested methods were present in cached evaluation")
        write_visualizations(samples, a.methods, a.data_dir, a.split, a.annotations,
                             destination, a.visualize, a.vis_seed, a.vis_conf, a.vis_width)
        return
    from ultralytics import YOLO
    gt = load_ground_truth(a.annotations, samples)
    model = YOLO(a.weights)
    model_to_coco, name_to_id = category_mapping(gt, model.names)
    if a.all_classes:
        cat_ids = sorted(name_to_id.values())
    else:
        invalid = sorted(set(a.categories) - name_to_id.keys())
        if invalid:
            raise ValueError(f"Unknown COCO category names: {invalid}")
        cat_ids = [name_to_id[x] for x in a.categories]
    allowed = set(cat_ids)
    device = select_device(a.device)
    print(f"Device: {device}; samples: {len(samples)}; methods: {a.methods}; classes: {len(cat_ids)}")
    mapping_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    summary = []
    grouped = []
    existing = [destination / f"{method}_predictions.json" for method in a.methods]
    if any(p.exists() for p in existing) and not a.overwrite:
        raise FileExistsError("Prediction JSON already exists. To rerun inference and replace existing results, "
                              "add --overwrite; to generate only figures, add --visualize-only.")
    for method in a.methods:
        pred_path = destination / f"{method}_predictions.json"
        predictions = []
        print(f"\nEvaluating {method}")
        time_ms = []
        for ix, sample in enumerate(samples, 1):
            path = find_image(sample, method, a.data_dir, a.split)
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot read {path}")
            start = perf_counter()
            result = model.predict(source=bgr, imgsz=a.imgsz, conf=a.conf,
                                   iou=a.iou_nms, max_det=a.max_det,
                                   device=device, verbose=False)[0]
            time_ms.append((perf_counter() - start) * 1000)
            if result.boxes is not None:
                xyxy = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                for box, conf, cls in zip(xyxy, confs, classes):
                    cid = model_to_coco[int(cls)]
                    if cid not in allowed: continue
                    x1, y1, x2, y2 = [float(v) for v in box]
                    predictions.append({"image_id": sample["eval_id"], "category_id": cid,
                                        "bbox": [x1, y1, max(0.0, x2-x1), max(0.0, y2-y1)],
                                        "score": float(conf)})
            if ix % 100 == 0 or ix == len(samples):
                print(f"  {ix}/{len(samples)} images")
        if pred_path.exists() and not a.overwrite:
            print(f"  Replacing existing predictions: {pred_path}")
        pred_path.write_text(json.dumps(predictions), encoding="utf-8")
        aggregate = score(gt, samples, predictions, cat_ids, "overall", a.pr_conf)
        aggregate.update({"method": method, "confidence_cutoff_ap": a.conf,
                          "precision_recall_cutoff": a.pr_conf,
                          "mean_predict_wall_ms": float(np.mean(time_ms))})
        summary.append(aggregate)
        print(f"  AP50={aggregate['ap50']:.4f}; P@conf={aggregate['precision_at_pr_conf_iou50']:.4f}; "
              f"R@conf={aggregate['recall_at_pr_conf_iou50']:.4f}")
        if a.group_by != "none":
            subgroups = defaultdict(list)
            for s in samples:
                if a.group_by == "length": key = f"L{s['length']}"
                elif a.group_by == "angle": key = f"A{s['angle']}"
                else: key = f"L{s['length']}_A{s['angle']}"
                subgroups[key].append(s)
            for label, group_samples in sorted(subgroups.items()):
                entry = score(gt, group_samples, predictions, cat_ids, label, a.pr_conf)
                entry["method"] = method
                grouped.append(entry)
    write_csv(destination / "summary.csv", summary)
    if grouped:
        write_csv(destination / f"by_{a.group_by}.csv", grouped)
    settings = {"split": a.split, "weights": a.weights, "device": device, "imgsz": a.imgsz,
                "confidence_cutoff_ap": a.conf, "precision_recall_cutoff": a.pr_conf, "nms_iou": a.iou_nms, "max_det": a.max_det,
                "categories": a.categories if not a.all_classes else "all_80",
                "methods": a.methods, "samples": len(samples), "source_image_count": len({s['source_id'] for s in samples}),
                "warning": "Selected COCO subset; repeated blurred variants share original source scenes. "
                           "Precision/recall are micro values at the separately configured --pr-conf, "
                           "not COCO AP. Predictions below --conf are discarded for AP."}
    (destination / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"\nSaved {destination / 'summary.csv'}")
    write_visualizations(samples, a.methods, a.data_dir, a.split, a.annotations,
                         destination, a.visualize, a.vis_seed, a.vis_conf, a.vis_width)


if __name__ == "__main__":
    main()
