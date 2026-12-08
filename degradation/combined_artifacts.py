"""Create reproducible blurry low-light LOL/ExDark inputs from existing split manifests.

Place in: degradation/combined_artifacts.py
Run from the repository root:
  python degradation/combined_artifacts.py --split dev --datasets lol exdark --limit 3
  python degradation/combined_artifacts.py --split test --datasets lol exdark

Keep original scene-based splits; noise is added AFTER blur. Original source images
and annotations are never modified. All outputs are lossless PNG.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from degradation.synthetic_blur import generate_motion_psf, apply_motion_blur

DEFAULT_OUT = ROOT / "dataset" / "combined"
SPLITS = ROOT / "data" / "splits"
DATASETS = ("lol", "exdark")


def sources(dataset: str, split: str, limit: int | None) -> list[Path]:
    manifest = SPLITS / f"{dataset}_{split}.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}; see dataset/make_splits.py")
    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != len(set(lines)):
        raise ValueError(f"Duplicate source images in {manifest}")
    paths = [ROOT / item for item in (lines[:limit] if limit else lines)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source images, first: {missing[0]}")
    return paths


def scene_key(dataset: str, src: Path) -> str:
    # ExDark contains repeated basenames across classes; preserve the category.
    return (src.parent.name + "__" + src.stem) if dataset == "exdark" else (src.parent.parent.name + "__" + src.stem)


def seed_for(seed: int, dataset: str, src: Path, length: int, angle: float) -> int:
    token = f"{seed}|{dataset}|{src.relative_to(ROOT).as_posix()}|{length}|{angle:g}"
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little")


def generate(args: argparse.Namespace) -> None:
    configs = [(length, float(angle)) for length in args.lengths for angle in args.angles]
    if len(set(configs)) != len(configs):
        raise ValueError("Duplicate blur configurations")
    all_paths = {ds: {sp: sources(ds, sp, None) for sp in ("dev", "test")} for ds in args.datasets}
    for ds, splits in all_paths.items():
        overlap = {p.resolve() for p in splits["dev"]} & {p.resolve() for p in splits["test"]}
        if overlap:
            raise ValueError(f"{ds} has dev/test leakage: {next(iter(overlap))}")
    for split in ("dev", "test") if args.split == "both" else (args.split,):
        for dataset in args.datasets:
            out = args.output_dir / split / dataset
            inputs_dir = out / "input"
            inputs_dir.mkdir(parents=True, exist_ok=True)
            records = []
            selected = all_paths[dataset][split]
            if args.limit:
                selected = selected[:args.limit]
            for i, src in enumerate(selected, 1):
                raw = cv2.imread(str(src), cv2.IMREAD_COLOR)
                if raw is None:
                    raise OSError(f"Could not decode {src}")
                if dataset == "lol":
                    ref = src.parents[1] / "high" / src.name
                    if not ref.is_file():
                        raise FileNotFoundError(f"Missing LOL reference: {ref}")
                    label = ""
                else:
                    ref = None
                    label = ROOT / "data" / "ExDark" / "labels" / src.parent.name / (src.stem + ".txt")
                    if not label.is_file():
                        raise FileNotFoundError(f"Missing ExDark YOLO label: {label}; run dataset/exdark.py")
                for length, angle in configs:
                    stem = f"{scene_key(dataset, src)}_L{length:02d}_A{angle:g}"
                    dest = inputs_dir / f"{stem}.png"
                    random_seed = seed_for(args.seed, dataset, src, length, angle)
                    if dest.is_file() and not args.overwrite:
                        raise FileExistsError(f"Combined input already exists: {dest}; use --overwrite to regenerate")
                    img = apply_motion_blur(raw, generate_motion_psf(length, angle),
                                            args.noise_std, np.random.default_rng(random_seed))
                    if not cv2.imwrite(str(dest), img):
                        raise OSError(f"Could not write {dest}")
                    records.append({"id": stem, "dataset": dataset, "split": split,
                                    "source_path": str(src.resolve()),
                                    "reference_path": str(ref.resolve()) if ref else "",
                                    "label_path": str(label.resolve()) if label else "",
                                    "input_path": str(dest.resolve()), "length": length,
                                    "angle": angle, "noise_std": args.noise_std,
                                    "seed": random_seed})
                if i % 25 == 0 or i == len(selected):
                    print(f"{dataset} {split}: {i}/{len(selected)} scenes")
            with (out / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            print(f"Saved {len(records)} configurations -> {out / 'metadata.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test", "both"), required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lengths", nargs="+", type=int, default=[11])
    parser.add_argument("--angles", nargs="+", type=float, default=[45])
    parser.add_argument("--noise-std", type=float, default=2.0,
                        help="Post-blur Gaussian noise std on 0..255 intensity scale")
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--limit", type=int, default=None, help="Max source scenes per dataset")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if any(l < 3 or l % 2 == 0 for l in args.lengths):
        parser.error("--lengths must be odd >=3")
    if args.noise_std < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--noise-std must be >=0 and --limit must be >=1")
    generate(args)


if __name__ == "__main__":
    main()
