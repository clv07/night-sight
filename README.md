# Night Sight

Low-Light Enhancement and Motion Deblurring for Object Detection

We evaluate traditional and learning-based image restoration methods for low light, motion blur, and their combination using a fixed COCO-pretrained YOLOv8n detector. All parameters are selected on development data and held fixed for testing. No detector fine-tuning is performed.

## 1. Repository Structure

```text
night-sight/
├── configs/                 # Tuned low-light parameters
├── data/splits/             # LOL and ExDark split manifests
├── dataset/
│   ├── coco.py              # COCO download and split preparation
│   ├── exdark.py            # ExDark-to-YOLO label conversion
│   ├── make_splits.py       # LOL and ExDark split preparation
│   ├── real_low_light/      # Collected low-light pairs
│   ├── real_motion_blur/    # Collected motion-blurred images
│   ├── real_combined/       # Collected dark and blurred images
│   └── combined/            # Combined-artifact manifests and run records
├── degradation/             # Synthetic blur and combined artifacts
├── src/
│   ├── low_light/           # CLAHE, adaptive gamma, Zero-DCE, gain cap
│   ├── motion_blur/         # Wiener, PSF estimation, MPRNet, unsharp, tuning
│   └── evaluation/          # Quality and object detection metrics
├── scripts/                 # Restoration, evaluation, and visualization
├── requirements.txt
└── README.md
```

Public datasets, pretrained weights, and restored images are prepared locally. Committed CSV/JSON files document the original runs.

## 2. Setup

Run all commands from the repository root. Commands use Bash; Windows users can run them in Git Bash or adapt line continuations to PowerShell.

```bash
git clone https://github.com/clv07/night-sight.git
cd night-sight
python -m venv .venv
source .venv/bin/activate  # Windows Git Bash: source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m pip install pycocotools
```

Use a Python/PyTorch environment compatible with your platform and GPU. If pinned PyTorch packages are incompatible with your CUDA version, install a compatible build from [PyTorch](https://pytorch.org/get-started/locally/). CPU inference is supported but slower.

### Pretrained models

```bash
mkdir -p weights/zero_dce weights/yolo third_party
curl -L -o weights/zero_dce/Epoch99.pth https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/master/Zero-DCE_code/snapshots/Epoch99.pth
curl -L -o weights/yolo/yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt
git clone https://github.com/swz30/MPRNet.git third_party/MPRNet
```

Download the **GoPro deblurring checkpoint** from the [MPRNet repository](https://github.com/swz30/MPRNet) and place it at:

```text
third_party/MPRNet/Deblurring/pretrained_models/model_deblurring.pth
```

## 3. Datasets

| Dataset | Development | Test | Purpose |
|---|---:|---:|---|
| [LOL](https://daooshee.github.io/BMVC2018website/) | 50 | 100 | Low-light / combined image quality |
| [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) | 50 | 204 | Low-light / combined detection |
| [COCO 2017](https://cocodataset.org/) | 100 | 300 | Motion-blur quality and detection |
| Collected low-light | — | 15 pairs | Real-world comparison |
| Collected motion blur | — | 15 scenes | Real-world comparison |
| Collected combined | — | 10 scenes | Real-world comparison |

### LOL and ExDark

Download the [LOL archive](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset), [ExDark images](https://www.kaggle.com/datasets/washingtongold/exdark-dataset), and ExDark ground-truth annotations from the [official ExDark repository](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset). Extract them into the following layout (remove extra archive wrapper directories if needed):

```text
data/
├── LOL/
│   ├── our485/{low,high}/
│   └── eval15/{low,high}/
└── ExDark/
    ├── images/<Class>/
    ├── annotations/<Class>/
    └── imageclasslist.txt
```

```bash
curl -L -o data/ExDark/imageclasslist.txt https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/master/Groundtruth/imageclasslist.txt
python dataset/exdark.py
python dataset/make_splits.py
```

The split manifests use seed 253. ExDark annotations are mapped to COCO class IDs.

### COCO and synthetic motion blur

```bash
python dataset/coco.py --root dataset/coco --download annotations
python dataset/coco.py --root dataset/coco --prepare --count 400 --dev-size 100 --seed 42
python dataset/coco.py --root dataset/coco --download selected
python degradation/synthetic_blur.py --split both --lengths 5 11 17 --angles 0 45 90 135 --noise-std 0 --seed 42
```

The 12 blur configurations produce 1,200 development and 3,600 test variants. Splitting by source image prevents leakage between development and test sets.

Collected photographs are included under `dataset/real_*/`. Real-image detector predictions are qualitative; confidence is not ground-truth accuracy.

## 4. Low-Light Enhancement

| ID | Method | Type |
|---|---|---|
| A | Original input | Baseline |
| B | CLAHE | Traditional |
| C | Adaptive gamma → CLAHE | Modified traditional |
| D | Zero-DCE | Learning-based |
| E | Zero-DCE + gain cap | Modified learning-based |

### Parameter tuning

The selected settings are stored in `configs/low_light_tuned.json`: CLAHE uses clip limit 2 and an 8×8 grid; adaptive gamma uses target 0.5 and range [0.35, 1]; Zero-DCE gain is capped at 3× in E. To evaluate candidate settings on the development split:

```bash
python scripts/run_low_light.py --split dev --methods C E --gamma-range 0.35 1.0 --gain-cap 3
python scripts/evaluate.py --split dev --methods C E
```

### Test and collected images

```bash
python scripts/run_low_light.py --split test --methods A B C D E
python scripts/evaluate.py --split test
python scripts/run_low_light.py --split test --datasets real
python scripts/evaluate.py --split test --datasets real
```

Outputs: `results/low_light/` and `results/evaluation/test/`.

## 5. Motion Deblurring

| ID | Method | Type |
|---|---|---|
| A | Blurred input | Baseline |
| B | Wiener (true PSF) | Traditional oracle |
| C | Wiener (estimated PSF) | Modified traditional |
| D | MPRNet | Learning-based |
| E | MPRNet + unsharp masking | Modified learning-based |

### Parameter tuning

```bash
python src/motion_blur/tune_wiener.py --lambda-values 0.0001 0.001 0.01 0.1
python src/motion_blur/tune_psf_estimation.py --fft-sizes 256 512 --angle-steps 1 3
python src/motion_blur/mprnet.py --split development --device auto --tile-size 0
python src/motion_blur/tune_mprnet_unsharp.py --sigmas 0.5 1.0 1.5 --amounts 0 0.1 0.2 0.3 0.5 --selection-metric psnr
```

Selected by mean development PSNR: Wiener λ = 0.01; PSF FFT size = 256, angle step = 1°; unsharp σ = 0.5, amount = 0.2.

### Test restoration and evaluation

```bash
python src/motion_blur/wiener.py --split test --lambda-reg 0.01
python src/motion_blur/psf_estimation.py --split test --lambda-reg 0.01 --fft-size 256 --angle-step 1
python src/motion_blur/mprnet.py --split test --device auto --tile-size 0
python src/motion_blur/mprnet_unsharp.py --split test --sigma 0.5 --amount 0.2

python src/evaluation/evaluate_quality.py --split test --methods blurred wiener_true_psf wiener_estimated_psf mprnet mprnet_unsharp
python src/evaluation/evaluate_yolo.py --split test --methods blurred wiener_true_psf wiener_estimated_psf mprnet mprnet_unsharp --weights weights/yolo/yolov8n.pt --device auto --visualize 12
```

Use `--tile-size 256 --overlap 32` if full-image MPRNet inference exceeds memory. Keep inference settings consistent across development and test; tiled and full-image inference are different protocols. The motion-blur detector uses the script's default 15 target classes, image size 640, AP confidence cutoff 0.001, and precision/recall cutoff 0.25.

### Collected images

```bash
python src/motion_blur/psf_estimation.py --data-dir dataset/real_motion_blur --split test --lambda-reg 0.01 --fft-size 256 --angle-step 1
python src/motion_blur/mprnet.py --data-dir dataset/real_motion_blur --split test --device auto --tile-size 256 --overlap 32
python src/motion_blur/mprnet_unsharp.py --data-dir dataset/real_motion_blur --split test --sigma 0.5 --amount 0.2
python scripts/generate_real_motion_comparisons.py --yolo --weights weights/yolo/yolov8n.pt
```

The 15 blurred images are listed in `test/metadata.csv`. Sharp references are not required for these qualitative comparisons and are not included in the current repository.

Outputs: `results/motion_blur/`, `results/motion_blur/yolo/test/`, and `results/real_motion_blur/`.

## 6. Combined Artifacts

Apply synthetic motion blur (11 pixels, 45°) and Gaussian noise (σ = 2 on the 8-bit scale) to the original LOL and ExDark low-light inputs. Compare single restorations and both cascade orders.

| ID | Method | ID | Method |
|---|---|---|---|
| A | Input | F | MPRNet |
| B | Estimated-PSF Wiener | G | Zero-DCE |
| C | CLAHE | H | MPRNet → Zero-DCE |
| D | Wiener → CLAHE | I | Zero-DCE → MPRNet |
| E | CLAHE → Wiener | | |

### Synthetic test

```bash
python degradation/combined_artifacts.py --split test --lengths 11 --angles 45 --noise-std 2 --seed 253 --overwrite
python scripts/run_combined.py --split test --methods A B C D E F G H I --wiener-psf estimated --wiener-lambda 0.01 --fft-size 256 --angle-step 3 --device auto --mprnet-tile 256 --mprnet-overlap 32
python scripts/evaluate_combined.py --split test --only quality detection runtime visualization --weights weights/yolo/yolov8n.pt --comparisons 12
```

The commands use the settings recorded in `dataset/combined/test/*/run_settings.json`. Regenerate manifests locally because archived CSVs contain machine-specific absolute paths. For CUDA evaluation, add `--device 0 --batch 4`.

### Collected images

```bash
python scripts/run_real_combined.py --device auto --wiener-lambda 0.01 --fft-size 256 --angle-step 3 --mprnet-tile 256 --mprnet-overlap 32 --yolo --weights weights/yolo/yolov8n.pt
```

Outputs: `dataset/combined/test/`, `results/combined/test/`, and `results/real_combined/`. Restoration is resumable; use `--overwrite` to recompute outputs after changing settings.

## 7. Results

Reported test-set performance (mAP50 is interpreted within each experiment, not across datasets).

### Low light

| Method | PSNR (dB) ↑ | SSIM ↑ | mAP50 ↑ |
|---|---:|---:|---:|
| Original | 8.19 | 0.198 | 0.599 |
| CLAHE | 9.65 | 0.378 | **0.608** |
| Gamma → CLAHE | **15.90** | **0.656** | 0.566 |
| Zero-DCE | 14.86 | 0.547 | 0.531 |
| Zero-DCE + cap | 11.69 | 0.458 | 0.592 |

### Motion blur

| Method | PSNR (dB) ↑ | SSIM ↑ | mAP50 ↑ |
|---|---:|---:|---:|
| Blurred | 24.45 | 0.694 | 0.2853 |
| Wiener (true PSF) | **29.76** | **0.869** | 0.4559 |
| Wiener (estimated PSF) | 26.67 | 0.754 | 0.3750 |
| MPRNet | 27.98 | 0.828 | **0.4774** |
| MPRNet + unsharp | 27.98 | 0.829 | 0.4772 |

### Combined artifacts

| Method | PSNR (dB) ↑ | SSIM ↑ | mAP50 ↑ |
|---|---:|---:|---:|
| Input | 8.14 | 0.171 | 0.267 |
| Wiener | 8.16 | 0.129 | 0.417 |
| CLAHE | 9.54 | 0.294 | 0.264 |
| Wiener → CLAHE | 9.97 | 0.202 | 0.393 |
| CLAHE → Wiener | 9.46 | 0.159 | 0.306 |
| MPRNet | 8.17 | 0.179 | **0.486** |
| Zero-DCE | **14.62** | 0.347 | 0.240 |
| MPRNet → Zero-DCE | 14.53 | **0.422** | 0.457 |
| Zero-DCE → MPRNet | 13.46 | 0.296 | 0.243 |

**Takeaway:** Better image quality does not necessarily improve detection. MPRNet achieves the best mAP50 for motion blur and combined artifacts. Both deblur-first cascades outperform their reverse order, but neither exceeds MPRNet alone. CLAHE’s improvement over the low-light input is not statistically significant.

## 8. Output Files

| Experiment | Output |
|---|---|
| Low light | `results/evaluation/test/summary.md` and `summary.json` |
| Motion parameter tuning | `results/motion_blur/*_search.csv`, selected-parameter JSON files |
| Motion quality | `results/motion_blur/test/summary.csv`, `by_length.csv`, `by_angle.csv` |
| Motion detection | `results/motion_blur/yolo/test/summary.csv` and `settings.json` |
| Combined | `results/combined/test/lol_quality_summary.csv`, `exdark_detection.csv`, `runtime.csv` |
| Real images | Comparison images and detector predictions under the corresponding result directories |

Runtime depends on hardware and resolution. Independent motion-blur restoration runtime is not available as a complete comparable benchmark.

## 9. References and Credits

- [LOL / Deep Retinex Decomposition (BMVC 2018)](https://daooshee.github.io/BMVC2018website/)
- [ExDark (CVIU 2019)](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset)
- [COCO](https://cocodataset.org/)
- [Zero-DCE (CVPR 2020)](https://github.com/Li-Chongyi/Zero-DCE)
- [MPRNet (CVPR 2021)](https://github.com/swz30/MPRNet)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

Public datasets and pretrained models remain subject to their original licenses.
