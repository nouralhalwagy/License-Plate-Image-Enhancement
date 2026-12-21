# Grayscale License Plate Image Enhancement

A classical image-processing project that investigates how enhancement and restoration
techniques can improve the visibility of blurred and degraded vehicle license plates.

The project uses the **LPBlur (License Plate Blur) Dataset**, which contains paired
blurred license-plate images and corresponding sharp reference images.

## Project objectives

- Study the effects of motion blur, low illumination, and image degradation.
- Process both blurred inputs and sharp references in grayscale.
- Implement and compare at least four classical image-enhancement techniques.
- Evaluate enhanced outputs against their corresponding sharp references.
- Investigate whether enhancement improves license-plate character readability.

## Dataset

**Dataset:** LPBlur — License Plate Blur  
**Dataset repository and reference paper:** https://github.com/haoyGONG/LPDGAN

The project brief describes 10,288 paired images at 224 × 112 resolution, including
normal-light, low-light, and rainy-condition examples. Each pair contains a blurred
image and its corresponding sharp reference.

### Dataset requirements

- Use a subset containing **at least 500 image pairs**.
- Convert the blurred image and its matching sharp reference to grayscale using
  the same luminance conversion.
- Keep the sharp image as the reference (ground truth) for evaluation.
- Do not use test images for parameter tuning.
- Dataset files are excluded from Git; do not commit the dataset or other large files.

Place the downloaded dataset under `data/` and adapt the paths in the preparation
script to match its actual folder layout. Do not assume the downloaded archive's
folder names match this repository's structure.

## Repository structure

```text
License-Plate-Image-Enhancement/
├── data/                         # Local dataset; ignored by Git
├── scripts/
│   └── prepare_data.py           # Dataset selection, grayscale conversion, inspection
├── filters/
│   ├── member_01.py               # Enhancement methods implemented by team member 1
│   ├── member_02.py               # Enhancement methods implemented by team member 2
│   ├── member_03.py               # Enhancement methods implemented by team member 3
│   ├── member_04.py               # Enhancement methods implemented by team member 4
│   ├── member_05.py               # Enhancement methods implemented by team member 5
│   └── member_06.py               # Enhancement methods implemented by team member 6 (if needed)
├── results/
│   ├── comparisons/               # Selected before/after/reference visualizations
│   └── metrics/                   # PSNR, SSIM, and MSE result tables
├── split.csv                      # Dataset pair list and train/validation/test assignment
├── requirements.txt
├── .gitignore
└── README.md
```

Each `member_XX.py` file is a placeholder for one team member's work. Rename these
files to meaningful names or add a short ownership table once responsibilities are
confirmed. Keep shared utilities and evaluation code in `scripts/` rather than
duplicating them in each member file.

## Required enhancement methods

Implement **at least four** methods selected from the project brief:

- Histogram Equalization
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Gamma Correction
- Unsharp Masking
- Wiener Filtering
- Gaussian Filtering (where appropriate)
- Median Filtering (where appropriate)

The team may investigate additional methods, but optional extensions do not replace
the required classical techniques.

## Evaluation

Compare every enhanced image with its corresponding sharp grayscale reference.
Report at least:

- **MSE** — Mean Squared Error
- **PSNR** — Peak Signal-to-Noise Ratio
- **SSIM** — Structural Similarity Index

Also discuss character visibility, performance under low illumination, blur reduction,
noise amplification, and preservation of character edges and details. OCR-based
readability evaluation is optional.

## Setup

Python 3.10 or later is recommended.

```bash
# Create and activate a virtual environment (Windows Git Bash)
python -m venv .venv
source .venv/Scripts/activate

# Install dependencies
pip install -r requirements.txt
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Workflow

1. Download the LPBlur dataset from the source linked above.
2. Place the dataset locally under `data/`.
3. Update `scripts/prepare_data.py` to match the downloaded dataset's actual structure.
4. Select at least 500 paired examples and record the pair paths and split in `split.csv`.
5. Convert blurred images and sharp references to grayscale consistently.
6. Apply at least four enhancement techniques to the blurred images.
7. Compare outputs visually with the sharp references.
8. Calculate and save MSE, PSNR, and SSIM results.
9. Discuss strengths, limitations, and the effect on character readability.

## Dataset split file

`split.csv` is intended to contain one row per image pair. Suggested columns:

| Column | Description |
|---|---|
| `image_id` | Unique identifier for the pair |
| `blurred_path` | Path to the blurred image, relative to the repository root |
| `reference_path` | Path to the matching sharp reference, relative to the repository root |
| `split` | `train`, `validation`, or `test` |

Keep each blurred image paired with its correct reference. Decide and document the split
before tuning parameters; do not tune using the test set.

## Expected deliverables

- Python or MATLAB source code.
- Original blurred, enhanced, and sharp-reference comparisons for at least 10 examples.
- Tables reporting PSNR, SSIM, and MSE.
- Discussion of each method's advantages and limitations.
- Final report covering methodology, experiments, results, and conclusions.
- Project presentation and demonstration.

## Team contribution

Add the final team-member names and their assigned methods/scripts here once agreed.
Do not claim a method is implemented until its code and results are committed.

## Notes

- Grayscale processing is mandatory.
- At least four enhancement techniques are required.
- Sharp paired images are the reference ground truth.
- Deep-learning methods are optional extensions, not replacements for the required
  classical image-processing techniques.
