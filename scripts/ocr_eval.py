"""OCR recognition test: does enhancement help a text-recognition model read the plate?

Run from the main project folder (after every filter has been tuned):
    python scripts/ocr_eval.py            all 500 test images
    python scripts/ocr_eval.py --n 50     only the first 50 (quick check)

For every test pair the OCR model reads:
  - the SHARP image      -> reference text
  - the BLURRED image    -> "before enhancement"
  - each filter's result -> "after enhancement"
Only letters and digits are compared (the Chinese province character is ignored).
Accuracy = 1 - edit distance / reference length, so 100% means identical text.
"""
import argparse
import importlib.util
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from rapidocr_onnxruntime import RapidOCR

ROOT = Path(__file__).resolve().parents[1]
FILTERS = ROOT / "filters"
METRICS = ROOT / "results" / "metrics"
COMPARISONS = ROOT / "results" / "comparisons"
SKIP = {"template", "__init__"}
MIN_REF_CHARS = 5       # the sharp image must be readable to count as a reference


def read(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Cannot read {path}")
    return img


def load_filters():
    found = {}
    for path in sorted(FILTERS.glob("*.py")):
        if path.stem in SKIP:
            continue
        try:
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if callable(getattr(module, "enhance", None)):
                found[path.stem] = module
        except Exception as error:
            print(f"Skipping {path.name}: {error}")
    return found


def best_setting(name, module):
    """Best setting from the tuning table (highest SSIM), else the first one."""
    settings = list(getattr(module, "SETTINGS", [])) or [{}]
    table_file = METRICS / f"{name}_tune.csv"
    if table_file.exists():
        try:
            table = pd.read_csv(table_file)
            tried = table[table["setting"].astype(str) != "no filter"]
            row = tried.loc[tried["SSIM"].idxmax()]
            if str(settings[int(row["setting"])]) == row["values"]:
                return settings[int(row["setting"])]
        except Exception:
            pass
    print(f"  (no tuning table for {name}: using its first setting)")
    return settings[0]


def edit_distance(a, b):
    """Number of single-character changes needed to turn a into b."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def read_plate(engine, gray):
    """Run OCR on one grayscale image and keep only A-Z and 0-9."""
    result, _ = engine(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                       use_det=False, use_cls=False, use_rec=True)
    text = result[0][0] if result else ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="use only the first N test images")
    args = parser.parse_args()

    folder = ROOT / "data" / "gray" / "test"
    files = sorted((folder / "blur").glob("*.png"))[: args.n]
    if not files:
        raise SystemExit(f"No images in {folder / 'blur'}")
    filters = {n: (m, best_setting(n, m)) for n, m in load_filters().items()}
    engine = RapidOCR()
    print(f"{len(files)} test images, filters: {', '.join(filters)}")

    rows = []
    for k, file in enumerate(files, 1):
        blur, sharp = read(file), read(folder / "sharp" / file.name)
        row = {"image": file.name, "reference": read_plate(engine, sharp),
               "no filter": read_plate(engine, blur)}
        for name, (module, setting) in filters.items():
            try:
                out = np.clip(module.enhance(blur.copy(), **setting), 0, 255).astype(np.uint8)
                row[name] = read_plate(engine, out)
            except Exception as error:
                print(f"  {name} failed on {file.name}: {error}")
                row[name] = ""
        rows.append(row)
        if k % 25 == 0:
            print(f"  {k}/{len(files)}")

    table = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    table.to_csv(METRICS / "ocr_texts.csv", index=False, encoding="utf-8-sig")

    usable = table[table["reference"].str.len() >= MIN_REF_CHARS]
    print(f"\nSharp image readable in {len(usable)} of {len(table)} images - only these are scored.")
    if usable.empty:
        raise SystemExit("OCR could not read any sharp image, so there is nothing to compare.")
    summary = []
    for method in ["no filter"] + list(filters):
        accuracy = [max(0.0, 1 - edit_distance(r, p) / len(r)) for r, p in zip(usable["reference"], usable[method])]
        exact = [r == p for r, p in zip(usable["reference"], usable[method])]
        summary.append({"method": method,
                        "char accuracy %": round(100 * np.mean(accuracy), 1),
                        "exact plate match %": round(100 * np.mean(exact), 1),
                        "images scored": len(usable)})
    summary = pd.DataFrame(summary)
    summary.to_csv(METRICS / "ocr_summary.csv", index=False)
    print(summary.to_string(index=False))

    fig = Figure(figsize=(8, 4), dpi=120, constrained_layout=True)
    ax = fig.subplots()
    x = np.arange(len(summary))
    ax.bar(x - 0.2, summary["char accuracy %"], 0.4, label="character accuracy")
    ax.bar(x + 0.2, summary["exact plate match %"], 0.4, label="exact plate match")
    ax.set_xticks(x, summary["method"])
    ax.set_ylabel("%")
    ax.set_title("OCR recognition before (no filter) and after enhancement")
    ax.legend()
    fig.savefig(COMPARISONS / "ocr_accuracy.png")
    print("\nSaved results/metrics/ocr_summary.csv, ocr_texts.csv and results/comparisons/ocr_accuracy.png")


if __name__ == "__main__":
    main()
