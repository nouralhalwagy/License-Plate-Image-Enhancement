"""Score one member's filter.

python scripts/evaluate.py Nour          tries every setting on the tune images
python scripts/evaluate.py Nour --test   runs the best setting on the test images
"""
import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
COMPARISONS = ROOT / "results" / "comparisons"


def read(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Cannot read {path}")
    return img


def load_pairs(part):
    folder = ROOT / "data" / "gray" / part
    files = sorted((folder / "blur").glob("*.png"))
    if not files:
        raise SystemExit(f"No images in {folder / 'blur'}. Extract gray.zip into data/ first.")
    return [(f.name, read(f), read(folder / "sharp" / f.name)) for f in files]


def score(result, sharp):
    mse = np.mean((result.astype(float) - sharp.astype(float)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-10))
    ssim = structural_similarity(sharp, result, data_range=255)
    return mse, psnr, ssim


def average(pairs, function):
    rows = []
    for name, blur, sharp in pairs:
        result = function(blur.copy())
        if result.shape != blur.shape or result.dtype != np.uint8:
            raise SystemExit("enhance() must return a uint8 image with the same size as the input.")
        rows.append(score(result, sharp))
    mse, psnr, ssim = np.mean(rows, axis=0)
    return {"MSE": round(float(mse), 2), "PSNR": round(float(psnr), 3), "SSIM": round(float(ssim), 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="your file name in filters/, without .py")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location(args.name, ROOT / "filters" / f"{args.name}.py")
    member = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(member)
    METRICS.mkdir(parents=True, exist_ok=True)
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    tune_file = METRICS / f"{args.name}_tune.csv"

    if not args.test:
        pairs = load_pairs("tune")
        rows = [{"setting": "no filter", **average(pairs, lambda img: img)}]
        for i, setting in enumerate(member.SETTINGS):
            rows.append({"setting": i, "values": str(setting),
                         **average(pairs, lambda img: member.enhance(img, **setting))})
            print(rows[-1])
        table = pd.DataFrame(rows)
        table.to_csv(tune_file, index=False)
        print("\n" + table.to_string(index=False))

    if not tune_file.exists():
        raise SystemExit("Run without --test first.")
    table = pd.read_csv(tune_file)
    tried = table[table["setting"].astype(str) != "no filter"]
    best_row = tried.loc[tried["SSIM"].idxmax()]
    best = member.SETTINGS[int(best_row["setting"])]
    if str(best) != best_row["values"]:
        raise SystemExit("SETTINGS changed since tuning. Run without --test again.")
    print(f"\nBest setting (highest SSIM on tune): {best}")

    if args.test:
        pairs = load_pairs("test")
        table = pd.DataFrame([
            {"method": "no filter", **average(pairs, lambda img: img)},
            {"method": args.name, "values": str(best),
             **average(pairs, lambda img: member.enhance(img, **best))},
        ])
        table.to_csv(METRICS / f"{args.name}_test.csv", index=False)
        print(table.to_string(index=False))
    else:
        # blurred | filtered | sharp, for 5 tune images
        strips = [np.hstack([blur, member.enhance(blur.copy(), **best), sharp])
                  for _, blur, sharp in pairs[:5]]
        cv2.imencode(".png", np.vstack(strips))[1].tofile(COMPARISONS / f"{args.name}.png")


if __name__ == "__main__":
    main()
