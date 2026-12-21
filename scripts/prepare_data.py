"""Pick 600 LPBlur pairs, convert them to grayscale and split: 100 tune, 500 test."""
import csv
import random
from pathlib import Path

import cv2
import numpy as np

RAW = Path("data/raw/LPBlur")
OUT = Path("data/gray")
N_TUNE, N_TEST = 100, 500
SEED = 42


def list_images(folder):
    """Map each image's path (without extension) to the file."""
    return {p.relative_to(folder).with_suffix("").as_posix(): p
            for p in folder.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}


def to_gray(src, dst):
    # fromfile/tofile also work with Chinese file names on Windows
    img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", gray)[1].tofile(dst)


def main():
    blur, sharp = list_images(RAW / "blur"), list_images(RAW / "sharp")
    names = sorted(blur.keys() & sharp.keys())
    print(f"blur: {len(blur)}  sharp: {len(sharp)}  matching pairs: {len(names)}")
    if len(names) < N_TUNE + N_TEST:
        raise SystemExit(f"Not enough pairs. Example blur names: {sorted(blur)[:3]}, "
                         f"sharp names: {sorted(sharp)[:3]}")
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. Delete it first, then run again.")

    chosen = random.Random(SEED).sample(names, N_TUNE + N_TEST)
    rows = []
    for i, name in enumerate(chosen):
        part = "tune" if i < N_TUNE else "test"
        filename = name.replace("/", "_") + ".png"
        to_gray(blur[name], OUT / part / "blur" / filename)
        to_gray(sharp[name], OUT / part / "sharp" / filename)
        rows.append((filename, part))

    with open("split.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "set"])
        writer.writerows(rows)
    print(f"Done: {N_TUNE} tune pairs and {N_TEST} test pairs saved in {OUT}")


if __name__ == "__main__":
    main()