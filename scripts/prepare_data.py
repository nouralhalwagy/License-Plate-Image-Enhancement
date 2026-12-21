"""Prepare paired LPBlur images. Adapt paths after inspecting the downloaded dataset."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

def main():
    # TODO: inspect the LPBlur directory layout and implement pair selection,
    # grayscale conversion, and split.csv generation.
    print(f"Dataset directory: {DATA_DIR}")
    print("Update this script for the actual downloaded LPBlur folder structure.")

if __name__ == "__main__":
    main()
