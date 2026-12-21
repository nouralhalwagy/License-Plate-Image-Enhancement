"""Copy this into your own file and replace the example with your filter."""
import cv2
import numpy as np

# Every setting you want to try. Each name must match an argument of enhance().
SETTINGS = [
    {"shift": -20},
    {"shift": 0},
    {"shift": 20},
]


def enhance(img, shift):
    """img is a grayscale uint8 image. Return an image of the same size and type.

    Example only (changes brightness). Replace it with your filter.
    """
    return np.clip(img.astype(int) + shift, 0, 255).astype(np.uint8)
