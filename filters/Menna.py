import cv2
import numpy as np

# Every setting you want to try. Each name must match an argument of enhance().
SETTINGS = [
    {"alpha": 0.10},
    {"alpha": 0.15},
    {"alpha": 0.50},
    {"alpha": 0.75},
    {"alpha": 1.00},
]


def enhance(img, alpha):
    """img is a grayscale uint8 image. Return an image of the same size and type.

    Histogram equalization blended with the original (alpha = 1.0 is full equalization).
    """
    hist = np.bincount(img.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0]

    if cdf_min == img.size:
        return img.copy()

    new_values = (cdf - cdf_min) / (img.size - cdf_min) * 255
    new_values = np.round(np.clip(new_values, 0, 255)).astype(np.uint8)
    equalized = new_values[img]

    return cv2.addWeighted(equalized, alpha, img, 1 - alpha, 0)



# ============================================================
# Histogram Equalization – Implementation and Results
# ============================================================

# 1. How the Filter Works
#
# Histogram Equalization is an image enhancement technique used
# to improve image contrast by redistributing pixel intensity
# values across the grayscale range (0–255).
#
# It calculates the image histogram and its Cumulative
# Distribution Function (CDF) to map the original intensity
# values to new values.
#
# In this project, the equalized image is blended with the
# original blurred image using an alpha parameter to control
# the strength of the enhancement.

# 2. Settings and Best Result
#
# Five alpha values were tested on the tuning dataset:
# 0.10, 0.15, 0.50, 0.75, and 1.00.
#
# The setting with alpha = 0.10 achieved the highest SSIM
# among the tested configurations.
#
# It was selected as the best setting because it provided
# the best balance among the tested values while preserving
# more of the original image.

# 3. Results and Discussion
#
# Visually, Histogram Equalization increased image contrast
# and made some boundaries and edges more distinguishable.
# However, it did not significantly recover blurred characters
# or details lost due to motion blur.
#
# On the test dataset, the filtered images achieved:
# MSE  = 639.71
# PSNR = 21.063 dB
# SSIM = 0.6302
#
# Compared to the baseline (no filter) values:
# MSE  = 587.02
# PSNR = 22.536 dB
# SSIM = 0.6453
#
# These results indicate that the filter did not improve
# the overall similarity to the sharp reference images.

# 4. Limitations
#
# The main limitation of Histogram Equalization is that it
# enhances contrast but does not restore information lost
# due to severe motion blur.
#
# Increasing alpha made the contrast more noticeable but
# also reduced similarity to the sharp reference images.
#
# Therefore, Histogram Equalization may improve visual
# contrast, but it is not sufficient on its own for restoring
# heavily blurred license plate images.