"""Gamma correction 

    output = 255 * (input / 255) ** gamma

Parameter:
    gamma < 1  brightens the image
    gamma = 1  no change
    gamma > 1  darkens the image

The gamma value is chosen on the tune images only (highest SSIM).
"""
import cv2
import numpy as np

# Every gamma value to try on the tune images.
SETTINGS = [{"gamma": g} for g in
            [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1, 1.5]]


def enhance(img, gamma):
    
    normalized_levels = np.arange(256) / 255.0
    lookup_table = np.round(255 * normalized_levels ** gamma).astype(np.uint8)

    return np.clip(cv2.LUT(img, lookup_table), 0, 255).astype(np.uint8)



"""Gamma Correction 

1.How the Filter Works

Gamma correction is an image enhancement technique used to adjust the brightness of an image. It applies a nonlinear power-law transformation to every pixel:

Output = 255 × (Input / 255)^gamma

Values of gamma below 1 brighten the image, values above 1 darken it, and gamma = 1 leaves the image unchanged.

In this project, a lookup table (LUT) is built once for the 256 possible gray levels and applied to the whole grayscale image. The filter only remaps pixel values and does not look at neighbouring pixels, so it cannot move or sharpen edges.

2.Settings and Best Result

Twelve gamma values were tested on the tuning dataset: 0.50 to 0.95 in steps of 0.05, then 1.0 and 1.5.

The setting with gamma = 0.95 achieved the highest SSIM among the tested configurations (0.6492 on the tuning images, compared with 0.6488 without a filter).

It was selected as the best setting because it makes only a slight brightness adjustment, which preserves the original image structure. The sharp reference images are themselves dark and have a similar average brightness to the blurred ones, so larger changes move the output away from the reference.

3.Results and Discussion

Visually, gamma = 0.95 is almost identical to the blurred input. Stronger brightening (gamma well below 1) makes dark plates easier to see, but it did not make the blurred characters readable.

On the test dataset, the filtered images achieved:
MSE = 585.08
PSNR = 22.342 dB
SSIM = 0.6460

Compared to the baseline (no filter) values:
MSE = 587.02
PSNR = 22.536 dB
SSIM = 0.6453

MSE and SSIM improved by a very small amount, while PSNR was slightly lower. These results indicate that the filter made no meaningful change to the similarity to the sharp reference images.

A higher SSIM does not necessarily mean that the license plate is easier for a human to read. Any change that makes the plate more visible, such as brightening a dark image, changes the original pixel values and reduces the SSIM score, even when the result looks better to the human eye.

4.Limitations

The main limitation of gamma correction is that it only adjusts brightness. It does not remove blur or restore details lost due to poor focus or motion, and that is not its role: the characters stay smeared whatever gamma is used.

Decreasing gamma made dark plates brighter but also reduced similarity to the dark sharp reference images, and increasing gamma darkened the plates.

Therefore, gamma correction is useful for images with brightness problems, but it is not sufficient on its own for restoring blurred license plate images. Filters that work on neighbouring pixels, such as unsharp masking or Wiener filtering, are needed for that."""
