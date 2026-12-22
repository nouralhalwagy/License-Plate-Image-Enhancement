"""Unsharp masking

    output = input + amount * (input - gaussian_blur(input, sigma))

Parameters:
    sigma  = standard deviation of the Gaussian blur used to estimate the
             low-frequency (blurred) part of the image
    amount = strength of the sharpening (0 = no change, larger = stronger)

The setting is chosen on the tune images only (highest SSIM).
"""
import cv2
import numpy as np

# Every (sigma, amount) pair to try on the tune images.
SETTINGS = [
    {"sigma": 1.0, "amount": 0.10},
    {"sigma": 1.0, "amount": 0.25},
    {"sigma": 1.0, "amount": 0.50},
    {"sigma": 1.5, "amount": 0.50},
    {"sigma": 2.0, "amount": 0.75},
    {"sigma": 3.0, "amount": 1.00},
    {"sigma": 3.0, "amount": 1.50},
]


def enhance(img, sigma, amount):
    """img is a grayscale uint8 image. Return an image of the same size and type.

    Unsharp masking: subtract a Gaussian-blurred copy (the "unsharp" mask)
    from the original and add the difference back, weighted by amount.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return sharpened.astype(np.uint8)


# ============================================================
# Unsharp Masking – Implementation and Results
# ============================================================
#
# 1. How the Filter Works
#
# Unsharp masking sharpens an image by emphasising edges and fine
# detail. A Gaussian blur is first applied to the image to make a
# smoothed copy. The difference between the original and the blurred
# copy is the "mask", which contains the high-frequency detail.
# That mask is scaled by amount and added back to the original:
#
#     output = input + amount * (input - GaussianBlur(input, sigma))
#
# sigma sets the size of the neighbourhood used by the blur (small
# sigma targets fine detail, large sigma targets wider edges) and
# amount sets how strongly the edges are boosted.
#
# 2. Settings and Best Result
#
# Seven (sigma, amount) settings were tested on the tuning images,
# from a very mild (1.0, 0.10) up to a strong (3.0, 1.50).
#
# The setting that won was sigma = 1.0, amount = 0.10 with
# SSIM = 0.6487 (baseline no-filter SSIM = 0.6488), PSNR = 22.514 dB
# and MSE = 590.35. It won because it is the mildest setting and so
# preserves the original image structure best. Every stronger setting
# lowered SSIM, PSNR and MSE: for example (3.0, 1.50) dropped SSIM to
# 0.6076 and PSNR to 22.083 dB.
#
# On the test images the chosen setting scored MSE = 587.04,
# PSNR = 22.536 dB and SSIM = 0.6453, which is virtually identical
# to the no-filter baseline (MSE = 587.02, PSNR = 22.536 dB,
# SSIM = 0.6453).
#
# 3. Where It Fails
#
# Unsharp masking is a sharpening method, not a deblurring method.
# It increases the contrast of edges that already exist, but it
# cannot recreate character strokes that were lost to motion blur.
# The blurred input already has no sharp high-frequency detail, so
# boosting the difference amplifies existing noise and creates bright
# and dark halos around characters instead of making them readable.
#
# In the comparison image the chosen mild setting looks practically
# identical to the blurred input; stronger settings look "crisper"
# but score worse against the sharp reference and do not actually
# recover the characters. Unsharp masking is therefore useful for
# mildly soft images, but Wiener filtering is better suited to
# reversing the motion blur in this dataset.
