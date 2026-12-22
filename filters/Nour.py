"""Nour - Wiener deconvolution filter (from scratch, NumPy only).

Model:  blurred = sharp (*) PSF + noise
Filter: G = conj(H) / (|H|^2 + K)   where H = FFT of the PSF
"""
import numpy as np

# Every combination of length, angle and K that the grader will try on the tune images.
SETTINGS = [
    {"length": length, "angle": angle, "K": K}
    for length in (25, 35, 45, 60)
    for angle in (-30, -15, 0, 15, 30)
    for K in (0.03, 0.1, 0.3)
]


def motion_psf(length, angle_deg):
    """Line-shaped point spread function for linear motion blur."""
    size = int(length) | 1                      # force an odd size so there is a centre pixel
    psf = np.zeros((size, size))
    c = size // 2
    theta = np.deg2rad(angle_deg)
    for t in np.linspace(-length / 2, length / 2, int(length) * 4):
        x = int(round(c + t * np.cos(theta)))
        y = int(round(c - t * np.sin(theta)))   # minus: image rows grow downward
        if 0 <= x < size and 0 <= y < size:
            psf[y, x] = 1
    return psf / psf.sum()                      # sums to 1 so brightness is unchanged


def psf_to_otf(psf, shape):
    """Zero-pad the PSF to image size, centre it at (0, 0), then take the FFT."""
    big = np.zeros(shape)
    big[:psf.shape[0], :psf.shape[1]] = psf
    big = np.roll(big, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), axis=(0, 1))
    return np.fft.fft2(big)


def wiener_deblur(blurimg, psf, K):
    """Apply the Wiener filter in the frequency domain."""
    H = psf_to_otf(psf, blurimg.shape)
    G = np.conj(H) / (np.abs(H) ** 2 + K)
    return np.real(np.fft.ifft2(np.fft.fft2(blurimg) * G))


def enhance(img, length, angle, K):
    """Grayscale uint8 in, grayscale uint8 (same size) out. Used by evaluate.py."""
    psf = motion_psf(length, angle)
    pad = psf.shape[0]
    # Reflect the borders first: the FFT treats the image as wrapping around,
    # which creates bright/dark lines at the edges. Crop the padding afterwards.
    padded = np.pad(img.astype(float), pad, mode="reflect")
    restored = wiener_deblur(padded, psf, K)[pad:-pad, pad:-pad]
    return np.clip(restored, 0, 255).astype(np.uint8)