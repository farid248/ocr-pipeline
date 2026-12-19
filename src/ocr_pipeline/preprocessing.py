"""Image preprocessing utilities for OCR (OpenCV-based).

The goal is to make text easier for the OCR engine to read on degraded
inputs: low resolution, blur, noise, skew. Every function is pure and
testable, and `preprocess()` is the composed entry point used by the pipeline.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_HEIGHT = 96  # upscale images whose text height is too small for the detector


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Return a single-channel 8-bit version of the image."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:  # RGBA -> drop alpha
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"unsupported image shape {img.shape}")


def upscale_if_small(img: np.ndarray, min_height: int = MIN_HEIGHT) -> np.ndarray:
    """2x upscale (cubic) images below `min_height` so small text is detectable."""
    h = img.shape[0]
    if h < min_height:
        f = max(2, int(np.ceil(min_height / max(h, 1))))
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return img


def denoise(img: np.ndarray) -> np.ndarray:
    """Edge-preserving denoise (bilateral keeps character strokes intact)."""
    return cv2.bilateralFilter(img, d=5, sigmaColor=40, sigmaSpace=40)


def binarize(img: np.ndarray) -> np.ndarray:
    """Adaptive (Gaussian) threshold that copes with uneven illumination."""
    img = to_grayscale(img)
    return cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def estimate_skew(img: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate text skew with the projection-profile method.

    The classic document-deskew approach: for each candidate angle, rotate
    the (downscaled) binary text mask and measure the variance of its
    horizontal projection (row sums). Text lines are sharp exactly at the
    alignment angle, which maximises that variance. Coarse 2° sweep first,
    then 0.5° refinement around the best.

    Returns the angle that *cancels* the skew (pass it to `rotate`).
    """
    gray = to_grayscale(img)
    h, w = gray.shape
    scale = min(1.0, 800.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    binary = cv2.medianBlur(binary, 3)
    if cv2.countNonZero(binary) < 50:
        return 0.0

    ch, cw = binary.shape
    center = (cw / 2.0, ch / 2.0)

    def projection_variance(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(binary, m, (cw, ch), flags=cv2.INTER_NEAREST,
                             borderValue=0)
        return float(rot.sum(axis=1).var())

    angles = np.arange(-max_angle, max_angle + 1e-9, 2.0)
    best_a = float(angles[int(np.argmax([projection_variance(a) for a in angles]))])
    best_v = projection_variance(best_a)
    for a in np.arange(best_a - 2.0, best_a + 2.0 + 1e-9, 0.5):
        if abs(a) > max_angle:
            continue
        v = projection_variance(a)
        if v > best_v:
            best_a, best_v = float(a), v
    return best_a


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the image clockwise by `angle` degrees around its centre."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def deskew(img: np.ndarray) -> np.ndarray:
    """Correct small rotations (common in phone photos of documents)."""
    angle = estimate_skew(img)
    if abs(angle) < 0.2 or abs(angle) > 15.0:
        return img
    return rotate(img, angle)


def preprocess(img: np.ndarray, denoise_enabled: bool = True,
               deskew_enabled: bool = True, binarize_enabled: bool = False) -> np.ndarray:
    """Compose the preprocessing stages used by `pipeline.extract_text`.

    Binarization is OFF by default: the CRAFT text detector relies on texture,
    so aggressive binarization usually hurts more than it helps on clean-ish
    scans. The benchmark script measures both paths so the trade-off is
    documented instead of assumed.
    """
    out = to_grayscale(img)
    out = upscale_if_small(out)
    if denoise_enabled:
        out = denoise(out)
    if deskew_enabled:
        out = deskew(out)
    if binarize_enabled:
        out = binarize(out)
    return out
