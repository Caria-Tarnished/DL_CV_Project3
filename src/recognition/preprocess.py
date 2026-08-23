from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class PreprocessOptions:
    denoise: str = "none"  # none|bilateral|nlm
    clahe: bool = False
    sharpen: bool = False
    gamma: float = 1.0
    adaptive_thresh: bool = False


def _apply_denoise(img: np.ndarray, mode: str) -> np.ndarray:
    if mode == "bilateral":
        return cv2.bilateralFilter(img, 7, 75, 75)
    if mode == "nlm":
        return cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
    return img


def _apply_clahe(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def _apply_sharpen(img: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.addWeighted(img, 1.5, blur, -0.5, 0)


def _apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    if gamma <= 0:
        return img
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)]).astype(
        np.uint8
    )
    return cv2.LUT(img, table)


def _apply_adaptive_thresh(img: np.ndarray) -> np.ndarray:
    bsize = 15
    if bsize % 2 == 0:
        bsize += 1
    th = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        bsize,
        5,
    )
    return th


def apply_preprocess(
    gray: np.ndarray,
    opts: PreprocessOptions | None,
) -> np.ndarray:
    if opts is None:
        return gray
    out = gray
    if opts.denoise in {"bilateral", "nlm"}:
        out = _apply_denoise(out, opts.denoise)
    if opts.clahe:
        out = _apply_clahe(out)
    if opts.sharpen:
        out = _apply_sharpen(out)
    if opts.gamma and abs(opts.gamma - 1.0) > 1e-6:
        out = _apply_gamma(out, opts.gamma)
    if opts.adaptive_thresh:
        out = _apply_adaptive_thresh(out)
    return out
