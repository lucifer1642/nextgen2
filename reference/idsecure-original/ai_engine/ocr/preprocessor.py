"""
IDSecure AI — Document Image Preprocessing & Quality Assessment
Implements resizing, boundary detection, perspective correction, deskewing,
denoising, CLAHE contrast enhancement, sharpening, and blur/brightness quality metrics.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessResult:
    original: np.ndarray
    enhanced: np.ndarray
    quality_metrics: Dict[str, float]
    quality_ok: bool
    quality_issues: list


def assess_image_quality(image: np.ndarray) -> Tuple[Dict[str, float], bool, list]:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    issues = []
    if max(w, h) < 600 or min(w, h) < 350:
        issues.append(f"Low resolution for reliable text extraction ({w}x{h}); use a larger, sharper image.")
    if blur_score < 20.0:
        issues.append(f"High blur (Laplacian variance={blur_score:.1f})")
    if brightness < 35.0:
        issues.append(f"Underexposed image (brightness={brightness:.1f})")
    elif brightness > 245.0:
        issues.append(f"Overexposed image (brightness={brightness:.1f})")

    metrics = {
        "width": int(w),
        "height": int(h),
        "blur_variance": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
    }
    return metrics, len(issues) == 0, issues


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_and_warp_document(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / float(w * h)
    if area_ratio < 0.35 or area_ratio > 0.96:
        return image

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    if len(approx) != 4:
        return image

    rect = order_points(approx.reshape(4, 2).astype("float32"))
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = max(int(width_a), int(width_b))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = max(int(height_a), int(height_b))
    if max_w < 200 or max_h < 140:
        return image

    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_w, max_h))


def preprocess_document(image: np.ndarray, apply_perspective: bool = False) -> PreprocessResult:
    metrics, ok, issues = assess_image_quality(image)
    working = detect_and_warp_document(image) if apply_perspective else image.copy()

    # Resize small images up enough for OCR while preserving document orientation.
    h, w = working.shape[:2]
    longest_side = max(h, w)
    if longest_side < 800:
        scale = 800.0 / longest_side
        working = cv2.resize(working, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    # Gentle denoising + CLAHE on L channel
    denoised = cv2.bilateralFilter(working, 5, 40, 40)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    cl = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Mild unsharp mask
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
    sharpened = cv2.addWeighted(enhanced, 1.25, gaussian, -0.25, 0)

    return PreprocessResult(
        original=image,
        enhanced=sharpened,
        quality_metrics=metrics,
        quality_ok=ok,
        quality_issues=issues,
    )
