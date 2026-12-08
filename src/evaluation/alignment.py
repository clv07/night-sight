"""Align a handheld reference shot onto a photo of the same scene, and score images on the overlap.

Import example (with src/ on sys.path):
    from evaluation.alignment import align_reference, masked_quality

Used for our own night photos, whose normal-exposure references were taken handheld a few seconds
after the dark shot, so the two frames are not pixel-aligned. The reference is warped onto the
photo with a SIFT + RANSAC homography; metrics are then computed only where the warped reference
has pixels. Nothing here is specific to low light.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Features are matched at ALIGN_SIDE px on the longer side; a fit needs this many RANSAC inliers
# and this share of the ratio-test matches.
ALIGN_SIDE = 1200
MIN_INLIERS = 40
MIN_INLIER_RATIO = 0.2


@dataclass
class Alignment:
    """Result of warping a reference onto an image of the same size."""

    ok: bool
    matches: int
    inliers: int
    warped: np.ndarray | None = None  # uint8 BGR, same size as the image
    mask: np.ndarray | None = None  # bool, True where the warped reference has pixels


def resize_long(image: np.ndarray, side: int, interp: int = cv2.INTER_AREA) -> np.ndarray:
    """Resize so the longer side equals `side`; return the input unchanged if it already does."""
    h, w = image.shape[:2]
    scale = side / max(h, w)
    return image if scale == 1 else cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interp)


def align_reference(image: np.ndarray, reference: np.ndarray) -> Alignment:
    """Warp uint8 BGR `reference` onto same-size `image` with a SIFT + RANSAC homography.

    Both are equalized with CLAHE before matching, so an exposure gap of 1-2 EV does not stop it.
    """
    if image.shape != reference.shape:
        return Alignment(False, 0, 0)
    h, w = image.shape[:2]
    scale = ALIGN_SIDE / max(h, w)
    eq = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    grays = [eq.apply(cv2.cvtColor(resize_long(im, ALIGN_SIDE), cv2.COLOR_BGR2GRAY)) for im in (reference, image)]
    sift = cv2.SIFT_create(nfeatures=5000)
    (kp_r, des_r), (kp_i, des_i) = (sift.detectAndCompute(g, None) for g in grays)
    if des_r is None or des_i is None:
        return Alignment(False, 0, 0)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_r, des_i, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < MIN_INLIERS:
        return Alignment(False, len(good), 0)
    src = np.float32([kp_r[m.queryIdx].pt for m in good])
    dst = np.float32([kp_i[m.trainIdx].pt for m in good])
    H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if H is None or inliers < MIN_INLIERS or inliers / len(good) < MIN_INLIER_RATIO:
        return Alignment(False, len(good), inliers)
    S = np.diag([scale, scale, 1.0])
    H_full = np.linalg.inv(S) @ H @ S  # homography between the full-resolution frames
    warped = cv2.warpPerspective(reference, H_full, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H_full, (w, h), flags=cv2.INTER_NEAREST) > 0
    return Alignment(True, len(good), inliers, warped, mask)


def masked_quality(output: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """PSNR (dB) and SSIM of uint8 BGR `output` vs `reference`, averaged over pixels where `mask` is True."""
    from skimage.metrics import structural_similarity

    diff = (output.astype(np.float64) - reference.astype(np.float64))[mask]
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
    _, ssim_map = structural_similarity(reference, output, channel_axis=2, data_range=255, full=True)
    return {"psnr": psnr, "ssim": float(ssim_map[mask].mean())}
