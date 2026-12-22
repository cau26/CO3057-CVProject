"""Flat-lay garment segmentation and anchor extraction (CO3057 Chap 06-07, 10-11).

Supports transparent RGBA PNGs, Lab background-difference thresholding, and
GrabCut, followed by Morphological Opening, Closing, Hole Filling, and Largest
Connected Component extraction.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

from .contracts import GarmentSegResult, PreprocessedImage
from .silhouette_module import refine_silhouette_mask


def _segment_by_border_threshold(bgr: np.ndarray, diff_thr: float) -> np.ndarray:
    """Segment flat-lay garment against relatively uniform background in Lab space."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = bgr.shape[:2]
    margin = max(4, min(h, w) // 25)
    border_pixels = np.concatenate(
        [
            lab[:margin, :, :].reshape(-1, 3),
            lab[-margin:, :, :].reshape(-1, 3),
            lab[:, :margin, :].reshape(-1, 3),
            lab[:, -margin:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg_median[None, None, :], axis=2)

    # Combine fixed floor with Otsu when contrast distribution is bimodal
    dist_u8 = np.clip(dist * 2.5, 0, 255).astype(np.uint8)
    otsu_thr, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    effective_thr = max(diff_thr, float(otsu_thr) / 2.5 * 0.75)
    raw_mask = (dist >= effective_thr).astype(np.uint8) * 255
    return raw_mask


def _segment_by_grabcut(bgr: np.ndarray, iters: int = 5) -> np.ndarray:
    """Segment flat-lay garment using GrabCut with border pixels marked background."""
    h, w = bgr.shape[:2]
    pad_x = max(4, w // 25)
    pad_y = max(4, h // 25)
    rect = (pad_x, pad_y, max(1, w - 2 * pad_x), max(1, h - 2 * pad_y))
    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bgd = np.zeros((1, 65), dtype=np.float64)
    fgd = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(bgr, gc_mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    return np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)


def _row_span(mask: np.ndarray, y: int) -> Tuple[float, float]:
    """Find outer left/right foreground x-coordinates near row y."""
    h, w = mask.shape[:2]
    y_c = int(np.clip(y, 0, h - 1))
    for dy in (0, -2, 2, -5, 5, -10, 10):
        yy = int(np.clip(y_c + dy, 0, h - 1))
        xs = np.where(mask[yy] > 127)[0]
        if len(xs) >= 2:
            return float(xs.min()), float(xs.max())
    return 0.0, float(w - 1)


def segment_garment(
    garment_img: PreprocessedImage,
    seg_cfg: Dict[str, Any],
    anchor_ratios: Dict[str, float],
    method_override: str | None = None,
) -> GarmentSegResult:
    """Extract clean garment mask and structural anchor points from flat-lay image."""
    bgr = garment_img.bgr
    method = method_override or str(seg_cfg.get("method", "auto"))
    open_k = int(seg_cfg.get("morph_open_kernel", 5))
    close_k = int(seg_cfg.get("morph_close_kernel", 9))
    diff_thr = float(seg_cfg.get("bg_diff_threshold", 22.0))
    gc_iters = int(seg_cfg.get("grabcut_iters", 5))

    if method == "auto" and garment_img.alpha is not None:
        # Check if alpha actually carries transparency (not all-255)
        if np.any(garment_img.alpha < 240):
            raw_mask = (garment_img.alpha > 127).astype(np.uint8) * 255
            method_used = "alpha_channel"
        else:
            raw_mask = _segment_by_border_threshold(bgr, diff_thr)
            method_used = "threshold"
    elif method in ("auto", "threshold"):
        raw_mask = _segment_by_border_threshold(bgr, diff_thr)
        method_used = "threshold"
    elif method == "grabcut":
        raw_mask = _segment_by_grabcut(bgr, iters=gc_iters)
        method_used = "grabcut"
    else:
        raise ValueError(f"Unknown garment segmentation method: {method}")

    clean_mask = refine_silhouette_mask(raw_mask, open_kernel=open_k, close_kernel=close_k)
    ys, xs = np.where(clean_mask > 127)
    if len(xs) == 0:
        raise RuntimeError(
            f"Garment segmentation ({method_used}) produced an empty mask."
        )

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bbox = (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)
    garment_len_px = float(max(1, y_max - y_min))

    sh_y = int(round(y_min + float(anchor_ratios.get("shoulder_y", 0.14)) * garment_len_px))
    ch_y = int(round(y_min + float(anchor_ratios.get("chest_y", 0.36)) * garment_len_px))
    wa_y = int(round(y_min + float(anchor_ratios.get("waist_y", 0.72)) * garment_len_px))
    hm_y = int(round(y_min + float(anchor_ratios.get("hem_y", 0.97)) * garment_len_px))

    sh_xl, sh_xr = _row_span(clean_mask, sh_y)
    ch_xl, ch_xr = _row_span(clean_mask, ch_y)
    wa_xl, wa_xr = _row_span(clean_mask, wa_y)
    hm_xl, hm_xr = _row_span(clean_mask, hm_y)

    # Collar center at top midline of garment
    cx = 0.5 * (hm_xl + hm_xr)
    col_ys = np.where(clean_mask[:, int(round(cx))] > 127)[0]
    collar_y = float(col_ys.min()) if len(col_ys) > 0 else float(y_min)

    # For T-shirts, chest/waist body span excludes outstretched sleeves
    torso_xl = max(ch_xl, wa_xl - 0.08 * (wa_xr - wa_xl))
    torso_xr = min(ch_xr, wa_xr + 0.08 * (wa_xr - wa_xl))
    if torso_xr <= torso_xl + 5:
        torso_xl, torso_xr = wa_xl, wa_xr

    anchors = {
        "collar": (cx, collar_y),
        "top_center": (cx, float(y_min)),
        "left_shoulder": (torso_xl, float(sh_y)),
        "right_shoulder": (torso_xr, float(sh_y)),
        "outer_left_shoulder": (sh_xl, float(sh_y)),
        "outer_right_shoulder": (sh_xr, float(sh_y)),
        "chest_left": (torso_xl, float(ch_y)),
        "chest_right": (torso_xr, float(ch_y)),
        "left_hem": (hm_xl, float(hm_y)),
        "right_hem": (hm_xr, float(hm_y)),
        "hem_center": (0.5 * (hm_xl + hm_xr), float(hm_y)),
    }

    return GarmentSegResult(
        bgr=bgr,
        raw_mask=raw_mask,
        clean_mask=clean_mask,
        bbox=bbox,
        garment_shoulder_px=float(max(1.0, torso_xr - torso_xl)),
        garment_chest_px=float(max(1.0, torso_xr - torso_xl)),
        garment_waist_px=float(max(1.0, wa_xr - wa_xl)),
        garment_length_px=garment_len_px,
        anchors=anchors,
        method_used=method_used,
    )
