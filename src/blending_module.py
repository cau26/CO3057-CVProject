"""Image compositing & blending module with Seam Energy evaluation (CO3057 Chap 02 & 05).

Supported blending methods:
  - "direct": hard binary paste baseline
  - "feathering": alpha blending with Gaussian-smoothed boundary transition
  - "pyramid": multi-band Gaussian & Laplacian pyramid blending (Burt & Adelson)
  - "poisson": gradient-domain Poisson blending via cv2.seamlessClone (Perez et al. 2003)

Optional color harmonization:
  - Reinhard Color Transfer in CIE Lab space (Reinhard et al. 2001, Chap 02),
    weighted primarily toward luminance (L) to match ambient lighting while
    preserving garment hue.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict

import cv2
import numpy as np

from .contracts import BlendMethod, BlendResult, WarpResult


def compute_seam_energy(composite_bgr: np.ndarray, mask: np.ndarray) -> float:
    """Compute average gradient magnitude along the 3px compositing seam ring (Chap 03 & 05)."""
    bin_mask = (mask > 127).astype(np.uint8) * 255
    if np.count_nonzero(bin_mask) == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(bin_mask, k, iterations=1)
    eroded = cv2.erode(bin_mask, k, iterations=1)
    seam_ring = cv2.subtract(dilated, eroded) > 0
    if not np.any(seam_ring):
        return 0.0

    gray = cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = np.abs(gx) + np.abs(gy)
    return float(np.mean(grad_energy[seam_ring]))


def reinhard_color_transfer(
    source_bgr: np.ndarray,
    target_bgr: np.ndarray,
    mask: np.ndarray,
    strength: float = 0.35,
) -> np.ndarray:
    """Harmonize garment illumination to the torso background in CIE Lab (Reinhard et al. 2001).

    Transfers statistics primarily on the luminance channel (L) to match room
    brightness/contrast while applying only a gentle ambient white-balance shift
    on chrominance (a, b), preserving the garment's true dye color.
    """
    src_u8 = np.clip(source_bgr, 0, 255).astype(np.uint8)
    tgt_u8 = np.clip(target_bgr, 0, 255).astype(np.uint8)

    s = float(np.clip(strength, 0.0, 1.0))
    fg_mask = mask > 127
    if s <= 0.0 or int(np.count_nonzero(fg_mask)) < 10:
        return src_u8.copy()

    h, w = fg_mask.shape[:2]
    # Torso background region: area under and immediately around the warped garment mask
    ksize = max(15, min(41, int(round(min(h, w) * 0.04)) | 1))
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bin_mask = fg_mask.astype(np.uint8) * 255
    bg_region = cv2.dilate(bin_mask, dilate_k, iterations=1) > 0
    if int(np.count_nonzero(bg_region)) < 10:
        return src_u8.copy()

    # Convert to float32 CIE Lab (L in [0, 100], a/b in [-127, 127])
    src_lab = cv2.cvtColor(src_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    tgt_lab = cv2.cvtColor(tgt_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)

    # Default strength=0.35 -> 0.55 on L (illumination) and 0.15 on a/b (gentle white-balance)
    w_l = float(np.clip(s * (0.55 / 0.35), 0.0, 1.0))
    w_ab = float(np.clip(s * (0.15 / 0.35), 0.0, 0.35))
    channel_weights = (w_l, w_ab, w_ab)
    channel_bounds = ((0.0, 100.0), (-127.0, 127.0), (-127.0, 127.0))

    out_lab = src_lab.copy()
    for ch, (weight, (lo, hi)) in enumerate(zip(channel_weights, channel_bounds)):
        if weight <= 0.0:
            continue
        src_vals = src_lab[:, :, ch][fg_mask]
        tgt_vals = tgt_lab[:, :, ch][bg_region]

        src_mean = float(np.mean(src_vals))
        src_std = float(np.std(src_vals))
        tgt_mean = float(np.mean(tgt_vals))
        tgt_std = float(np.std(tgt_vals))

        # Clip std ratio to [0.6, 1.5] so flat-color garments never blow out or wash out
        if src_std < 1e-3:
            std_ratio = 1.0
        else:
            std_ratio = float(np.clip(tgt_std / src_std, 0.6, 1.5))

        transferred = (src_vals - src_mean) * std_ratio + tgt_mean
        blended = (1.0 - weight) * src_vals + weight * transferred
        out_lab[:, :, ch][fg_mask] = np.clip(blended, lo, hi)

    out_bgr_f = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
    out_bgr = np.clip(out_bgr_f * 255.0, 0.0, 255.0).astype(np.uint8)

    result = src_u8.copy()
    result[fg_mask] = out_bgr[fg_mask]
    return result


def _blend_feathering(
    fg: np.ndarray, bg: np.ndarray, mask_bin: np.ndarray, feather_r: int
) -> np.ndarray:
    """Alpha blending with eroded, Gaussian-smoothed boundary transition."""
    ksize = feather_r if feather_r % 2 == 1 else feather_r + 1
    ksize = max(3, ksize)
    # Slightly erode before Gaussian blur so dark warped border pixels do not bleed in
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(mask_bin, erode_k, iterations=1)
    soft_alpha = cv2.GaussianBlur(inner.astype(np.float32) / 255.0, (ksize, ksize), 0)
    soft_alpha = np.clip(soft_alpha, 0.0, 1.0)[:, :, None]
    return np.clip(soft_alpha * fg + (1.0 - soft_alpha) * bg, 0, 255).astype(np.uint8)


def _blend_pyramid(
    fg: np.ndarray, bg: np.ndarray, mask_bin: np.ndarray, levels: int = 4
) -> np.ndarray:
    """Multi-band Gaussian & Laplacian pyramid blending (CO3057 Chap 05)."""
    if np.count_nonzero(mask_bin) == 0:
        return np.clip(bg, 0, 255).astype(np.uint8)

    # Lightly erode by 1px before smoothing so dark warped border pixels do not halo
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(mask_bin, erode_k, iterations=1)
    if np.count_nonzero(inner) == 0:
        inner = mask_bin

    # Extrapolate nearest foreground pixels into warp-padded zero exterior so
    # coarse Gaussian pyramid levels do not pull black padding across the seam
    fg_ext = fg.astype(np.float32)
    if not np.all(inner > 0):
        _, labels = cv2.distanceTransformWithLabels(
            (inner == 0).astype(np.uint8),
            cv2.DIST_L2,
            3,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        ys, xs = np.where(inner > 0)
        fg_ext = fg_ext[ys[labels - 1], xs[labels - 1]]

    soft_mask = cv2.GaussianBlur(inner.astype(np.float32) / 255.0, (5, 5), 0)
    soft_mask = np.clip(soft_mask, 0.0, 1.0)

    n_levels = max(1, int(levels))

    # 1. Build Gaussian pyramids for fg, bg, and soft mask
    g_fg = [fg_ext]
    g_bg = [bg.astype(np.float32)]
    g_m = [soft_mask]

    for _ in range(n_levels):
        ch, cw = g_fg[-1].shape[:2]
        if min(ch, cw) < 4:
            break
        g_fg.append(cv2.pyrDown(g_fg[-1]))
        g_bg.append(cv2.pyrDown(g_bg[-1]))
        g_m.append(cv2.pyrDown(g_m[-1]))

    actual_levels = len(g_fg) - 1

    # 2. Build Laplacian pyramids with exact target shape dstsize=(w, h)
    l_fg = []
    l_bg = []
    for i in range(actual_levels):
        h_i, w_i = g_fg[i].shape[:2]
        up_fg = cv2.pyrUp(g_fg[i + 1], dstsize=(w_i, h_i))
        up_bg = cv2.pyrUp(g_bg[i + 1], dstsize=(w_i, h_i))
        l_fg.append(g_fg[i] - up_fg)
        l_bg.append(g_bg[i] - up_bg)
    l_fg.append(g_fg[-1])
    l_bg.append(g_bg[-1])

    # 3. Blend each frequency band weighted by Gaussian mask pyramid
    l_out = []
    for i in range(len(l_fg)):
        gm = np.clip(g_m[i], 0.0, 1.0)[:, :, None]
        l_out.append(gm * l_fg[i] + (1.0 - gm) * l_bg[i])

    # 4. Reconstruct from coarsest level up to full resolution
    recon = l_out[-1]
    for i in range(len(l_out) - 2, -1, -1):
        h_i, w_i = l_out[i].shape[:2]
        recon = cv2.pyrUp(recon, dstsize=(w_i, h_i)) + l_out[i]

    return np.clip(recon, 0.0, 255.0).astype(np.uint8)


def _blend_poisson(
    fg_u8: np.ndarray, bg_u8: np.ndarray, mask_bin: np.ndarray, feather_r: int
) -> np.ndarray:
    """Gradient-domain Poisson blending via cv2.seamlessClone (Perez et al. 2003)."""
    h, w = bg_u8.shape[:2]
    if h < 6 or w < 6 or np.count_nonzero(mask_bin) == 0:
        return bg_u8.copy()

    # Lightly erode by 1px to drop interpolated dark warp-border gradients
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clone_mask = cv2.erode(mask_bin, erode_k, iterations=1)
    if np.count_nonzero(clone_mask) == 0:
        clone_mask = mask_bin.copy()

    # Enforce 2px safety margin around image border so seamlessClone never goes out of bounds
    clone_mask[:2, :] = 0
    clone_mask[-2:, :] = 0
    clone_mask[:, :2] = 0
    clone_mask[:, -2:] = 0

    if np.count_nonzero(clone_mask) == 0:
        return bg_u8.copy()

    x, y, bw, bh = cv2.boundingRect(clone_mask)
    if bw < 2 or bh < 2:
        return _blend_feathering(
            fg_u8.astype(np.float32), bg_u8.astype(np.float32), mask_bin, feather_r
        )

    # 1px padded bounding box stays within [1, w-1] x [1, h-1] thanks to 2px safety margin
    x0 = max(0, x - 1)
    y0 = max(0, y - 1)
    x1 = min(w, x + bw + 1)
    y1 = min(h, y + bh + 1)

    src_crop = np.ascontiguousarray(fg_u8[y0:y1, x0:x1], dtype=np.uint8)
    mask_crop = np.ascontiguousarray(clone_mask[y0:y1, x0:x1], dtype=np.uint8)
    dst_contig = np.ascontiguousarray(bg_u8, dtype=np.uint8)

    cx = int(np.clip(x + bw // 2, 1, w - 2))
    cy = int(np.clip(y + bh // 2, 1, h - 2))

    try:
        return cv2.seamlessClone(
            src_crop, dst_contig, mask_crop, (cx, cy), cv2.NORMAL_CLONE
        )
    except cv2.error as exc:
        warnings.warn(
            f"Poisson seamlessClone failed ({exc}); falling back to feathering.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _blend_feathering(
            fg_u8.astype(np.float32), bg_u8.astype(np.float32), mask_bin, feather_r
        )


def blend_garment(
    person_front_bgr: np.ndarray,
    warp: WarpResult,
    blend_cfg: Dict[str, Any],
    method_override: BlendMethod | None = None,
    use_color_transfer_override: bool | None = None,
) -> BlendResult:
    """Composite warped garment onto Front person image and compute Seam Energy."""
    method: BlendMethod = method_override or blend_cfg.get("method", "feathering")
    use_ct = (
        use_color_transfer_override
        if use_color_transfer_override is not None
        else bool(blend_cfg.get("use_color_transfer", False))
    )
    feather_r = int(blend_cfg.get("feather_radius_px", 9))
    pyramid_levels = int(blend_cfg.get("pyramid_levels", 4))
    ct_strength = float(blend_cfg.get("color_transfer_strength", 0.35))

    fg_u8 = np.clip(warp.warped_bgr, 0, 255).astype(np.uint8)
    bg_u8 = np.clip(person_front_bgr, 0, 255).astype(np.uint8)
    mask_bin = (warp.warped_mask > 127).astype(np.uint8) * 255

    if use_ct:
        fg_u8 = reinhard_color_transfer(fg_u8, bg_u8, mask_bin, strength=ct_strength)

    fg = fg_u8.astype(np.float32)
    bg = bg_u8.astype(np.float32)

    if method == "direct":
        alpha = (mask_bin > 127).astype(np.float32)[:, :, None]
        composite = np.clip(alpha * fg + (1.0 - alpha) * bg, 0, 255).astype(np.uint8)
    elif method == "feathering":
        composite = _blend_feathering(fg, bg, mask_bin, feather_r)
    elif method == "pyramid":
        composite = _blend_pyramid(fg, bg, mask_bin, levels=pyramid_levels)
    elif method == "poisson":
        composite = _blend_poisson(fg_u8, bg_u8, mask_bin, feather_r)
    else:
        raise ValueError(f"Unknown blend method: {method}")

    seam_e = compute_seam_energy(composite, mask_bin)
    return BlendResult(
        composite_bgr=composite,
        method=method,
        use_color_transfer=use_ct,
        seam_energy=seam_e,
    )
