"""Dual & Hybrid Pixel-to-cm Scale Calibration (CO3057 Chap 02, 03, 09).

Supports 3 calibration modes:
  1. "atm_card": Subject-First Wrist-Guided High-Res ROI Card Detection for
     ISO/IEC 7810 ID-1 cards (8.56 cm x 5.398 cm, AR ~ 1.586). Uses detected
     wrist keypoints to isolate hand ROIs (eliminating room clutter such as
     laptops, light switches, and baseboards), runs multi-channel Lab Canny
     edge detection on full-resolution crops, validates physical card-to-shoulder
     ratio, derives real height H_cm, and propagates cm/px to Side and Back views.
  2. "height": Uses user-provided real height (cm) divided by per-view body height (px).
  3. "hybrid": Cross-checks ATM card scale against user-provided height; flags
     discrepancies (> warn_pct) and adjusts confidence score accordingly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .contracts import (
    CalibrationMode,
    CalibrationResult,
    CardDetection,
    PoseResult,
    SilhouetteResult,
    ViewName,
)
from .pose_module import KP_L_ELBOW, KP_L_WRIST, KP_R_ELBOW, KP_R_WRIST
from .preprocessing import apply_mild_clahe


def order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates consistently as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]  # Top-Left
    ordered[2] = pts[np.argmax(s)]  # Bottom-Right
    ordered[1] = pts[np.argmin(diff)]  # Top-Right
    ordered[3] = pts[np.argmax(diff)]  # Bottom-Left
    return ordered


def _quad_side_lengths(quad: np.ndarray) -> Tuple[float, float]:
    """Return (long_side_px, short_side_px) from ordered [TL, TR, BR, BL] corners."""
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_left = float(np.linalg.norm(quad[3] - quad[0]))
    h_right = float(np.linalg.norm(quad[2] - quad[1]))
    side_a = 0.5 * (w_top + w_bot)
    side_b = 0.5 * (h_left + h_right)
    return max(side_a, side_b), min(side_a, side_b)


def _skin_fraction_in_quad(bgr: np.ndarray, quad: np.ndarray) -> float:
    """Estimate fraction of pixels inside quad matching human skin tone in YCrCb."""
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    total = int(np.count_nonzero(mask))
    if total == 0:
        return 0.0
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    skin = (
        (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 173)
        & (ycrcb[:, :, 2] >= 77)
        & (ycrcb[:, :, 2] <= 127)
    )
    return float(np.count_nonzero(skin & (mask > 0))) / float(total)


def _build_wrist_rois(
    pose_front: Optional[PoseResult],
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int]]:
    """Build hand/card search ROIs around detected Left and Right wrists (working coords)."""
    if pose_front is None or not pose_front.valid:
        return []
    kps = pose_front.keypoints
    sh_w = max(40.0, pose_front.shoulder_width_px)
    radius = int(round(np.clip(0.70 * sh_w, 75.0, 290.0)))

    rois: List[Tuple[int, int, int, int]] = []
    for wrist_idx, elbow_idx in ((KP_L_WRIST, KP_L_ELBOW), (KP_R_WRIST, KP_R_ELBOW)):
        if kps[wrist_idx, 2] < 0.30:
            continue
        wx, wy = float(kps[wrist_idx, 0]), float(kps[wrist_idx, 1])
        # Shift ROI center slightly past wrist toward hand/card along forearm vector
        if kps[elbow_idx, 2] >= 0.30:
            ex, ey = float(kps[elbow_idx, 0]), float(kps[elbow_idx, 1])
            wx += 0.22 * (wx - ex)
            wy += 0.22 * (wy - ey)
        x1 = max(0, int(round(wx - radius)))
        y1 = max(0, int(round(wy - radius)))
        x2 = min(img_w, int(round(wx + radius)))
        y2 = min(img_h, int(round(wy + radius)))
        if x2 - x1 >= 30 and y2 - y1 >= 30:
            rois.append((x1, y1, x2, y2))
    return rois


def _detect_card_in_patch(
    patch_bgr: np.ndarray,
    calib_cfg: Dict[str, Any],
    min_long_px: float,
    max_long_px: float,
    min_area_px: float,
    max_area_px: float,
    use_clahe: bool = True,
) -> Optional[CardDetection]:
    """Run multi-channel Lab Canny + RETR_TREE rectangle detector inside one BGR patch."""
    card_w_cm = float(calib_cfg.get("card_width_cm", 8.56))
    card_h_cm = float(calib_cfg.get("card_height_cm", 5.398))
    target_ar = float(calib_cfg.get("card_aspect_ratio", card_w_cm / card_h_cm))
    ar_min = float(calib_cfg.get("card_ar_min", 1.38))
    ar_max = float(calib_cfg.get("card_ar_max", 1.80))
    min_solidity = float(calib_cfg.get("card_min_solidity", 0.85))
    min_extent = float(calib_cfg.get("card_min_extent", 0.78))

    work_bgr = apply_mild_clahe(patch_bgr) if use_clahe else patch_bgr
    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_blur = cv2.GaussianBlur(l_ch, (5, 5), 0)
    a_blur = cv2.GaussianBlur(a_ch, (5, 5), 0)
    b_blur = cv2.GaussianBlur(b_ch, (5, 5), 0)

    def _lab_canny(low: int, high: int) -> np.ndarray:
        e_l = cv2.Canny(l_blur, low, high)
        e_a = cv2.Canny(a_blur, max(15, low // 2), max(45, high // 2))
        e_b = cv2.Canny(b_blur, max(15, low // 2), max(45, high // 2))
        return cv2.bitwise_or(cv2.bitwise_or(e_l, e_a), e_b)

    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    canny_low = _lab_canny(30, 100)
    canny_high = _lab_canny(60, 160)
    adap = cv2.adaptiveThreshold(
        l_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5,
    )
    primary_passes = [
        (canny_high, 0.0),
        (canny_low, 0.0),
        (adap, 0.0),
    ]
    fallback_passes = [
        (cv2.morphologyEx(canny_low, cv2.MORPH_CLOSE, close_k, iterations=1), 2.0),
    ]

    def _scan_passes(passes: List[Tuple[np.ndarray, float]]) -> Optional[CardDetection]:
        best: Optional[CardDetection] = None
        for edge_map, thickness_comp in passes:
            contours, _ = cv2.findContours(
                edge_map, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
            )
            pass_cands: List[CardDetection] = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area_px or area > max_area_px:
                    continue

                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                if hull_area <= 1e-3:
                    continue
                solidity = float(area / hull_area)
                if solidity < min_solidity:
                    continue

                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = order_quad_corners(approx.reshape(4, 2))
                    rect_area = cv2.contourArea(quad)
                else:
                    rect = cv2.minAreaRect(cnt)
                    box = cv2.boxPoints(rect)
                    quad = order_quad_corners(box)
                    rect_area = float(rect[1][0] * rect[1][1])

                if rect_area <= 1e-3:
                    continue
                extent = float(min(1.0, area / rect_area))
                if extent < min_extent:
                    continue

                long_px, short_px = _quad_side_lengths(quad)
                long_px = max(1.0, long_px - thickness_comp)
                short_px = max(1.0, short_px - thickness_comp)
                if short_px < 12.0 or long_px < min_long_px or long_px > max_long_px:
                    continue

                ar = long_px / short_px
                if ar < ar_min or ar > ar_max:
                    continue

                # Reject skin-only patches (e.g. rectangular forearm/palm)
                if _skin_fraction_in_quad(patch_bgr, quad) > 0.78:
                    continue

                ar_err = abs(ar - target_ar) / target_ar
                score = (1.0 - 2.0 * ar_err) + 0.5 * extent + 0.3 * solidity
                # Out-of-plane yaw/pitch tilt only foreshortens (shrinks) the tilted side;
                # min(W/L, H/S) selects the un-foreshortened axis under single-axis tilt.
                cm_per_px = min(card_w_cm / long_px, card_h_cm / short_px)

                pass_cands.append(
                    CardDetection(
                        quad=quad,
                        long_side_px=long_px,
                        short_side_px=short_px,
                        aspect_ratio=ar,
                        extent=extent,
                        solidity=solidity,
                        score=score,
                        cm_per_px=cm_per_px,
                    )
                )

            # Prefer outer card boundary over concentric inner borders within same pass
            for i, c in enumerate(pass_cands):
                c_center = np.mean(c.quad, axis=0)
                c_area = c.long_side_px * c.short_side_px
                is_inner = False
                for j, other in enumerate(pass_cands):
                    if i == j:
                        continue
                    o_center = np.mean(other.quad, axis=0)
                    o_area = other.long_side_px * other.short_side_px
                    dist = float(np.linalg.norm(c_center - o_center))
                    if (
                        o_area > c_area * 1.03
                        and o_area < c_area * 1.60
                        and dist < 0.20 * other.short_side_px
                    ):
                        is_inner = True
                        break
                if not is_inner and (best is None or c.score > best.score):
                    best = c
        return best

    best_primary = _scan_passes(primary_passes)
    if best_primary is not None:
        return best_primary
    return _scan_passes(fallback_passes)


def detect_reference_card(
    bgr: np.ndarray,
    calib_cfg: Dict[str, Any],
    pose_front: Optional[PoseResult] = None,
    use_clahe: bool = True,
    full_res_bgr: Optional[np.ndarray] = None,
    scale_applied: float = 1.0,
) -> Optional[CardDetection]:
    """Detect an ISO/IEC 7810 ID-1 card on the Front view.

    When pose wrists are available, restricts search strictly to wrist/hand ROIs
    (eliminating room clutter like laptops, wall switches, and baseboards) and
    uses original full-resolution crops when provided for sub-pixel accuracy.
    """
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    card_w_cm = float(calib_cfg.get("card_width_cm", 8.56))
    card_h_cm = float(calib_cfg.get("card_height_cm", 5.398))

    # Physical card-to-shoulder invariant: an 8.56 cm card is ~14-35% of human shoulder width
    if pose_front is not None and pose_front.valid and pose_front.shoulder_width_px > 20:
        min_long_work = max(18.0, 0.12 * pose_front.shoulder_width_px)
        max_long_work = min(
            float(calib_cfg.get("card_max_shoulder_ratio", 0.55)) * pose_front.shoulder_width_px,
            0.45 * pose_front.shoulder_width_px,
        )
    else:
        min_long_work = 18.0
        max_long_work = 0.45 * min(h, w)

    wrist_rois = _build_wrist_rois(pose_front, img_w=w, img_h=h)
    best_overall: Optional[CardDetection] = None

    if wrist_rois:
        # Subject-First Wrist-Guided Detection (high-res crop if available)
        use_full = full_res_bgr is not None and scale_applied < 0.999 and scale_applied > 0.0
        src_img = full_res_bgr if use_full else bgr
        inv_scale = (1.0 / scale_applied) if use_full else 1.0
        sh_full, sw_full = src_img.shape[:2]

        min_long_src = min_long_work * inv_scale
        max_long_src = max_long_work * inv_scale
        min_area_src = max(150.0, (min_long_src * (min_long_src / 1.85)) * 0.65)
        max_area_src = (max_long_src * (max_long_src / 1.30)) * 1.25

        for rx1, ry1, rx2, ry2 in wrist_rois:
            fx1 = max(0, int(round(rx1 * inv_scale)))
            fy1 = max(0, int(round(ry1 * inv_scale)))
            fx2 = min(sw_full, int(round(rx2 * inv_scale)))
            fy2 = min(sh_full, int(round(ry2 * inv_scale)))
            patch = src_img[fy1:fy2, fx1:fx2]
            if patch.size == 0:
                continue

            det = _detect_card_in_patch(
                patch_bgr=patch,
                calib_cfg=calib_cfg,
                min_long_px=min_long_src,
                max_long_px=max_long_src,
                min_area_px=min_area_src,
                max_area_px=max_area_src,
                use_clahe=use_clahe,
            )
            if det is None:
                continue

            # Map quad & measurements back to working image coordinate space
            quad_work = (det.quad + np.array([fx1, fy1], dtype=np.float32)) * (
                1.0 / inv_scale
            )
            long_work = det.long_side_px / inv_scale
            short_work = det.short_side_px / inv_scale
            cm_per_px_work = min(card_w_cm / long_work, card_h_cm / short_work)

            mapped = CardDetection(
                quad=quad_work.astype(np.float32),
                long_side_px=long_work,
                short_side_px=short_work,
                aspect_ratio=det.aspect_ratio,
                extent=det.extent,
                solidity=det.solidity,
                score=det.score,
                cm_per_px=cm_per_px_work,
            )
            if best_overall is None or mapped.score > best_overall.score:
                best_overall = mapped

        # Also check chest center only if no card found near hands (supports chest-held cards)
        if best_overall is not None:
            return best_overall

        if pose_front is not None and pose_front.valid:
            cx_t = 0.5 * (pose_front.shoulder_mid[0] + pose_front.hip_mid[0])
            cy_t = 0.5 * (pose_front.shoulder_mid[1] + pose_front.hip_mid[1])
            half_w = int(round(0.65 * pose_front.shoulder_width_px))
            half_h = int(round(0.55 * pose_front.torso_height_px))
            tx1 = max(0, int(round((cx_t - half_w) * inv_scale)))
            ty1 = max(0, int(round((cy_t - half_h) * inv_scale)))
            tx2 = min(sw_full, int(round((cx_t + half_w) * inv_scale)))
            ty2 = min(sh_full, int(round((cy_t + half_h) * inv_scale)))
            patch = src_img[ty1:ty2, tx1:tx2]
            if patch.size > 0:
                det = _detect_card_in_patch(
                    patch_bgr=patch,
                    calib_cfg=calib_cfg,
                    min_long_px=min_long_src,
                    max_long_px=max_long_src,
                    min_area_px=min_area_src,
                    max_area_px=max_area_src,
                    use_clahe=use_clahe,
                )
                if det is not None:
                    quad_work = (det.quad + np.array([tx1, ty1], dtype=np.float32)) * (
                        1.0 / inv_scale
                    )
                    long_work = det.long_side_px / inv_scale
                    short_work = det.short_side_px / inv_scale
                    return CardDetection(
                        quad=quad_work.astype(np.float32),
                        long_side_px=long_work,
                        short_side_px=short_work,
                        aspect_ratio=det.aspect_ratio,
                        extent=det.extent,
                        solidity=det.solidity,
                        score=det.score,
                        cm_per_px=min(card_w_cm / long_work, card_h_cm / short_work),
                    )
        return None

    # Fallback full-image scan when pose is not provided
    min_area = float(calib_cfg.get("card_min_area_ratio", 0.0010)) * img_area
    max_area = float(calib_cfg.get("card_max_area_ratio", 0.15)) * img_area
    return _detect_card_in_patch(
        patch_bgr=bgr,
        calib_cfg=calib_cfg,
        min_long_px=min_long_work,
        max_long_px=max_long_work,
        min_area_px=min_area,
        max_area_px=max_area,
        use_clahe=use_clahe,
    )


def _view_height_px(pose: PoseResult, silhouette: Optional[SilhouetteResult]) -> float:
    """Prefer full-body silhouette span (head-to-toe) when clean, else pose estimate."""
    if silhouette is not None and silhouette.valid and pose.is_full_body:
        sil_h = float(silhouette.bottom_y - silhouette.top_y)
        if sil_h > 0.70 * pose.body_height_px:
            return sil_h
    return max(1.0, pose.body_height_px)


def calibrate_multi_view(
    front_bgr: np.ndarray,
    poses: Dict[ViewName, PoseResult],
    silhouettes: Dict[ViewName, SilhouetteResult],
    calib_cfg: Dict[str, Any],
    mode: Optional[CalibrationMode] = None,
    height_cm: Optional[float] = None,
    use_clahe: bool = True,
    front_full_res_bgr: Optional[np.ndarray] = None,
    front_scale_applied: float = 1.0,
) -> CalibrationResult:
    """Compute cm/px for Front, Side, and Back views under atm_card, height, or hybrid mode."""
    selected_mode: CalibrationMode = mode or calib_cfg.get("mode", "hybrid")
    warn_pct = float(calib_cfg.get("hybrid_discrepancy_warn_pct", 8.0))
    warnings: List[str] = []

    heights_px: Dict[ViewName, float] = {
        v: _view_height_px(poses[v], silhouettes.get(v))
        for v in ("front", "side", "back")
    }

    card_det: Optional[CardDetection] = None
    card_scale: Optional[float] = None
    if selected_mode in ("atm_card", "hybrid"):
        card_det = detect_reference_card(
            front_bgr,
            calib_cfg=calib_cfg,
            pose_front=poses["front"],
            use_clahe=use_clahe,
            full_res_bgr=front_full_res_bgr,
            scale_applied=front_scale_applied,
        )
        if card_det is not None:
            implied_h = card_det.cm_per_px * heights_px["front"]
            if 120.0 <= implied_h <= 220.0:
                card_scale = card_det.cm_per_px
            else:
                warnings.append(
                    f"Rejected detected card: implied height {implied_h:.1f} cm is outside "
                    f"[120, 220] cm (card likely occluded by fingers or false match)."
                )
                card_det = None
        else:
            warnings.append("Reference ATM card not detected on Front view.")

    height_scale: Optional[float] = None
    if height_cm is not None and height_cm > 0:
        height_scale = float(height_cm) / heights_px["front"]

    discrepancy_pct: Optional[float] = None
    confidence = 0.0
    method_used = str(selected_mode)

    if selected_mode == "height":
        if height_scale is None:
            raise ValueError("Height calibration mode requires --height-cm > 0.")
        front_scale = height_scale
        est_height_cm = float(height_cm)
        confidence = 0.82 if poses["front"].is_full_body else 0.55

    elif selected_mode == "atm_card":
        if card_scale is not None:
            front_scale = card_scale
            est_height_cm = front_scale * heights_px["front"]
            ar_err = abs(card_det.aspect_ratio - 1.5858) / 1.5858
            confidence = float(np.clip(0.95 - 1.8 * ar_err, 0.55, 0.96))
        elif height_scale is not None:
            method_used = "height_fallback"
            front_scale = height_scale
            est_height_cm = float(height_cm)
            confidence = 0.65 if poses["front"].is_full_body else 0.45
            warnings.append(
                "Fell back to height-based calibration because ATM card was not found."
            )
        else:
            raise RuntimeError(
                "ATM card not detected and no --height-cm provided for fallback."
            )

    else:  # hybrid
        if card_scale is not None and height_scale is not None:
            discrepancy_pct = abs(card_scale - height_scale) / height_scale * 100.0
            if discrepancy_pct <= warn_pct:
                front_scale = 0.60 * card_scale + 0.40 * height_scale
                confidence = float(np.clip(0.96 - 0.01 * discrepancy_pct, 0.78, 0.96))
            else:
                warnings.append(
                    f"Card vs. height calibration discrepancy is {discrepancy_pct:.1f}% "
                    f"(> {warn_pct:.1f}%). Card may be tilted or off-plane; favoring height."
                )
                front_scale = 0.30 * card_scale + 0.70 * height_scale
                confidence = float(
                    np.clip(0.75 - 0.015 * (discrepancy_pct - warn_pct), 0.40, 0.75)
                )
            est_height_cm = front_scale * heights_px["front"]
            method_used = "hybrid"
        elif card_scale is not None:
            front_scale = card_scale
            est_height_cm = front_scale * heights_px["front"]
            method_used = "atm_card"
            confidence = 0.85
        elif height_scale is not None:
            front_scale = height_scale
            est_height_cm = float(height_cm)
            method_used = "height_fallback"
            confidence = 0.65 if poses["front"].is_full_body else 0.45
            warnings.append("Hybrid mode fell back to height-only (no ATM card found).")
        else:
            raise RuntimeError(
                "Hybrid calibration failed: no ATM card detected and no --height-cm given."
            )

    # Propagate real height H_cm from Front to Side and Back views
    cm_per_px_by_view: Dict[ViewName, float] = {
        "front": front_scale,
        "side": est_height_cm / heights_px["side"],
        "back": est_height_cm / heights_px["back"],
    }

    side_diff = abs(heights_px["side"] - heights_px["front"]) / heights_px["front"] * 100.0
    back_diff = abs(heights_px["back"] - heights_px["front"]) / heights_px["front"] * 100.0
    if max(side_diff, back_diff) > 12.0:
        warnings.append(
            f"Subject distance changed across views (height px shift: "
            f"side={side_diff:.1f}%, back={back_diff:.1f}%); auto-compensated via H_cm."
        )

    return CalibrationResult(
        cm_per_px_by_view=cm_per_px_by_view,
        estimated_height_cm=est_height_cm,
        method_used=method_used,
        card_detection=card_det,
        card_cm_per_px=card_scale,
        height_cm_per_px=height_scale,
        discrepancy_pct=discrepancy_pct,
        confidence=confidence,
        warnings=warnings,
    )
