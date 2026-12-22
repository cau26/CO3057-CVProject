"""Multi-view body measurement module (Front + Side + Back).

Combines pose-guided horizontal scanlines with clean silhouette masks and
pose-guided arm subtraction (removing upper/lower arms along shoulder-elbow-wrist
bones on Front/Back views) to estimate Front/Back shoulder widths, torso length,
and 3D circumferences (V1 chest, V2 waist, V3 hip) using Ramanujan's ellipse
circumference formula.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .contracts import (
    BodyMeasurements,
    CalibrationResult,
    PoseResult,
    ScanlineSpan,
    SilhouetteResult,
    ViewName,
)
from .pose_module import (
    KP_L_ELBOW,
    KP_L_HIP,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_R_ELBOW,
    KP_R_HIP,
    KP_R_SHOULDER,
    KP_R_WRIST,
)


def ramanujan_ellipse_circumference(width_cm: float, depth_cm: float) -> float:
    """Approximate 3D torso circumference from orthogonal width W and depth D (cm)."""
    a = max(1e-3, width_cm * 0.5)
    b = max(1e-3, depth_cm * 0.5)
    return float(
        math.pi * (3.0 * (a + b) - math.sqrt(max(0.0, (3.0 * a + b) * (a + 3.0 * b))))
    )


def _find_horizontal_runs(row_binary: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of contiguous foreground segments (x_left, x_right) along a row."""
    padded = np.concatenate([[0], (row_binary > 127).astype(np.uint8), [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e >= s]


def _interpolate_arm_x(
    kps: np.ndarray,
    sh_idx: int,
    el_idx: int,
    wr_idx: int,
    y_query: float,
) -> Optional[float]:
    """Interpolate the x-coordinate of one arm bone centerline at row y_query."""
    for a_idx, b_idx in ((sh_idx, el_idx), (el_idx, wr_idx)):
        if kps[a_idx, 2] < 0.25 or kps[b_idx, 2] < 0.25:
            continue
        x1, y1 = float(kps[a_idx, 0]), float(kps[a_idx, 1])
        x2, y2 = float(kps[b_idx, 0]), float(kps[b_idx, 1])
        y_lo, y_hi = min(y1, y2), max(y1, y2)
        if y_lo - 4.0 <= y_query <= y_hi + 4.0 and abs(y2 - y1) > 1e-2:
            t = np.clip((y_query - y1) / (y2 - y1), 0.0, 1.0)
            return float(x1 + t * (x2 - x1))
    return None


def _build_torso_only_mask(
    clean_mask: np.ndarray,
    pose: PoseResult,
) -> np.ndarray:
    """Carve out arm limbs along shoulder->elbow->wrist bones while protecting the torso core."""
    if not pose.valid:
        return clean_mask

    h, w = clean_mask.shape[:2]
    kps = pose.keypoints
    sh_w = max(25.0, pose.shoulder_width_px)

    # Erase strokes along upper arm & forearm starting slightly below the shoulder joint
    arm_erase = np.zeros((h, w), dtype=np.uint8)
    arm_thickness = max(8, int(round(0.24 * sh_w)))
    for sh_i, el_i, wr_i in (
        (KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST),
        (KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST),
    ):
        if kps[sh_i, 2] >= 0.25 and kps[el_i, 2] >= 0.25:
            p_sh = kps[sh_i, :2]
            p_el = kps[el_i, :2]
            # Start 18% down from shoulder joint so upper shoulder cap is preserved
            p_start = p_sh + 0.18 * (p_el - p_sh)
            cv2.line(
                arm_erase,
                (int(round(p_start[0])), int(round(p_start[1]))),
                (int(round(p_el[0])), int(round(p_el[1]))),
                255,
                thickness=arm_thickness,
            )
            if kps[wr_i, 2] >= 0.25:
                p_wr = kps[wr_i, :2]
                cv2.line(
                    arm_erase,
                    (int(round(p_el[0])), int(round(p_el[1]))),
                    (int(round(p_wr[0])), int(round(p_wr[1]))),
                    255,
                    thickness=max(8, int(round(0.22 * sh_w))),
                )

    # Protect the inner torso core polygon (between shoulder & hip keypoints) from accidental carving
    core_pts = []
    for idx in (KP_L_SHOULDER, KP_R_SHOULDER, KP_R_HIP, KP_L_HIP):
        if kps[idx, 2] >= 0.25:
            core_pts.append(kps[idx, :2])
    if len(core_pts) == 4:
        poly = np.array(core_pts, dtype=np.float32)
        center = np.mean(poly, axis=0, keepdims=True)
        # Slightly shrink horizontally so arm borders outside hip/shoulder are still carved
        core_inner = center + np.array([[0.82, 1.05]], dtype=np.float32) * (poly - center)
        core_protect = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(core_protect, [np.round(core_inner).astype(np.int32)], 255)
        arm_erase = cv2.bitwise_and(arm_erase, cv2.bitwise_not(core_protect))

    torso_mask = cv2.bitwise_and(clean_mask, cv2.bitwise_not(arm_erase))
    return torso_mask


def measure_scanline_span(
    mask: np.ndarray,
    y_center: int,
    torso_center_x: float,
    cm_per_px: float,
    band_half: int = 2,
    central_run_only: bool = True,
    x_clip_bounds: Optional[Tuple[int, int]] = None,
) -> Optional[ScanlineSpan]:
    """Measure horizontal width of the body mask around y_center."""
    h, w = mask.shape[:2]
    y_c = int(np.clip(y_center, 0, h - 1))
    y0 = max(0, y_c - band_half)
    y1 = min(h, y_c + band_half + 1)

    lefts: List[int] = []
    rights: List[int] = []
    for y in range(y0, y1):
        row = mask[y]
        if x_clip_bounds is not None:
            cx_min, cx_max = x_clip_bounds
            row = row.copy()
            if cx_min > 0:
                row[:cx_min] = 0
            if cx_max < w - 1:
                row[cx_max + 1 :] = 0
        runs = _find_horizontal_runs(row)
        if not runs:
            continue
        if central_run_only:
            chosen = None
            for xl, xr in runs:
                if xl <= torso_center_x <= xr:
                    chosen = (xl, xr)
                    break
            if chosen is None:
                chosen = min(
                    runs,
                    key=lambda seg: abs(0.5 * (seg[0] + seg[1]) - torso_center_x),
                )
            lefts.append(chosen[0])
            rights.append(chosen[1])
        else:
            lefts.append(runs[0][0])
            rights.append(runs[-1][1])

    if not lefts:
        return None

    x_left = int(round(float(np.median(lefts))))
    x_right = int(round(float(np.median(rights))))
    width_px = float(max(1, x_right - x_left))
    return ScanlineSpan(
        y=y_c,
        x_left=x_left,
        x_right=x_right,
        width_px=width_px,
        width_cm=width_px * cm_per_px,
    )


def _scan_view(
    view: ViewName,
    pose: PoseResult,
    sil: SilhouetteResult,
    cm_per_px: float,
    meas_cfg: Dict[str, Any],
) -> Dict[str, ScanlineSpan]:
    """Sample shoulder, chest (V1), waist (V2), and hip (V3) horizontal spans on one view."""
    sh_y = pose.shoulder_mid[1]
    hip_y = pose.hip_mid[1]
    torso_dy = max(10.0, hip_y - sh_y)
    center_x = 0.5 * (pose.shoulder_mid[0] + pose.hip_mid[0])
    use_arm_excl = bool(meas_cfg.get("arm_exclusion_enabled", True))

    y_levels = {
        "shoulder": int(round(sh_y)),
        "chest": int(round(sh_y + float(meas_cfg.get("chest_y_ratio", 0.32)) * torso_dy)),
        "waist": int(round(sh_y + float(meas_cfg.get("waist_y_ratio", 0.68)) * torso_dy)),
        "hip": int(round(sh_y + float(meas_cfg.get("hip_y_ratio", 1.00)) * torso_dy)),
    }

    torso_mask = (
        _build_torso_only_mask(sil.clean_mask, pose)
        if (view in ("front", "back") and use_arm_excl and sil.valid)
        else sil.clean_mask
    )
    h, w = sil.clean_mask.shape[:2]
    arm_half_px = int(round(0.11 * max(25.0, pose.shoulder_width_px)))

    spans: Dict[str, ScanlineSpan] = {}
    for name, y_val in y_levels.items():
        if view in ("front", "back") and name != "shoulder":
            # Also clip strictly inside the inner edge of any downward arm bone at y_val
            x_min_clip, x_max_clip = 0, w - 1
            if use_arm_excl and pose.valid:
                x_l_arm = _interpolate_arm_x(
                    pose.keypoints, KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST, float(y_val)
                )
                x_r_arm = _interpolate_arm_x(
                    pose.keypoints, KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST, float(y_val)
                )
                for x_arm in (x_l_arm, x_r_arm):
                    if x_arm is None:
                        continue
                    if x_arm < center_x:
                        x_min_clip = max(x_min_clip, int(round(x_arm + arm_half_px)))
                    else:
                        x_max_clip = min(x_max_clip, int(round(x_arm - arm_half_px)))
            bounds = (x_min_clip, x_max_clip) if x_max_clip > x_min_clip + 15 else None
            span = measure_scanline_span(
                torso_mask,
                y_center=y_val,
                torso_center_x=center_x,
                cm_per_px=cm_per_px,
                central_run_only=True,
                x_clip_bounds=bounds,
            )
            # Fallback to unclipped mask if carving left empty scanline
            if span is None:
                span = measure_scanline_span(
                    sil.clean_mask,
                    y_center=y_val,
                    torso_center_x=center_x,
                    cm_per_px=cm_per_px,
                    central_run_only=True,
                )
        else:
            span = measure_scanline_span(
                sil.clean_mask,
                y_center=y_val,
                torso_center_x=center_x,
                cm_per_px=cm_per_px,
                central_run_only=False,
            )
        if span is not None:
            spans[name] = span
    return spans


def compute_body_measurements(
    poses: Dict[ViewName, PoseResult],
    silhouettes: Dict[ViewName, SilhouetteResult],
    calibration: CalibrationResult,
    pose_cfg: Dict[str, Any],
    meas_cfg: Dict[str, Any],
) -> BodyMeasurements:
    """Aggregate Front, Side, and Back scanlines into 3D body measurements (cm)."""
    bi_deltoid = float(pose_cfg.get("bi_deltoid_factor", 1.15))
    warn_pct = float(meas_cfg.get("cross_view_warn_pct", 10.0))
    warnings: List[str] = []

    scanlines: Dict[ViewName, Dict[str, ScanlineSpan]] = {}
    for v in ("front", "side", "back"):
        scanlines[v] = _scan_view(
            view=v,
            pose=poses[v],
            sil=silhouettes[v],
            cm_per_px=calibration.cm_per_px_by_view[v],
            meas_cfg=meas_cfg,
        )

    s_front = calibration.cm_per_px_by_view["front"]
    s_back = calibration.cm_per_px_by_view["back"]

    # Bi-deltoid outer shoulder width from silhouette at shoulder height;
    # fallback to pose joint span * bi_deltoid if silhouette is abnormally wide (e.g. T-pose).
    pose_sh_front = poses["front"].shoulder_width_px * bi_deltoid * s_front
    pose_sh_back = poses["back"].shoulder_width_px * bi_deltoid * s_back

    front_sh_span = scanlines["front"].get("shoulder")
    back_sh_span = scanlines["back"].get("shoulder")

    front_shoulder_cm = (
        front_sh_span.width_cm
        if front_sh_span is not None and front_sh_span.width_cm <= 1.65 * pose_sh_front
        else pose_sh_front
    )
    back_shoulder_cm = (
        back_sh_span.width_cm
        if back_sh_span is not None and back_sh_span.width_cm <= 1.65 * pose_sh_back
        else pose_sh_back
    )
    effective_shoulder_cm = max(front_shoulder_cm, back_shoulder_cm)
    torso_length_cm = poses["front"].torso_height_px * s_front

    def _width_cm(zone: str, fallback: float) -> float:
        f_sp = scanlines["front"].get(zone)
        b_sp = scanlines["back"].get(zone)
        if f_sp is not None and b_sp is not None:
            return 0.5 * (f_sp.width_cm + b_sp.width_cm)
        if f_sp is not None:
            return f_sp.width_cm
        if b_sp is not None:
            return b_sp.width_cm
        warnings.append(f"Missing silhouette span for {zone}; used fallback.")
        return fallback

    def _depth_cm(zone: str, fallback: float) -> float:
        sp = scanlines["side"].get(zone)
        if sp is not None:
            return sp.width_cm
        warnings.append(f"Missing side depth span for {zone}; used fallback.")
        return fallback

    chest_w = _width_cm("chest", effective_shoulder_cm * 0.78)
    waist_w = _width_cm("waist", effective_shoulder_cm * 0.68)
    hip_w = _width_cm("hip", effective_shoulder_cm * 0.80)

    chest_d = _depth_cm("chest", chest_w * 0.72)
    waist_d = _depth_cm("waist", waist_w * 0.72)
    hip_d = _depth_cm("hip", hip_w * 0.72)

    if waist_w > 1.05 * effective_shoulder_cm:
        warnings.append(
            "Waist silhouette span exceeds shoulder width; arms may be touching torso or clothing is loose."
        )

    v1_chest = ramanujan_ellipse_circumference(chest_w, chest_d)
    v2_waist = ramanujan_ellipse_circumference(waist_w, waist_d)
    v3_hip = ramanujan_ellipse_circumference(hip_w, hip_d)

    diffs_pct: List[float] = []
    for zone in ("chest", "waist", "hip"):
        f_sp = scanlines["front"].get(zone)
        b_sp = scanlines["back"].get(zone)
        if f_sp is not None and b_sp is not None and f_sp.width_cm > 1.0:
            diffs_pct.append(abs(f_sp.width_cm - b_sp.width_cm) / f_sp.width_cm * 100.0)
    consistency_diff = float(np.mean(diffs_pct)) if diffs_pct else 15.0
    front_back_consistency_pct = float(np.clip(100.0 - consistency_diff, 0.0, 100.0))
    if consistency_diff > warn_pct:
        warnings.append(
            f"Front/Back silhouette width differs by {consistency_diff:.1f}% (> {warn_pct:.1f}%)."
        )

    mean_kp_conf = float(
        np.mean([poses[v].mean_keypoint_conf for v in ("front", "side", "back")])
    )
    sil_ok = 1.0 if all(silhouettes[v].valid for v in ("front", "side", "back")) else 0.5
    meas_conf = float(
        np.clip(
            0.45 * mean_kp_conf
            + 0.35 * (front_back_consistency_pct / 100.0)
            + 0.20 * sil_ok,
            0.20,
            0.98,
        )
    )

    return BodyMeasurements(
        height_cm=calibration.estimated_height_cm,
        front_shoulder_cm=front_shoulder_cm,
        back_shoulder_cm=back_shoulder_cm,
        effective_shoulder_cm=effective_shoulder_cm,
        torso_length_cm=torso_length_cm,
        chest_width_cm=chest_w,
        chest_depth_cm=chest_d,
        v1_chest_cm=v1_chest,
        waist_width_cm=waist_w,
        waist_depth_cm=waist_d,
        v2_waist_cm=v2_waist,
        hip_width_cm=hip_w,
        hip_depth_cm=hip_d,
        v3_hip_cm=v3_hip,
        front_back_consistency_pct=front_back_consistency_pct,
        measurement_confidence=meas_conf,
        scanlines=scanlines,
        warnings=warnings,
    )
