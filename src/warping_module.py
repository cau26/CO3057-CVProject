"""Garment geometric warping module (CO3057 Chap 04).

Supports two sizing modes:
  - "true_scale": Preserves physical garment dimensions (cm -> px via calibrated
    scale), so undersized shirts visibly render narrow/short and oversized shirts
    hang wide/long.
  - "auto_stretch": Conventional VTON baseline that stretches the garment to
    fit the subject's torso width/height regardless of physical size.

Supported geometric warping algorithms:
  - "affine": Inverse Affine Warping (3 anchor correspondences, 6 DoF).
  - "homography": Projective 3x3 Homography (4 torso correspondences, 8 DoF).
  - "delaunay": Delaunay Triangulation + Piecewise Affine Mesh Warping
    (non-rigid local torso/sleeve alignment).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from scipy.spatial import Delaunay

from .contracts import (
    BodyMeasurements,
    CalibrationResult,
    GarmentSegResult,
    GarmentSpec,
    PoseResult,
    ScaleMode,
    WarpMethod,
    WarpResult,
)


def _rotate_offset(dx: float, dy: float, angle_rad: float) -> Tuple[float, float]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return dx * c - dy * s, dx * s + dy * c


def _to_dst(
    dx: float, dy: float, origin: Tuple[float, float], angle_rad: float
) -> Tuple[float, float]:
    rx, ry = _rotate_offset(dx, dy, angle_rad)
    return origin[0] + rx, origin[1] + ry


def _signed_tri_area(tri_pts: np.ndarray) -> float:
    a, b, c = tri_pts[0], tri_pts[1], tri_pts[2]
    return float(
        0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    )


def compute_target_anchors(
    pose_front: PoseResult,
    calibration: CalibrationResult,
    measurements: BodyMeasurements,
    garment_seg: GarmentSegResult,
    garment_spec: GarmentSpec,
    scale_mode: ScaleMode,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute 3-point source and destination anchor correspondences for Affine warping."""
    cm_per_px = calibration.cm_per_px_by_view["front"]
    sh_mid = pose_front.shoulder_mid
    angle_rad = math.radians(pose_front.shoulder_angle_deg)

    # Garment flat torso width is half the chest circumference (flat-lay front panel)
    if scale_mode == "true_scale":
        garment_flat_w_cm = garment_spec.chest_cm * 0.5
        target_chest_px = garment_flat_w_cm / cm_per_px
        target_length_px = garment_spec.length_cm / cm_per_px
    elif scale_mode == "auto_stretch":
        # Conventional VTON stretches garment width/height directly to user's torso
        body_chest_px = measurements.chest_width_cm / cm_per_px
        target_chest_px = body_chest_px * 1.14
        target_length_px = pose_front.torso_height_px * 1.24
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    # Vertical anchor placement: collar sits naturally at base of neck above shoulder line
    top_offset_px = -0.14 * target_length_px
    anchor_y_chest = top_offset_px + 0.36 * target_length_px
    anchor_y_hem = top_offset_px + 0.97 * target_length_px

    # Source 3-point triangle on garment: (chest_left, chest_right, hem_center)
    a = garment_seg.anchors
    src_pts = np.array(
        [
            a["chest_left"],
            a["chest_right"],
            a["hem_center"],
        ],
        dtype=np.float32,
    )

    # Destination 3-point triangle aligned to front torso centerline & shoulder tilt
    half_w = 0.5 * target_chest_px
    off_cl = _rotate_offset(-half_w, anchor_y_chest, angle_rad)
    off_cr = _rotate_offset(+half_w, anchor_y_chest, angle_rad)
    off_hm = _rotate_offset(0.0, anchor_y_hem, angle_rad)

    dst_pts = np.array(
        [
            (sh_mid[0] + off_cl[0], sh_mid[1] + off_cl[1]),
            (sh_mid[0] + off_cr[0], sh_mid[1] + off_cr[1]),
            (sh_mid[0] + off_hm[0], sh_mid[1] + off_hm[1]),
        ],
        dtype=np.float32,
    )

    return src_pts, dst_pts, float(target_chest_px), float(target_length_px)


def _compute_homography_anchors(
    pose_front: PoseResult,
    calibration: CalibrationResult,
    measurements: BodyMeasurements,
    garment_seg: GarmentSegResult,
    garment_spec: GarmentSpec,
    scale_mode: ScaleMode,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute 4-point torso quad correspondences for Projective Homography warping."""
    cm_per_px = calibration.cm_per_px_by_view["front"]
    sh_mid = pose_front.shoulder_mid
    angle_rad = math.radians(pose_front.shoulder_angle_deg)

    if scale_mode == "true_scale":
        target_chest_px = (garment_spec.chest_cm * 0.5) / cm_per_px
        target_hem_px = (garment_spec.waist_cm * 0.5) / cm_per_px
        target_length_px = garment_spec.length_cm / cm_per_px
    elif scale_mode == "auto_stretch":
        target_chest_px = (measurements.chest_width_cm / cm_per_px) * 1.14
        hem_cm = max(measurements.waist_width_cm, measurements.hip_width_cm * 0.92)
        target_hem_px = (hem_cm / cm_per_px) * 1.12
        target_length_px = pose_front.torso_height_px * 1.24
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    a = garment_seg.anchors
    y_min = float(garment_seg.bbox[1])
    garment_len_px = max(1.0, float(garment_seg.garment_length_px))

    sh_y = float(a["left_shoulder"][1])
    ch_y = float(a["chest_left"][1])
    hm_y = float(a["left_hem"][1])

    sh_ratio = float(np.clip((sh_y - y_min) / garment_len_px, 0.05, 0.30))
    ch_ratio = float(np.clip((ch_y - y_min) / garment_len_px, sh_ratio + 0.05, 0.70))
    hm_ratio = float(np.clip((hm_y - y_min) / garment_len_px, ch_ratio + 0.15, 1.0))

    top_offset_px = -sh_ratio * target_length_px
    anchor_y_chest = top_offset_px + ch_ratio * target_length_px
    anchor_y_hem = top_offset_px + hm_ratio * target_length_px

    # Clockwise 4-point torso quad: [chest_left, chest_right, right_hem, left_hem]
    src_pts = np.array(
        [
            a["chest_left"],
            a["chest_right"],
            a["right_hem"],
            a["left_hem"],
        ],
        dtype=np.float32,
    )

    half_ch = 0.5 * target_chest_px
    half_hm = 0.5 * target_hem_px
    dst_pts = np.array(
        [
            _to_dst(-half_ch, anchor_y_chest, sh_mid, angle_rad),
            _to_dst(+half_ch, anchor_y_chest, sh_mid, angle_rad),
            _to_dst(+half_hm, anchor_y_hem, sh_mid, angle_rad),
            _to_dst(-half_hm, anchor_y_hem, sh_mid, angle_rad),
        ],
        dtype=np.float32,
    )

    return src_pts, dst_pts, float(target_chest_px), float(target_length_px)


def _compute_delaunay_anchors(
    pose_front: PoseResult,
    calibration: CalibrationResult,
    measurements: BodyMeasurements,
    garment_seg: GarmentSegResult,
    garment_spec: GarmentSpec,
    scale_mode: ScaleMode,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Build 14-point non-collinear control mesh spanning torso, sleeves, collar, and bbox."""
    cm_per_px = calibration.cm_per_px_by_view["front"]
    sh_mid = pose_front.shoulder_mid
    angle_rad = math.radians(pose_front.shoulder_angle_deg)

    if scale_mode == "true_scale":
        target_shoulder_px = garment_spec.shoulder_cm / cm_per_px
        target_chest_px = (garment_spec.chest_cm * 0.5) / cm_per_px
        target_waist_px = (garment_spec.waist_cm * 0.5) / cm_per_px
        target_hem_px = (garment_spec.waist_cm * 0.5) / cm_per_px
        target_length_px = garment_spec.length_cm / cm_per_px
    elif scale_mode == "auto_stretch":
        target_chest_px = (measurements.chest_width_cm / cm_per_px) * 1.14
        raw_sh_px = (measurements.effective_shoulder_cm / cm_per_px) * 1.04
        raw_wa_px = (measurements.waist_width_cm / cm_per_px) * 1.10
        hem_cm = max(measurements.waist_width_cm, measurements.hip_width_cm * 0.92)
        raw_hm_px = (hem_cm / cm_per_px) * 1.12

        # Keep local contour modulation physically well-conditioned against noisy masks
        target_shoulder_px = float(
            np.clip(raw_sh_px, 0.70 * target_chest_px, 1.35 * target_chest_px)
        )
        target_waist_px = float(
            np.clip(raw_wa_px, 0.65 * target_chest_px, 1.35 * target_chest_px)
        )
        target_hem_px = float(
            np.clip(raw_hm_px, 0.70 * target_chest_px, 1.40 * target_chest_px)
        )
        target_length_px = pose_front.torso_height_px * 1.24
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    a = garment_seg.anchors
    src_h, src_w = garment_seg.bgr.shape[:2]
    x_min, y_min, bw, bh = garment_seg.bbox
    x_max = x_min + bw - 1
    y_max = y_min + bh - 1
    garment_len_px = max(1.0, float(y_max - y_min))

    # Pad bounding box corners slightly so the convex hull encloses 100% of sleeves & hem
    bx0 = max(0.0, float(x_min) - 2.0)
    bx1 = min(float(src_w - 1), float(x_max) + 2.0)
    by0 = max(0.0, float(y_min) - 2.0)
    by1 = min(float(src_h - 1), float(y_max) + 2.0)

    cx, collar_y = float(a["collar"][0]), float(a["collar"][1])
    sh_xl, sh_y = float(a["outer_left_shoulder"][0]), float(a["outer_left_shoulder"][1])
    sh_xr = float(a["outer_right_shoulder"][0])
    ch_xl, ch_y = float(a["chest_left"][0]), float(a["chest_left"][1])
    ch_xr = float(a["chest_right"][0])
    hm_xl, hm_y = float(a["left_hem"][0]), float(a["left_hem"][1])
    hm_xr = float(a["right_hem"][0])
    hm_cx = float(a["hem_center"][0])

    # Enforce strict vertical ordering for degenerate/tiny masks
    if sh_y - by0 >= 4.0:
        collar_y = min(collar_y, sh_y - 2.0)
    ch_y = max(ch_y, sh_y + 2.0)
    hm_y = max(hm_y, ch_y + 4.0)

    # Interpolated waist control points between chest and hem along torso edges
    wa_frac = 0.55
    wa_y = ch_y + wa_frac * (hm_y - ch_y)
    wa_xl = ch_xl + wa_frac * (hm_xl - ch_xl)
    wa_xr = ch_xr + wa_frac * (hm_xr - ch_xr)

    src_pts = np.array(
        [
            (bx0, by0),        # 0: bbox top-left (left sleeve upper envelope)
            (bx1, by0),        # 1: bbox top-right (right sleeve upper envelope)
            (bx1, by1),        # 2: bbox bottom-right
            (bx0, by1),        # 3: bbox bottom-left
            (cx, collar_y),    # 4: collar center
            (sh_xl, sh_y),     # 5: outer left shoulder
            (sh_xr, sh_y),     # 6: outer right shoulder
            (ch_xl, ch_y),     # 7: chest left
            (ch_xr, ch_y),     # 8: chest right
            (wa_xl, wa_y),     # 9: waist left
            (wa_xr, wa_y),     # 10: waist right
            (hm_xl, hm_y),     # 11: left hem
            (hm_xr, hm_y),     # 12: right hem
            (hm_cx, hm_y),     # 13: hem center
        ],
        dtype=np.float32,
    )

    sh_ratio = float(np.clip((sh_y - y_min) / garment_len_px, 0.05, 0.30))
    top_offset_px = -sh_ratio * target_length_px

    def _dst_y(sy: float) -> float:
        return top_offset_px + ((sy - y_min) / garment_len_px) * target_length_px

    dx_sh_l, dx_sh_r = -0.5 * target_shoulder_px, +0.5 * target_shoulder_px
    dx_ch_l, dx_ch_r = -0.5 * target_chest_px, +0.5 * target_chest_px
    dx_wa_l, dx_wa_r = -0.5 * target_waist_px, +0.5 * target_waist_px
    dx_hm_l, dx_hm_r = -0.5 * target_hem_px, +0.5 * target_hem_px

    # Scale sleeve/outer bbox walls proportionally around shoulder & torso anchors
    # while guaranteeing strict enclosure of all interior mesh vertices (zero folding)
    base_scale_x = target_chest_px / max(10.0, ch_xr - ch_xl)
    sh_scale_x = target_shoulder_px / max(10.0, sh_xr - sh_xl)
    sleeve_scale_x = 0.5 * (base_scale_x + sh_scale_x)

    dx_left_wall = min(
        dx_sh_l + (bx0 - sh_xl) * sleeve_scale_x,
        dx_ch_l + (bx0 - ch_xl) * base_scale_x,
        dx_hm_l + (bx0 - hm_xl) * base_scale_x,
        dx_sh_l - 2.0,
        dx_ch_l - 2.0,
        dx_wa_l - 2.0,
        dx_hm_l - 2.0,
    )
    dx_right_wall = max(
        dx_sh_r + (bx1 - sh_xr) * sleeve_scale_x,
        dx_ch_r + (bx1 - ch_xr) * base_scale_x,
        dx_hm_r + (bx1 - hm_xr) * base_scale_x,
        dx_sh_r + 2.0,
        dx_ch_r + 2.0,
        dx_wa_r + 2.0,
        dx_hm_r + 2.0,
    )

    local_dst = [
        (dx_left_wall, _dst_y(by0)),
        (dx_right_wall, _dst_y(by0)),
        (dx_right_wall, _dst_y(by1)),
        (dx_left_wall, _dst_y(by1)),
        (0.0, _dst_y(collar_y)),
        (dx_sh_l, _dst_y(sh_y)),
        (dx_sh_r, _dst_y(sh_y)),
        (dx_ch_l, _dst_y(ch_y)),
        (dx_ch_r, _dst_y(ch_y)),
        (dx_wa_l, _dst_y(wa_y)),
        (dx_wa_r, _dst_y(wa_y)),
        (dx_hm_l, _dst_y(hm_y)),
        (dx_hm_r, _dst_y(hm_y)),
        (0.0, _dst_y(hm_y)),
    ]
    dst_pts = np.array(
        [_to_dst(dx, dy, sh_mid, angle_rad) for dx, dy in local_dst],
        dtype=np.float32,
    )

    return src_pts, dst_pts, float(target_chest_px), float(target_length_px)


def _warp_affine(
    garment_seg: GarmentSegResult,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_w: int,
    out_h: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply 3-point inverse affine warp and compute anchor alignment error."""
    mat = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])
    warped_bgr = cv2.warpAffine(
        garment_seg.bgr,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        garment_seg.clean_mask,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_mask = (warped_mask > 127).astype(np.uint8) * 255

    ones = np.ones((len(src_pts), 1), dtype=np.float32)
    projected = (np.hstack([src_pts, ones]) @ mat.T).astype(np.float32)
    align_err = float(np.mean(np.linalg.norm(projected - dst_pts, axis=1)))
    return warped_bgr, warped_mask, align_err


def _warp_homography(
    garment_seg: GarmentSegResult,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_w: int,
    out_h: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply 4-point projective homography warp (CO3057 Chap 04)."""
    homography = cv2.getPerspectiveTransform(src_pts[:4], dst_pts[:4])
    warped_bgr = cv2.warpPerspective(
        garment_seg.bgr,
        homography,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpPerspective(
        garment_seg.clean_mask,
        homography,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_mask = (warped_mask > 127).astype(np.uint8) * 255

    # Exact projective reprojection: [x', y', w']^T = H [x, y, 1]^T, divide by w'
    ones = np.ones((len(src_pts), 1), dtype=np.float64)
    src_h = np.hstack([src_pts.astype(np.float64), ones])
    proj_h = src_h @ homography.T
    w_coord = np.where(np.abs(proj_h[:, 2:3]) > 1e-12, proj_h[:, 2:3], 1e-12)
    projected = (proj_h[:, :2] / w_coord).astype(np.float32)
    align_err = float(np.mean(np.linalg.norm(projected - dst_pts, axis=1)))
    return warped_bgr, warped_mask, align_err


def _warp_delaunay(
    garment_seg: GarmentSegResult,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_w: int,
    out_h: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply Delaunay triangulation + piecewise affine mesh warping (CO3057 Chap 04)."""
    src_h, src_w = garment_seg.bgr.shape[:2]
    tri = Delaunay(src_pts)

    warped_bgr = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    warped_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    filled_exact = np.zeros((out_h, out_w), dtype=bool)
    crack_kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    n_verts = len(src_pts)
    vert_err_sum = np.zeros(n_verts, dtype=np.float64)
    vert_err_cnt = np.zeros(n_verts, dtype=np.int32)
    ones3 = np.ones((3, 1), dtype=np.float32)

    for simplex in tri.simplices:
        t_src = src_pts[simplex].astype(np.float32)
        t_dst = dst_pts[simplex].astype(np.float32)

        src_area = abs(_signed_tri_area(t_src))
        dst_area = abs(_signed_tri_area(t_dst))
        if src_area < 1e-3 or dst_area < 1e-3:
            continue

        # Measure piecewise affine vertex alignment error on this triangle
        mat_global = cv2.getAffineTransform(t_src, t_dst)
        proj_global = (np.hstack([t_src, ones3]) @ mat_global.T).astype(np.float32)
        for local_k, v_idx in enumerate(simplex):
            err = float(np.linalg.norm(proj_global[local_k] - dst_pts[v_idx]))
            vert_err_sum[v_idx] += err
            vert_err_cnt[v_idx] += 1

        # Tight padded source & destination bounding boxes for fast local ROI warping
        sx1 = max(0, int(math.floor(float(np.min(t_src[:, 0])))) - 1)
        sy1 = max(0, int(math.floor(float(np.min(t_src[:, 1])))) - 1)
        sx2 = min(src_w, int(math.ceil(float(np.max(t_src[:, 0])))) + 2)
        sy2 = min(src_h, int(math.ceil(float(np.max(t_src[:, 1])))) + 2)
        if sx2 <= sx1 or sy2 <= sy1:
            continue

        dx1 = max(0, int(math.floor(float(np.min(t_dst[:, 0])))) - 1)
        dy1 = max(0, int(math.floor(float(np.min(t_dst[:, 1])))) - 1)
        dx2 = min(out_w, int(math.ceil(float(np.max(t_dst[:, 0])))) + 2)
        dy2 = min(out_h, int(math.ceil(float(np.max(t_dst[:, 1])))) + 2)
        if dx2 <= dx1 or dy2 <= dy1:
            continue

        dw, dh = dx2 - dx1, dy2 - dy1
        t_src_local = (t_src - np.array([sx1, sy1], dtype=np.float32)).astype(np.float32)
        t_dst_local = (t_dst - np.array([dx1, dy1], dtype=np.float32)).astype(np.float32)
        mat_local = cv2.getAffineTransform(t_src_local, t_dst_local)

        src_bgr_crop = garment_seg.bgr[sy1:sy2, sx1:sx2]
        src_mask_crop = garment_seg.clean_mask[sy1:sy2, sx1:sx2]

        bgr_patch = cv2.warpAffine(
            src_bgr_crop,
            mat_local,
            (dw, dh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask_patch = cv2.warpAffine(
            src_mask_crop,
            mat_local,
            (dw, dh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # Fill exact triangle interior + 1px crack-sealing fringe only on unfilled pixels
        tri_poly = np.round(t_dst_local).astype(np.int32)
        tri_mask = np.zeros((dh, dw), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, tri_poly, 255)
        dilated_tri = cv2.dilate(tri_mask, crack_kernel, iterations=1)

        exact_sel = tri_mask > 0
        roi_filled = filled_exact[dy1:dy2, dx1:dx2]
        fringe_sel = (dilated_tri > 0) & (~exact_sel) & (~roi_filled)
        write_sel = exact_sel | fringe_sel

        roi_bgr = warped_bgr[dy1:dy2, dx1:dx2]
        roi_mask = warped_mask[dy1:dy2, dx1:dx2]
        roi_bgr[write_sel] = bgr_patch[write_sel]
        roi_mask[write_sel] = mask_patch[write_sel]
        roi_filled |= exact_sel

    warped_mask = (warped_mask > 127).astype(np.uint8) * 255
    valid_verts = vert_err_cnt > 0
    if np.any(valid_verts):
        align_err = float(np.mean(vert_err_sum[valid_verts] / vert_err_cnt[valid_verts]))
    else:
        align_err = 0.0
    return warped_bgr, warped_mask, align_err


def warp_garment(
    person_front_bgr: np.ndarray,
    pose_front: PoseResult,
    calibration: CalibrationResult,
    measurements: BodyMeasurements,
    garment_seg: GarmentSegResult,
    garment_spec: GarmentSpec,
    warp_cfg: Dict[str, Any],
    scale_mode_override: ScaleMode | None = None,
    method_override: WarpMethod | None = None,
) -> WarpResult:
    """Warp flat-lay garment onto the Front person coordinate space."""
    scale_mode: ScaleMode = scale_mode_override or warp_cfg.get("scale_mode", "true_scale")
    method: WarpMethod = method_override or warp_cfg.get("method", "affine")

    out_h, out_w = person_front_bgr.shape[:2]

    if method == "affine":
        src_pts, dst_pts, target_w_px, target_len_px = compute_target_anchors(
            pose_front=pose_front,
            calibration=calibration,
            measurements=measurements,
            garment_seg=garment_seg,
            garment_spec=garment_spec,
            scale_mode=scale_mode,
        )
        warped_bgr, warped_mask, align_err = _warp_affine(
            garment_seg=garment_seg,
            src_pts=src_pts,
            dst_pts=dst_pts,
            out_w=out_w,
            out_h=out_h,
        )
    elif method == "homography":
        src_pts, dst_pts, target_w_px, target_len_px = _compute_homography_anchors(
            pose_front=pose_front,
            calibration=calibration,
            measurements=measurements,
            garment_seg=garment_seg,
            garment_spec=garment_spec,
            scale_mode=scale_mode,
        )
        warped_bgr, warped_mask, align_err = _warp_homography(
            garment_seg=garment_seg,
            src_pts=src_pts,
            dst_pts=dst_pts,
            out_w=out_w,
            out_h=out_h,
        )
    elif method == "delaunay":
        src_pts, dst_pts, target_w_px, target_len_px = _compute_delaunay_anchors(
            pose_front=pose_front,
            calibration=calibration,
            measurements=measurements,
            garment_seg=garment_seg,
            garment_spec=garment_spec,
            scale_mode=scale_mode,
        )
        warped_bgr, warped_mask, align_err = _warp_delaunay(
            garment_seg=garment_seg,
            src_pts=src_pts,
            dst_pts=dst_pts,
            out_w=out_w,
            out_h=out_h,
        )
    else:
        raise ValueError(f"Unknown warp method: {method}")

    return WarpResult(
        warped_bgr=warped_bgr,
        warped_mask=warped_mask,
        scale_mode=scale_mode,
        warp_method=method,
        src_points=src_pts,
        dst_points=dst_pts,
        target_width_px=target_w_px,
        target_length_px=target_len_px,
        alignment_error_px=align_err,
    )
