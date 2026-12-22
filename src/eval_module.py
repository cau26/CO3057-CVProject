"""Evaluation metrics, ground-truth error calculation, and report-ready visualizer.

Provides:
  - Privacy-preserving anonymization (Gaussian blur on face region & ATM card interior)
  - 3-view diagnostic panel (skeleton, height box, ATM card quad, V1/V2/V3 scanlines)
  - Garment segmentation diagnostic panel (original, raw mask, clean mask + anchors)
  - Fit Transparency overlay with body measurements, XS..XL verdicts, and Confidence %
  - Auto-Stretch vs. True-Scale side-by-side panel
  - Structured JSON metrics export (latency ms/stage, FPS, Seam Energy, MAE vs ground truth)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .contracts import (
    BodyMeasurements,
    CalibrationResult,
    CardDetection,
    FitAssessment,
    FitVerdict,
    GarmentSegResult,
    PipelineResult,
    PoseResult,
    SilhouetteResult,
    ViewName,
    WarpResult,
)
from .pose_module import (
    COCO_SKELETON_EDGES,
    KP_L_EAR,
    KP_L_EYE,
    KP_NOSE,
    KP_R_EAR,
    KP_R_EYE,
)

VERDICT_COLORS_BGR: Dict[FitVerdict, Tuple[int, int, int]] = {
    "Too Tight": (40, 40, 235),     # Red
    "Slim Fit": (0, 155, 255),      # Orange
    "Regular Fit": (50, 190, 60),   # Green
    "Oversized": (230, 140, 30),    # Blue
}


def anonymize_image(
    bgr: np.ndarray,
    pose: Optional[PoseResult] = None,
    card_det: Optional[CardDetection] = None,
    anonymize_face: bool = True,
    anonymize_card: bool = True,
    blur_ksize: int = 51,
) -> np.ndarray:
    """Apply strong Gaussian blur (CO3057 Chap 02) to face and ATM card interior."""
    out = bgr.copy()
    h, w = out.shape[:2]
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    k = max(15, k)

    if anonymize_face and pose is not None and pose.valid:
        kps = pose.keypoints
        face_pts = [
            kps[i, :2]
            for i in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR)
            if kps[i, 2] >= 0.25
        ]
        if face_pts:
            pts_arr = np.array(face_pts, dtype=np.float32)
            cx = int(round(float(np.mean(pts_arr[:, 0]))))
            cy = int(round(float(np.mean(pts_arr[:, 1]))))
            span = max(
                18.0,
                float(np.max(pts_arr[:, 0]) - np.min(pts_arr[:, 0])) * 1.15,
                0.28 * max(40.0, pose.shoulder_width_px),
            )
            rx = int(round(span * 0.72))
            ry = int(round(span * 0.90))
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            blurred = cv2.GaussianBlur(out, (k, k), 0)
            out = np.where(mask[:, :, None] > 0, blurred, out)

    if anonymize_card and card_det is not None:
        # Shrink polygon slightly so outer border stays visible while card digits are blurred
        center = np.mean(card_det.quad, axis=0, keepdims=True)
        inner_quad = center + 0.90 * (card_det.quad - center)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(inner_quad).astype(np.int32)], 255)
        blurred = cv2.GaussianBlur(out, (k, k), 0)
        out = np.where(mask[:, :, None] > 0, blurred, out)

    return out


def _draw_single_view_diagnostic(
    bgr: np.ndarray,
    view: ViewName,
    pose: PoseResult,
    sil: SilhouetteResult,
    calib: CalibrationResult,
    meas: BodyMeasurements,
    viz_cfg: Dict[str, Any],
) -> np.ndarray:
    card = calib.card_detection if view == "front" else None
    canvas = anonymize_image(
        bgr,
        pose=pose,
        card_det=card,
        anonymize_face=bool(viz_cfg.get("anonymize_face", True)),
        anonymize_card=bool(viz_cfg.get("anonymize_card", True)),
        blur_ksize=int(viz_cfg.get("blur_kernel_size", 51)),
    )

    # Silhouette semi-transparent tint + contour
    if sil.valid:
        tint = np.zeros_like(canvas)
        tint[:, :] = (200, 180, 40)
        m_bool = sil.clean_mask > 127
        canvas[m_bool] = cv2.addWeighted(canvas, 0.80, tint, 0.20, 0)[m_bool]
        contours, _ = cv2.findContours(
            sil.clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (220, 200, 40), 2)

    # Height bounding box
    bx1, _, bx2, _ = pose.bbox
    top_y = sil.top_y if (sil.valid and pose.is_full_body) else int(round(pose.head_top_y))
    bot_y = sil.bottom_y if (sil.valid and pose.is_full_body) else int(round(pose.foot_bottom_y))
    cv2.rectangle(canvas, (bx1, top_y), (bx2, bot_y), (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"H={meas.height_cm:.1f} cm",
        (bx1 + 4, max(22, top_y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Skeleton overlay
    if pose.valid:
        kps = pose.keypoints
        for i, j in COCO_SKELETON_EDGES:
            if kps[i, 2] >= 0.30 and kps[j, 2] >= 0.30:
                p1 = (int(round(kps[i, 0])), int(round(kps[i, 1])))
                p2 = (int(round(kps[j, 0])), int(round(kps[j, 1])))
                cv2.line(canvas, p1, p2, (255, 160, 0), 2, cv2.LINE_AA)
        for i in range(len(kps)):
            if kps[i, 2] >= 0.30:
                p = (int(round(kps[i, 0])), int(round(kps[i, 1])))
                cv2.circle(canvas, p, 3, (0, 255, 255), -1, cv2.LINE_AA)

    # Measurement scanlines
    scan_colors = {
        "shoulder": (255, 100, 255),
        "chest": (0, 220, 255),
        "waist": (0, 255, 100),
        "hip": (80, 140, 255),
    }
    for name, span in meas.scanlines.get(view, {}).items():
        col = scan_colors.get(name, (255, 255, 255))
        cv2.line(canvas, (span.x_left, span.y), (span.x_right, span.y), col, 2, cv2.LINE_AA)
        cv2.circle(canvas, (span.x_left, span.y), 4, col, -1)
        cv2.circle(canvas, (span.x_right, span.y), 4, col, -1)
        label = f"{name[:2].upper()}:{span.width_cm:.1f}cm"
        cv2.putText(
            canvas,
            label,
            (span.x_right + 6, span.y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            col,
            1,
            cv2.LINE_AA,
        )

    # ATM Card polygon on Front
    if card is not None:
        pts = np.round(card.quad).astype(np.int32)
        cv2.polylines(canvas, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(canvas, tuple(pt), 4, (0, 200, 0), -1)
        tl = pts[0]
        cv2.putText(
            canvas,
            f"ID-1 AR={card.aspect_ratio:.2f}",
            (int(tl[0]), max(18, int(tl[1]) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # Top title banner
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (30, 30, 30), -1)
    scale_v = calib.cm_per_px_by_view[view]
    cv2.putText(
        canvas,
        f"{view.upper()} | {scale_v:.4f} cm/px | {sil.method_used}",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_multiview_diagnostics(
    views_bgr: Dict[ViewName, np.ndarray],
    poses: Dict[ViewName, PoseResult],
    silhouettes: Dict[ViewName, SilhouetteResult],
    calibration: CalibrationResult,
    measurements: BodyMeasurements,
    viz_cfg: Dict[str, Any],
) -> np.ndarray:
    """Create a 3-panel Front | Side | Back diagnostic figure."""
    panels = [
        _draw_single_view_diagnostic(
            views_bgr[v], v, poses[v], silhouettes[v], calibration, measurements, viz_cfg
        )
        for v in ("front", "side", "back")
    ]
    target_h = min(p.shape[0] for p in panels)
    resized = []
    for p in panels:
        if p.shape[0] != target_h:
            ratio = target_h / float(p.shape[0])
            p = cv2.resize(
                p, (int(round(p.shape[1] * ratio)), target_h), interpolation=cv2.INTER_AREA
            )
        resized.append(p)
    return np.hstack(resized)


def render_garment_diagnostics(garment_seg: GarmentSegResult) -> np.ndarray:
    """Create a 3-panel garment segmentation figure: Original | Raw Mask | Clean + Anchors."""
    orig = garment_seg.bgr.copy()
    raw_vis = cv2.cvtColor(garment_seg.raw_mask, cv2.COLOR_GRAY2BGR)
    clean_vis = cv2.cvtColor(garment_seg.clean_mask, cv2.COLOR_GRAY2BGR)

    # Draw anchor points on clean mask
    for name, (ax, ay) in garment_seg.anchors.items():
        if name in ("collar", "chest_left", "chest_right", "left_hem", "right_hem"):
            pt = (int(round(ax)), int(round(ay)))
            cv2.circle(clean_vis, pt, 6, (0, 80, 255), -1)
            cv2.putText(
                clean_vis,
                name,
                (pt[0] + 6, pt[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    titles = ["Garment Input", f"Raw Mask ({garment_seg.method_used})", "Clean Mask + Anchors"]
    panels = []
    for img, title in zip((orig, raw_vis, clean_vis), titles):
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (30, 30, 30), -1)
        cv2.putText(
            img, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        panels.append(img)
    return np.hstack(panels)


def render_fit_overlay(
    result: PipelineResult,
    viz_cfg: Dict[str, Any],
) -> np.ndarray:
    """Render Fit Transparency overlay + side summary card with measurements & XS..XL verdicts."""
    base = anonymize_image(
        result.blend.composite_bgr,
        pose=result.poses["front"],
        card_det=result.calibration.card_detection,
        anonymize_face=bool(viz_cfg.get("anonymize_face", True)),
        anonymize_card=bool(viz_cfg.get("anonymize_card", True)),
        blur_ksize=int(viz_cfg.get("blur_kernel_size", 51)),
    )

    verdict_col = VERDICT_COLORS_BGR[result.fit.selected_eval.verdict]
    # Draw garment contour in verdict color
    contours, _ = cv2.findContours(
        result.warp.warped_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(base, contours, -1, verdict_col, 2, cv2.LINE_AA)

    # Highlight body chest/waist reference lines vs warped garment so tight/loose areas stand out
    for zone_key, scan_key in (("chest", "chest"), ("waist", "waist")):
        span = result.measurements.scanlines.get("front", {}).get(scan_key)
        z_eval = result.fit.selected_eval.zones.get(zone_key)
        if span is not None and z_eval is not None:
            zc = VERDICT_COLORS_BGR[z_eval.status]
            cv2.line(base, (span.x_left, span.y), (span.x_right, span.y), zc, 2, cv2.LINE_AA)

    # Build side dashboard panel
    h = base.shape[0]
    panel_w = 435
    panel = np.full((h, panel_w, 3), (26, 28, 34), dtype=np.uint8)

    y = 32
    def put(text: str, color=(235, 235, 235), scale: float = 0.52, thick: int = 1, dy: int = 24) -> None:
        nonlocal y
        if y < h - 10:
            cv2.putText(panel, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
            y += dy

    put("SIZE-AWARE FIT REPORT", (0, 220, 255), 0.65, 2, 30)
    put(
        f"Mode: {result.warp.scale_mode} | {result.calibration.method_used}",
        (180, 190, 200),
        0.46,
        1,
        24,
    )
    put("-" * 40, (90, 95, 105), 0.45, 1, 20)

    m = result.measurements
    put("BODY MEASUREMENTS (3-VIEW):", (255, 210, 100), 0.52, 1, 24)
    put(f"  Height:        {m.height_cm:5.1f} cm")
    put(f"  Shoulder (F/B):{m.front_shoulder_cm:4.1f} / {m.back_shoulder_cm:4.1f} cm")
    put(f"  V1 Chest:      {m.v1_chest_cm:5.1f} cm  (W={m.chest_width_cm:.1f}, D={m.chest_depth_cm:.1f})")
    put(f"  V2 Waist:      {m.v2_waist_cm:5.1f} cm  (W={m.waist_width_cm:.1f}, D={m.waist_depth_cm:.1f})")
    put(f"  V3 Hip:        {m.v3_hip_cm:5.1f} cm  (W={m.hip_width_cm:.1f}, D={m.hip_depth_cm:.1f})")
    put(f"  Torso Length:  {m.torso_length_cm:5.1f} cm", dy=28)

    put("-" * 40, (90, 95, 105), 0.45, 1, 20)
    put(
        f"RECOMMENDED: SIZE {result.fit.recommended_size}",
        (60, 235, 90),
        0.64,
        2,
        28,
    )
    put(
        f"Confidence: {result.fit.confidence_pct:.1f}%",
        (160, 240, 255),
        0.55,
        1,
        26,
    )
    put(
        f"Previewing: {result.fit.selected_size} -> {result.fit.selected_eval.verdict}",
        verdict_col,
        0.55,
        2,
        26,
    )

    put("ALL SIZES (XS - XL):", (255, 210, 100), 0.50, 1, 22)
    for s_label, sc in result.fit.all_sizes.items():
        marker = "*" if s_label == result.fit.recommended_size else " "
        put(
            f"{marker} {s_label:2s}: {sc.verdict:11s} (pen={sc.penalty:.2f})",
            VERDICT_COLORS_BGR[sc.verdict],
            0.47,
            1,
            21,
        )

    y += 8
    put("-" * 40, (90, 95, 105), 0.45, 1, 20)
    put(f"Latency: {result.total_ms:.1f} ms (~{result.estimated_fps:.1f} FPS)", (190, 200, 210), 0.47, 1, 22)
    put(f"Seam Energy: {result.blend.seam_energy:.2f}", (190, 200, 210), 0.47, 1, 22)

    return np.hstack([base, panel])


def render_comparison_panel(
    auto_stretch_bgr: np.ndarray,
    true_scale_bgr: np.ndarray,
    pose_front: PoseResult,
    card_det: Optional[CardDetection],
    size_label: str,
    verdict: FitVerdict,
    viz_cfg: Dict[str, Any],
) -> np.ndarray:
    """Place Auto-Stretch (baseline) side-by-side with True-Scale (proposed)."""
    left = anonymize_image(
        auto_stretch_bgr,
        pose=pose_front,
        card_det=card_det,
        anonymize_face=bool(viz_cfg.get("anonymize_face", True)),
        anonymize_card=bool(viz_cfg.get("anonymize_card", True)),
        blur_ksize=int(viz_cfg.get("blur_kernel_size", 51)),
    )
    right = anonymize_image(
        true_scale_bgr,
        pose=pose_front,
        card_det=card_det,
        anonymize_face=bool(viz_cfg.get("anonymize_face", True)),
        anonymize_card=bool(viz_cfg.get("anonymize_card", True)),
        blur_ksize=int(viz_cfg.get("blur_kernel_size", 51)),
    )

    for img, title, col in (
        (left, f"Auto-Stretch Baseline (Size {size_label})", (100, 200, 255)),
        (right, f"True-Scale Proposed (Size {size_label}: {verdict})", VERDICT_COLORS_BGR[verdict]),
    ):
        cv2.rectangle(img, (0, 0), (img.shape[1], 32), (25, 25, 25), -1)
        cv2.putText(
            img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA
        )
    return np.hstack([left, right])


def compute_ground_truth_errors(
    measurements: BodyMeasurements,
    ground_truth_cm: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Compute MAE (cm) and relative percentage error against tape-measure ground truth."""
    pred_map = {
        "height_cm": measurements.height_cm,
        "shoulder_cm": measurements.effective_shoulder_cm,
        "back_shoulder_cm": measurements.back_shoulder_cm,
        "v1_chest_cm": measurements.v1_chest_cm,
        "v2_waist_cm": measurements.v2_waist_cm,
        "v3_hip_cm": measurements.v3_hip_cm,
        "torso_length_cm": measurements.torso_length_cm,
    }
    report: Dict[str, Dict[str, float]] = {}
    abs_errs: List[float] = []
    rel_errs: List[float] = []

    for key, gt_val in ground_truth_cm.items():
        if key in pred_map and gt_val > 0:
            pred_val = pred_map[key]
            ae = abs(pred_val - float(gt_val))
            re = ae / float(gt_val) * 100.0
            report[key] = {
                "gt_cm": round(float(gt_val), 2),
                "pred_cm": round(float(pred_val), 2),
                "abs_err_cm": round(ae, 2),
                "rel_err_pct": round(re, 2),
            }
            abs_errs.append(ae)
            rel_errs.append(re)

    if abs_errs:
        report["overall"] = {
            "mae_cm": round(float(np.mean(abs_errs)), 2),
            "mean_rel_err_pct": round(float(np.mean(rel_errs)), 2),
        }
    return report


def export_metrics_json(
    result: PipelineResult,
    out_path: str | Path,
    ground_truth_cm: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Serialize quantitative pipeline results to JSON for reproducible reporting."""
    payload: Dict[str, Any] = {
        "calibration": {
            "method_used": result.calibration.method_used,
            "cm_per_px_by_view": {
                k: round(v, 5) for k, v in result.calibration.cm_per_px_by_view.items()
            },
            "estimated_height_cm": round(result.calibration.estimated_height_cm, 2),
            "card_aspect_ratio": (
                round(result.calibration.card_detection.aspect_ratio, 4)
                if result.calibration.card_detection is not None
                else None
            ),
            "discrepancy_pct": (
                round(result.calibration.discrepancy_pct, 2)
                if result.calibration.discrepancy_pct is not None
                else None
            ),
            "confidence": round(result.calibration.confidence, 3),
            "warnings": result.calibration.warnings,
        },
        "measurements_cm": {
            "height_cm": round(result.measurements.height_cm, 2),
            "front_shoulder_cm": round(result.measurements.front_shoulder_cm, 2),
            "back_shoulder_cm": round(result.measurements.back_shoulder_cm, 2),
            "effective_shoulder_cm": round(result.measurements.effective_shoulder_cm, 2),
            "torso_length_cm": round(result.measurements.torso_length_cm, 2),
            "chest_width_cm": round(result.measurements.chest_width_cm, 2),
            "chest_depth_cm": round(result.measurements.chest_depth_cm, 2),
            "v1_chest_cm": round(result.measurements.v1_chest_cm, 2),
            "waist_width_cm": round(result.measurements.waist_width_cm, 2),
            "waist_depth_cm": round(result.measurements.waist_depth_cm, 2),
            "v2_waist_cm": round(result.measurements.v2_waist_cm, 2),
            "hip_width_cm": round(result.measurements.hip_width_cm, 2),
            "hip_depth_cm": round(result.measurements.hip_depth_cm, 2),
            "v3_hip_cm": round(result.measurements.v3_hip_cm, 2),
            "front_back_consistency_pct": round(
                result.measurements.front_back_consistency_pct, 2
            ),
            "measurement_confidence": round(
                result.measurements.measurement_confidence, 3
            ),
            "warnings": result.measurements.warnings,
        },
        "fit": {
            "selected_size": result.fit.selected_size,
            "recommended_size": result.fit.recommended_size,
            "selected_verdict": result.fit.selected_eval.verdict,
            "confidence_pct": result.fit.confidence_pct,
            "confidence_breakdown": result.fit.confidence_breakdown,
            "all_sizes": {
                s: {
                    "verdict": sc.verdict,
                    "penalty": round(sc.penalty, 4),
                    "has_tight_zone": sc.has_tight_zone,
                    "note": sc.note,
                }
                for s, sc in result.fit.all_sizes.items()
            },
        },
        "rendering": {
            "scale_mode": result.warp.scale_mode,
            "warp_method": result.warp.warp_method,
            "alignment_error_px": round(result.warp.alignment_error_px, 4),
            "blend_method": result.blend.method,
            "seam_energy": round(result.blend.seam_energy, 3),
        },
        "performance": {
            "stage_timings_ms": {
                k: round(v, 2) for k, v in result.stage_timings_ms.items()
            },
            "total_ms": round(result.total_ms, 2),
            "estimated_fps": round(result.estimated_fps, 2),
        },
    }

    if ground_truth_cm:
        payload["ground_truth_errors"] = compute_ground_truth_errors(
            result.measurements, ground_truth_cm
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload
