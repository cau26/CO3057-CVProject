"""Batch Phase 2 Evaluation & Report Figure Generator for CO3057 Size-Aware VTON.

Runs all 5 controlled experiments on the real private dataset (`data/user_private/`)
and flat-lay garments (`data/garments/`), exports reproducible JSON/CSV tables to
`outputs/phase2_experiments/`, and renders publication-ready, strictly anonymized
figures (>= 200 DPI) into `report/graphics/`.

Usage:
    python scripts/run_experiments.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blending_module import blend_garment
from src.calibration_module import detect_reference_card
from src.contracts import CalibrationResult, CardDetection, PipelineResult, PoseResult
from src.eval_module import (
    VERDICT_COLORS_BGR,
    anonymize_image,
    compute_ground_truth_errors,
    render_garment_diagnostics,
    render_multiview_diagnostics,
)
from src.fit_engine import evaluate_fit, get_garment_spec
from src.pipeline import SizeAwareTryOnPipeline, load_yaml_config
from src.pose_module import COCO_SKELETON_EDGES, KP_L_WRIST, KP_R_WRIST, PoseEstimator
from src.preprocessing import load_image_in_memory
from src.segmentation_module import segment_garment
from src.silhouette_module import SilhouetteSegmenter
from src.warping_module import warp_garment

CFG_PATH = REPO_ROOT / "configs" / "default.yaml"
CHARTS_PATH = REPO_ROOT / "configs" / "size_charts.json"
DATA_PRIVATE = REPO_ROOT / "data" / "user_private"
DATA_GARMENTS = REPO_ROOT / "data" / "garments"
OUT_EXP_DIR = REPO_ROOT / "outputs" / "phase2_experiments"
OUT_GRAPHICS_DIR = REPO_ROOT / "report" / "graphics"

GARMENT_ID = "tshirt_measured_real"
SHIRT_M_PATH = DATA_GARMENTS / "shirt_M_blue.jpg"
SHIRT_XL_PATH = DATA_GARMENTS / "shirt_XL_navy.jpg"

FIG_DPI = 220

# Global publication-grade matplotlib styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": FIG_DPI,
    }
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_ground_truth(folder_name: str) -> Dict[str, Any]:
    gt_path = DATA_PRIVATE / folder_name / "ground_truth.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        return json.load(f)


def folder_views(folder_name: str) -> Tuple[Path, Path, Path]:
    base = DATA_PRIVATE / folder_name
    return base / "front.jpg", base / "side.jpg", base / "back.jpg"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_mask_iou(mask_pred: np.ndarray, mask_ref: np.ndarray) -> float:
    p = mask_pred > 127
    r = mask_ref > 127
    inter = int(np.count_nonzero(p & r))
    union = int(np.count_nonzero(p | r))
    return float(inter / union) if union > 0 else 0.0


def strict_anonymize(
    bgr: np.ndarray,
    pose: Optional[PoseResult],
    card_det: Optional[CardDetection],
    blur_ksize: int = 55,
    extra_blur_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> np.ndarray:
    """Strictly anonymize face and ATM card interior (plus optional fallback card boxes)."""
    out = anonymize_image(
        bgr,
        pose=pose,
        card_det=card_det,
        anonymize_face=True,
        anonymize_card=True,
        blur_ksize=blur_ksize,
    )
    if extra_blur_boxes:
        h, w = out.shape[:2]
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        blurred = cv2.GaussianBlur(out, (k, k), 0)
        for x1, y1, x2, y2 in extra_blur_boxes:
            rx1 = max(0, min(w - 1, int(x1)))
            ry1 = max(0, min(h - 1, int(y1)))
            rx2 = max(rx1 + 1, min(w, int(x2)))
            ry2 = max(ry1 + 1, min(h, int(y2)))
            out[ry1:ry2, rx1:rx2] = blurred[ry1:ry2, rx1:rx2]
    return out


def blur_wrist_card_region(pose: Optional[PoseResult], img_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
    """Build safety blur boxes around detected wrists when a held card was not detected."""
    if pose is None or not pose.valid:
        return []
    h, w = img_shape[:2]
    kps = pose.keypoints
    r = max(28, int(round(0.24 * max(60.0, pose.shoulder_width_px))))
    boxes: List[Tuple[int, int, int, int]] = []
    for idx in (KP_L_WRIST, KP_R_WRIST):
        if kps[idx, 2] >= 0.25:
            wx, wy = float(kps[idx, 0]), float(kps[idx, 1])
            boxes.append(
                (
                    max(0, int(round(wx - r))),
                    max(0, int(round(wy - r))),
                    min(w, int(round(wx + r))),
                    min(h, int(round(wy + r))),
                )
            )
    return boxes


def crop_person_region(
    bgr: np.ndarray,
    pose: PoseResult,
    mode: str = "three_quarter",
    target_wh: Tuple[int, int] = (400, 560),
) -> np.ndarray:
    """Crop centered person region cleanly with consistent aspect ratio.

    mode:
      - 'three_quarter': head top down to upper/mid-thigh (ideal for shirt size fit comparison)
      - 'torso': neck/chin down to below hip hem (ideal for warp/blend zoom comparison)
      - 'full': full body with small margin
    """
    h, w = bgr.shape[:2]
    tw, th = target_wh
    target_ar = tw / float(th)

    cx = 0.5 * (pose.shoulder_mid[0] + pose.hip_mid[0])
    body_h = max(120.0, float(pose.body_height_px))
    torso_h = max(60.0, float(pose.torso_height_px))

    if mode == "torso":
        y1 = pose.shoulder_mid[1] - 0.38 * torso_h
        y2 = pose.hip_mid[1] + 0.52 * torso_h
    elif mode == "three_quarter":
        y1 = pose.head_top_y - 0.06 * body_h
        y2 = pose.hip_mid[1] + 0.26 * body_h
    else:  # full
        y1 = pose.head_top_y - 0.05 * body_h
        y2 = pose.foot_bottom_y + 0.04 * body_h

    crop_h = max(100.0, y2 - y1)
    crop_w = crop_h * target_ar
    x1 = cx - 0.5 * crop_w
    x2 = cx + 0.5 * crop_w

    # Shift inside frame bounds without changing aspect ratio if possible
    if x1 < 0:
        x2 -= x1
        x1 = 0.0
    if x2 > w:
        x1 -= x2 - w
        x2 = float(w)
    if y1 < 0:
        y2 -= y1
        y1 = 0.0
    if y2 > h:
        y1 -= y2 - h
        y2 = float(h)

    ix1 = max(0, int(round(x1)))
    iy1 = max(0, int(round(y1)))
    ix2 = min(w, int(round(x2)))
    iy2 = min(h, int(round(y2)))

    crop = bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        crop = bgr
    return cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)


def add_top_banner(
    img_bgr: np.ndarray,
    line1: str,
    line2: Optional[str] = None,
    accent_bgr: Tuple[int, int, int] = (230, 230, 230),
    banner_h: int = 56,
) -> np.ndarray:
    """Prepend a crisp dark header banner above an image panel with auto-fitted text."""
    h, w = img_bgr.shape[:2]
    bh = banner_h if line2 else max(38, banner_h - 14)
    banner = np.full((bh, w, 3), (24, 28, 36), dtype=np.uint8)
    # Subtle bottom accent bar
    cv2.rectangle(banner, (0, bh - 4), (w, bh), accent_bgr, -1)

    def _fit_scale(text: str, init_scale: float, thickness: int) -> float:
        max_w = max(40, w - 18)
        sc = init_scale
        while sc > 0.34:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, thickness)
            if tw <= max_w:
                return sc
            sc -= 0.02
        return sc

    if line2:
        sc1 = _fit_scale(line1, 0.54, 2)
        sc2 = _fit_scale(line2, 0.48, 1)
        cv2.putText(
            banner, line1, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, sc1, (250, 250, 250), 2, cv2.LINE_AA
        )
        cv2.putText(
            banner, line2, (9, 43), cv2.FONT_HERSHEY_SIMPLEX, sc2, accent_bgr, 1, cv2.LINE_AA
        )
    else:
        sc1 = _fit_scale(line1, 0.54, 2)
        cv2.putText(
            banner, line1, (9, 25), cv2.FONT_HERSHEY_SIMPLEX, sc1, accent_bgr, 2, cv2.LINE_AA
        )
    return np.vstack([banner, img_bgr])


def build_pipeline() -> SizeAwareTryOnPipeline:
    """Instantiate pipeline with explicit absolute YOLO model paths."""
    cfg = load_yaml_config(CFG_PATH)
    pose_cfg = dict(cfg["pose"])
    pose_cfg["model_name"] = str(REPO_ROOT / pose_cfg.get("model_name", "yolov8n-pose.pt"))
    sil_cfg = dict(cfg["silhouette"])
    sil_cfg["model_name"] = str(REPO_ROOT / sil_cfg.get("model_name", "yolov8n-seg.pt"))

    pose_est = PoseEstimator(pose_cfg)
    sil_seg = SilhouetteSegmenter(sil_cfg)
    return SizeAwareTryOnPipeline(
        config_path=CFG_PATH,
        size_charts_path=CHARTS_PATH,
        pose_estimator=pose_est,
        silhouette_segmenter=sil_seg,
    )


def summarize_run(res: PipelineResult, gt: Dict[str, Any]) -> Dict[str, Any]:
    """Extract compact, flat-friendly metrics dictionary for one pipeline execution."""
    errs = compute_ground_truth_errors(res.measurements, gt)
    m = res.measurements
    c = res.calibration
    return {
        "method_used": c.method_used,
        "card_detected": c.card_detection is not None,
        "card_aspect_ratio": round(c.card_detection.aspect_ratio, 4) if c.card_detection else None,
        "cm_per_px_front": round(c.cm_per_px_by_view["front"], 5),
        "discrepancy_pct": round(c.discrepancy_pct, 2) if c.discrepancy_pct is not None else None,
        "calib_confidence": round(c.confidence, 3),
        "height_cm": round(m.height_cm, 2),
        "shoulder_cm": round(m.effective_shoulder_cm, 2),
        "back_shoulder_cm": round(m.back_shoulder_cm, 2),
        "v1_chest_cm": round(m.v1_chest_cm, 2),
        "v2_waist_cm": round(m.v2_waist_cm, 2),
        "v3_hip_cm": round(m.v3_hip_cm, 2),
        "torso_length_cm": round(m.torso_length_cm, 2),
        "mae_cm": errs["overall"]["mae_cm"],
        "mean_rel_err_pct": errs["overall"]["mean_rel_err_pct"],
        "per_metric_errors": errs,
        "recommended_size": res.fit.recommended_size,
        "fit_confidence_pct": round(res.fit.confidence_pct, 1),
        "warnings": list(c.warnings) + list(m.warnings),
    }


# ---------------------------------------------------------------------------
# Experiment 1 — Calibration Accuracy & Stress Tests
# ---------------------------------------------------------------------------


def run_exp1_calibration(
    pipeline: SizeAwareTryOnPipeline,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]]]:
    print("\n[Exp 1] Running Calibration Accuracy & Stress Tests...")
    cached_base_hybrid: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]] = {}
    records: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    normal_subjects = [
        ("toi_base", "Subject 1 (Toi)"),
        ("emtrai_base", "Subject 2 (Em trai)"),
    ]
    for folder, label in normal_subjects:
        gt = load_ground_truth(folder)
        f, s, b = folder_views(folder)
        for mode in ("atm_card", "height", "hybrid"):
            res, views = pipeline.run(
                front=f,
                side=s,
                back=b,
                garment=SHIRT_M_PATH,
                garment_id=GARMENT_ID,
                size_label="M",
                height_cm=float(gt["height_cm"]),
                calib_mode=mode,
                scale_mode="true_scale",
                warp_method="delaunay",
                blend_method="feathering",
            )
            if mode == "hybrid":
                cached_base_hybrid[folder] = (res, views)

            summ = summarize_run(res, gt)
            rec = {
                "group": "accuracy",
                "folder": folder,
                "subject": label,
                "requested_mode": mode,
                **summ,
            }
            records.append(rec)
            csv_rows.append(
                {
                    "group": "accuracy",
                    "folder": folder,
                    "subject": label,
                    "requested_mode": mode,
                    "method_used": summ["method_used"],
                    "card_detected": summ["card_detected"],
                    "card_aspect_ratio": summ["card_aspect_ratio"],
                    "discrepancy_pct": summ["discrepancy_pct"],
                    "height_cm": summ["height_cm"],
                    "shoulder_cm": summ["shoulder_cm"],
                    "back_shoulder_cm": summ["back_shoulder_cm"],
                    "v1_chest_cm": summ["v1_chest_cm"],
                    "v2_waist_cm": summ["v2_waist_cm"],
                    "v3_hip_cm": summ["v3_hip_cm"],
                    "torso_length_cm": summ["torso_length_cm"],
                    "mae_cm": summ["mae_cm"],
                    "mean_rel_err_pct": summ["mean_rel_err_pct"],
                    "fit_confidence_pct": summ["fit_confidence_pct"],
                    "recommended_size": summ["recommended_size"],
                    "warnings": " | ".join(summ["warnings"]),
                }
            )
            print(
                f"  {folder:12s} | {mode:8s} -> used={summ['method_used']:15s} | "
                f"MAE={summ['mae_cm']:4.2f} cm ({summ['mean_rel_err_pct']:4.2f}%) | "
                f"Rec={summ['recommended_size']} ({summ['fit_confidence_pct']:.1f}%)"
            )

    stress_folders = [
        ("emtrai_card_occluded", "Card Occluded (Finger)"),
        ("emtrai_card_nonstd_pose", "Non-Standard Pose"),
        ("emtrai_no_card", "No Card Present"),
    ]
    stress_results_cache: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]] = {}
    for folder, desc in stress_folders:
        gt = load_ground_truth(folder)
        f, s, b = folder_views(folder)
        for mode in ("atm_card", "hybrid"):
            res, views = pipeline.run(
                front=f,
                side=s,
                back=b,
                garment=SHIRT_M_PATH,
                garment_id=GARMENT_ID,
                size_label="M",
                height_cm=float(gt["height_cm"]),
                calib_mode=mode,
                scale_mode="true_scale",
                warp_method="delaunay",
                blend_method="feathering",
            )
            if mode == "hybrid":
                stress_results_cache[folder] = (res, views)
            summ = summarize_run(res, gt)
            rec = {
                "group": "stress_test",
                "folder": folder,
                "subject": f"Subject 2 - {desc}",
                "requested_mode": mode,
                **summ,
            }
            records.append(rec)
            csv_rows.append(
                {
                    "group": "stress_test",
                    "folder": folder,
                    "subject": f"Subject 2 - {desc}",
                    "requested_mode": mode,
                    "method_used": summ["method_used"],
                    "card_detected": summ["card_detected"],
                    "card_aspect_ratio": summ["card_aspect_ratio"],
                    "discrepancy_pct": summ["discrepancy_pct"],
                    "height_cm": summ["height_cm"],
                    "shoulder_cm": summ["shoulder_cm"],
                    "back_shoulder_cm": summ["back_shoulder_cm"],
                    "v1_chest_cm": summ["v1_chest_cm"],
                    "v2_waist_cm": summ["v2_waist_cm"],
                    "v3_hip_cm": summ["v3_hip_cm"],
                    "torso_length_cm": summ["torso_length_cm"],
                    "mae_cm": summ["mae_cm"],
                    "mean_rel_err_pct": summ["mean_rel_err_pct"],
                    "fit_confidence_pct": summ["fit_confidence_pct"],
                    "recommended_size": summ["recommended_size"],
                    "warnings": " | ".join(summ["warnings"]),
                }
            )
            print(
                f"  [STRESS] {folder:24s} | {mode:8s} -> used={summ['method_used']:15s} | "
                f"MAE={summ['mae_cm']:4.2f} cm | warnings={len(summ['warnings'])}"
            )

    exp1_payload = {"records": records}
    write_json(OUT_EXP_DIR / "exp1_calibration.json", exp1_payload)
    write_csv(OUT_EXP_DIR / "exp1_calibration.csv", csv_rows)

    # Plot exp_calibration_mae.png (2-panel grouped bar chart: MAE cm & Rel Error %)
    acc_map = {
        (r["folder"], r["requested_mode"]): r
        for r in records
        if r["group"] == "accuracy"
    }
    subjects_order = [("toi_base", "Subject 1 (Toi)"), ("emtrai_base", "Subject 2 (Em trai)")]
    modes_order = [
        ("atm_card", "ATM Card", "#2E86AB"),
        ("height", "Height", "#F18F01"),
        ("hybrid", "Hybrid (Proposed)", "#2A9D8F"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    x = np.arange(len(subjects_order))
    width = 0.25

    for ax, metric_key, ylabel, title_sub in (
        (axes[0], "mae_cm", "Mean Absolute Error (cm)", "Measurement MAE vs. Tape Ground Truth"),
        (axes[1], "mean_rel_err_pct", "Mean Relative Error (%)", "Mean Relative Error (%)"),
    ):
        max_val = 0.0
        for idx, (m_key, m_label, color) in enumerate(modes_order):
            vals = [acc_map[(f_key, m_key)][metric_key] for f_key, _ in subjects_order]
            max_val = max(max_val, max(vals))
            bars = ax.bar(
                x + (idx - 1) * width,
                vals,
                width=width,
                label=m_label,
                color=color,
                edgecolor="#222222",
                linewidth=0.7,
                zorder=3,
            )
            for bar, v in zip(bars, vals):
                fmt = f"{v:.2f} cm" if metric_key == "mae_cm" else f"{v:.2f}%"
                ax.text(
                    bar.get_x() + bar.get_width() * 0.5,
                    v + max_val * 0.025,
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#1B1B1B",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in subjects_order], fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title_sub, pad=10)
        ax.set_ylim(0, max_val * 1.24)
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
    )
    fig.suptitle("Calibration Mode Accuracy Comparison (3-View Body Measurement)", y=1.06)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    OUT_GRAPHICS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_GRAPHICS_DIR / "exp_calibration_mae.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    cached_base_hybrid.update(stress_results_cache)
    return exp1_payload, cached_base_hybrid


# ---------------------------------------------------------------------------
# Experiment 2 — Silhouette Backend (YOLOv8n-seg vs GrabCut) & Clothing Sensitivity
# ---------------------------------------------------------------------------


def run_exp2_silhouette_and_clothing(
    pipeline: SizeAwareTryOnPipeline,
    cached_runs: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]],
) -> Tuple[Dict[str, Any], Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]]]:
    print("\n[Exp 2] Running Silhouette Backend Comparison & Clothing Sensitivity...")
    sil_records: List[Dict[str, Any]] = []
    cloth_records: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []
    extra_cache: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]] = {}

    # Part 2A: YOLOv8n-seg vs GrabCut on toi_base and emtrai_base (height mode for controlled scale)
    for folder, subj_label in (("toi_base", "Subject 1 (Toi)"), ("emtrai_base", "Subject 2 (Em trai)")):
        gt = load_ground_truth(folder)
        f, s, b = folder_views(folder)
        res_yolo, views_yolo = pipeline.run(
            front=f,
            side=s,
            back=b,
            garment=SHIRT_M_PATH,
            garment_id=GARMENT_ID,
            size_label="M",
            height_cm=float(gt["height_cm"]),
            calib_mode="height",
            silhouette_method="yolo_seg",
            scale_mode="true_scale",
            warp_method="delaunay",
            blend_method="feathering",
        )
        res_gc, views_gc = pipeline.run(
            front=f,
            side=s,
            back=b,
            garment=SHIRT_M_PATH,
            garment_id=GARMENT_ID,
            size_label="M",
            height_cm=float(gt["height_cm"]),
            calib_mode="height",
            silhouette_method="grabcut",
            scale_mode="true_scale",
            warp_method="delaunay",
            blend_method="feathering",
        )
        extra_cache[f"{folder}_grabcut"] = (res_gc, views_gc)
        extra_cache[f"{folder}_yoloseg_height"] = (res_yolo, views_yolo)

        iou_views = {
            v: round(
                compute_mask_iou(
                    res_gc.silhouettes[v].clean_mask,
                    res_yolo.silhouettes[v].clean_mask,
                ),
                4,
            )
            for v in ("front", "side", "back")
        }
        mean_iou_gc = round(float(np.mean(list(iou_views.values()))), 4)

        for method_name, res_m, iou_val, iou_per_v in (
            ("yolo_seg", res_yolo, 1.0, {"front": 1.0, "side": 1.0, "back": 1.0}),
            ("grabcut", res_gc, mean_iou_gc, iou_views),
        ):
            errs = compute_ground_truth_errors(res_m.measurements, gt)
            sil_ms = round(float(res_m.stage_timings_ms["silhouette_3views"]), 2)
            rec = {
                "folder": folder,
                "subject": subj_label,
                "silhouette_method": method_name,
                "mask_iou_vs_yolo_mean": iou_val,
                "mask_iou_front": iou_per_v["front"],
                "mask_iou_side": iou_per_v["side"],
                "mask_iou_back": iou_per_v["back"],
                "mae_cm": errs["overall"]["mae_cm"],
                "mean_rel_err_pct": errs["overall"]["mean_rel_err_pct"],
                "v1_chest_cm": round(res_m.measurements.v1_chest_cm, 2),
                "v2_waist_cm": round(res_m.measurements.v2_waist_cm, 2),
                "v3_hip_cm": round(res_m.measurements.v3_hip_cm, 2),
                "silhouette_3views_ms": sil_ms,
                "recommended_size": res_m.fit.recommended_size,
            }
            sil_records.append(rec)
            csv_rows.append({"sub_experiment": "silhouette_backend", **rec})
            print(
                f"  [SIL] {folder:11s} | {method_name:8s} | IoU={iou_val:.4f} "
                f"(F={iou_per_v['front']:.3f}, S={iou_per_v['side']:.3f}, B={iou_per_v['back']:.3f}) | "
                f"MAE={rec['mae_cm']:4.2f} cm | sil_3v={sil_ms:6.1f} ms"
            )

    # Part 2B: Clothing sensitivity (base vs fitted vs baggy) under hybrid mode
    clothing_groups = [
        ("Subject 1 (Toi)", [("toi_base", "Base"), ("toi_fitted", "Fitted"), ("toi_baggy", "Baggy")]),
        ("Subject 2 (Em trai)", [("emtrai_base", "Base"), ("emtrai_fitted", "Fitted"), ("emtrai_baggy", "Baggy")]),
    ]
    for subj_label, items in clothing_groups:
        for folder, outfit in items:
            gt = load_ground_truth(folder)
            if folder in cached_runs:
                res, views = cached_runs[folder]
            else:
                f, s, b = folder_views(folder)
                res, views = pipeline.run(
                    front=f,
                    side=s,
                    back=b,
                    garment=SHIRT_M_PATH,
                    garment_id=GARMENT_ID,
                    size_label="M",
                    height_cm=float(gt["height_cm"]),
                    calib_mode="hybrid",
                    scale_mode="true_scale",
                    warp_method="delaunay",
                    blend_method="feathering",
                )
                extra_cache[folder] = (res, views)

            m = res.measurements
            errs = compute_ground_truth_errors(m, gt)
            v1_drift = round(m.v1_chest_cm - float(gt["v1_chest_cm"]), 2)
            v2_drift = round(m.v2_waist_cm - float(gt["v2_waist_cm"]), 2)
            v3_drift = round(m.v3_hip_cm - float(gt["v3_hip_cm"]), 2)
            rec = {
                "folder": folder,
                "subject": subj_label,
                "outfit": outfit,
                "calib_used": res.calibration.method_used,
                "gt_v1_cm": float(gt["v1_chest_cm"]),
                "gt_v2_cm": float(gt["v2_waist_cm"]),
                "gt_v3_cm": float(gt["v3_hip_cm"]),
                "v1_chest_cm": round(m.v1_chest_cm, 2),
                "v2_waist_cm": round(m.v2_waist_cm, 2),
                "v3_hip_cm": round(m.v3_hip_cm, 2),
                "v1_drift_cm": v1_drift,
                "v2_drift_cm": v2_drift,
                "v3_drift_cm": v3_drift,
                "mae_cm": errs["overall"]["mae_cm"],
                "mean_rel_err_pct": errs["overall"]["mean_rel_err_pct"],
                "recommended_size": res.fit.recommended_size,
                "fit_confidence_pct": round(res.fit.confidence_pct, 1),
            }
            cloth_records.append(rec)
            csv_rows.append({"sub_experiment": "clothing_sensitivity", **rec})
            print(
                f"  [CLOTH] {folder:14s} ({outfit:6s}) | "
                f"V1={m.v1_chest_cm:5.1f} ({v1_drift:+5.1f}) | "
                f"V2={m.v2_waist_cm:5.1f} ({v2_drift:+5.1f}) | "
                f"V3={m.v3_hip_cm:5.1f} ({v3_drift:+5.1f}) | "
                f"Rec={res.fit.recommended_size}"
            )

    exp2_payload = {
        "silhouette_backend": sil_records,
        "clothing_sensitivity": cloth_records,
    }
    write_json(OUT_EXP_DIR / "exp2_silhouette_clothing.json", exp2_payload)
    write_csv(OUT_EXP_DIR / "exp2_silhouette_clothing.csv", csv_rows)

    # Plot exp_clothing_sensitivity.png (2 subplots: Subject 1 & Subject 2)
    cloth_map = {(r["subject"], r["outfit"]): r for r in cloth_records}
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), sharey=True)
    metrics = [("v1_chest_cm", "gt_v1_cm", "V1 Chest"), ("v2_waist_cm", "gt_v2_cm", "V2 Waist"), ("v3_hip_cm", "gt_v3_cm", "V3 Hip")]
    series = [
        ("Ground Truth", "#343A40"),
        ("Base", "#2A9D8F"),
        ("Fitted", "#2E86AB"),
        ("Baggy", "#E63946"),
    ]
    x = np.arange(len(metrics))
    width = 0.19

    for ax, (subj_label, _) in zip(axes, clothing_groups):
        base_r = cloth_map[(subj_label, "Base")]
        fitted_r = cloth_map[(subj_label, "Fitted")]
        baggy_r = cloth_map[(subj_label, "Baggy")]
        max_h = 0.0
        for s_idx, (s_name, color) in enumerate(series):
            if s_name == "Ground Truth":
                vals = [base_r[gt_k] for _, gt_k, _ in metrics]
            else:
                r = cloth_map[(subj_label, s_name)]
                vals = [r[pred_k] for pred_k, _, _ in metrics]
            max_h = max(max_h, max(vals))
            bars = ax.bar(
                x + (s_idx - 1.5) * width,
                vals,
                width=width,
                label=s_name,
                color=color,
                edgecolor="#222222",
                linewidth=0.65,
                zorder=3,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() * 0.5,
                    v + 1.2,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#1B1B1B",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([m_lbl for _, _, m_lbl in metrics], fontweight="bold")
        ax.set_title(
            f"{subj_label}\nRec Size: Base={base_r['recommended_size']} | "
            f"Fitted={fitted_r['recommended_size']} | Baggy={baggy_r['recommended_size']}",
            pad=10,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
        ax.set_ylim(0, max(125.0, max_h * 1.18))

    axes[0].set_ylabel("Circumference (cm)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
    )
    fig.suptitle("Clothing Sensitivity Analysis: V1 / V2 / V3 Measurements Across Outfits", y=1.06)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT_GRAPHICS_DIR / "exp_clothing_sensitivity.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    return exp2_payload, extra_cache


# ---------------------------------------------------------------------------
# Experiment 3 — Fit Transparency & Warping Comparison
# ---------------------------------------------------------------------------


def run_exp3_warping(
    pipeline: SizeAwareTryOnPipeline,
    cached_runs: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]],
) -> Dict[str, Any]:
    print("\n[Exp 3] Running Fit Transparency Grid & Warping Method Comparison...")
    res_toi, views_toi = cached_runs["toi_base"]
    res_em, views_em = cached_runs["emtrai_base"]
    res_toi_fit, views_toi_fit = cached_runs["toi_fitted"]
    res_toi_bag, views_toi_bag = cached_runs["toi_baggy"]

    max_dim = int(pipeline.cfg["preprocessing"].get("max_dim", 1280))
    anchor_ratios = pipeline.charts[GARMENT_ID].get("anchor_ratios", {})
    g_m_seg = segment_garment(
        load_image_in_memory(SHIRT_M_PATH, max_dim=max_dim),
        pipeline.cfg["garment_segmentation"],
        anchor_ratios=anchor_ratios,
    )
    g_xl_seg = segment_garment(
        load_image_in_memory(SHIRT_XL_PATH, max_dim=max_dim),
        pipeline.cfg["garment_segmentation"],
        anchor_ratios=anchor_ratios,
    )

    # ------------------------------------------------------------------
    # Part 3A: Auto-Stretch vs True-Scale 2x4 Grid on toi_base + Real Photos
    # ------------------------------------------------------------------
    size_garments = [
        ("S", g_m_seg),
        ("M", g_m_seg),
        ("XL", g_xl_seg),
    ]
    grid_records: List[Dict[str, Any]] = []
    row1_panels: List[np.ndarray] = []
    row2_panels: List[np.ndarray] = []

    panel_wh = (360, 500)
    for size_lbl, g_seg in size_garments:
        spec = get_garment_spec(pipeline.charts, GARMENT_ID, size_lbl)
        fit_eval = evaluate_fit(
            measurements=res_toi.measurements,
            calibration=res_toi.calibration,
            poses=res_toi.poses,
            charts=pipeline.charts,
            garment_id=GARMENT_ID,
            selected_size=size_lbl,
            fit_cfg=pipeline.cfg["fit_engine"],
        )
        verdict = fit_eval.selected_eval.verdict
        v_col = VERDICT_COLORS_BGR[verdict]

        for scale_mode in ("auto_stretch", "true_scale"):
            grid_warp_method = "affine" if scale_mode == "auto_stretch" else "delaunay"
            w_res = warp_garment(
                person_front_bgr=views_toi["front"],
                pose_front=res_toi.poses["front"],
                calibration=res_toi.calibration,
                measurements=res_toi.measurements,
                garment_seg=g_seg,
                garment_spec=spec,
                warp_cfg=pipeline.cfg["warping"],
                scale_mode_override=scale_mode,
                method_override=grid_warp_method,
            )
            b_res = blend_garment(
                person_front_bgr=views_toi["front"],
                warp=w_res,
                blend_cfg=pipeline.cfg["blending"],
                method_override="feathering",
                use_color_transfer_override=False,
            )
            anon = strict_anonymize(
                b_res.composite_bgr,
                pose=res_toi.poses["front"],
                card_det=res_toi.calibration.card_detection,
            )
            crop = crop_person_region(anon, res_toi.poses["front"], mode="three_quarter", target_wh=panel_wh)
            area_px = int(np.count_nonzero(w_res.warped_mask > 127))
            grid_records.append(
                {
                    "size_label": size_lbl,
                    "scale_mode": scale_mode,
                    "warp_method": grid_warp_method,
                    "verdict": verdict,
                    "target_width_px": round(w_res.target_width_px, 1),
                    "target_length_px": round(w_res.target_length_px, 1),
                    "mask_area_px": area_px,
                }
            )
            if scale_mode == "auto_stretch":
                panel = add_top_banner(
                    crop,
                    f"Auto-Stretch | Size {size_lbl}",
                    f"W={w_res.target_width_px:.0f}px, L={w_res.target_length_px:.0f}px (Size-Blind)",
                    accent_bgr=(110, 200, 255),
                )
                row1_panels.append(panel)
            else:
                panel = add_top_banner(
                    crop,
                    f"True-Scale | Size {size_lbl}: {verdict}",
                    f"W={w_res.target_width_px:.0f}px, L={w_res.target_length_px:.0f}px",
                    accent_bgr=v_col,
                )
                row2_panels.append(panel)

    # Col 4: Real photos of toi_fitted (wearing real blue M) & toi_baggy (wearing real navy XL), strictly anonymized!
    anon_fit_real = strict_anonymize(
        views_toi_fit["front"],
        pose=res_toi_fit.poses["front"],
        card_det=res_toi_fit.calibration.card_detection,
        extra_blur_boxes=(
            None
            if res_toi_fit.calibration.card_detection is not None
            else blur_wrist_card_region(res_toi_fit.poses["front"], views_toi_fit["front"].shape[:2])
        ),
    )
    crop_fit_real = crop_person_region(anon_fit_real, res_toi_fit.poses["front"], mode="three_quarter", target_wh=panel_wh)
    row1_panels.append(
        add_top_banner(
            crop_fit_real,
            "Real Reference: Fitted (Size M)",
            "Actual blue M shirt worn by Subject 1",
            accent_bgr=(90, 220, 120),
        )
    )

    anon_bag_real = strict_anonymize(
        views_toi_bag["front"],
        pose=res_toi_bag.poses["front"],
        card_det=res_toi_bag.calibration.card_detection,
        extra_blur_boxes=(
            None
            if res_toi_bag.calibration.card_detection is not None
            else blur_wrist_card_region(res_toi_bag.poses["front"], views_toi_bag["front"].shape[:2])
        ),
    )
    crop_bag_real = crop_person_region(anon_bag_real, res_toi_bag.poses["front"], mode="three_quarter", target_wh=panel_wh)
    row2_panels.append(
        add_top_banner(
            crop_bag_real,
            "Real Reference: Baggy (Size XL)",
            "Actual navy XL shirt worn by Subject 1",
            accent_bgr=(230, 150, 50),
        )
    )

    # Combine 2x4 grid with clean white separators
    sep_v = np.full((row1_panels[0].shape[0], 10, 3), 245, dtype=np.uint8)
    row1 = np.hstack([row1_panels[0], sep_v, row1_panels[1], sep_v, row1_panels[2], sep_v, row1_panels[3]])
    row2 = np.hstack([row2_panels[0], sep_v, row2_panels[1], sep_v, row2_panels[2], sep_v, row2_panels[3]])
    sep_h = np.full((12, row1.shape[1], 3), 245, dtype=np.uint8)
    grid_img = np.vstack([row1, sep_h, row2])
    cv2.imwrite(str(OUT_GRAPHICS_DIR / "exp_autostretch_vs_truescale_grid.png"), grid_img)

    # ------------------------------------------------------------------
    # Part 3B: Affine vs Homography vs Delaunay on toi_base & emtrai_base (Size M, true_scale, feathering)
    # ------------------------------------------------------------------
    warp_records: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []
    spec_m = get_garment_spec(pipeline.charts, GARMENT_ID, "M")
    warp_panels_toi: List[np.ndarray] = []

    for folder, subj_label, res_subj, views_subj in (
        ("toi_base", "Subject 1 (Toi)", res_toi, views_toi),
        ("emtrai_base", "Subject 2 (Em trai)", res_em, views_em),
    ):
        for w_method in ("affine", "homography", "delaunay"):
            # Warm-up 1 call, then average 5 calls for stable sub-ms timing
            _ = warp_garment(
                person_front_bgr=views_subj["front"],
                pose_front=res_subj.poses["front"],
                calibration=res_subj.calibration,
                measurements=res_subj.measurements,
                garment_seg=g_m_seg,
                garment_spec=spec_m,
                warp_cfg=pipeline.cfg["warping"],
                scale_mode_override="true_scale",
                method_override=w_method,
            )
            t_runs: List[float] = []
            w_res = None
            for _ in range(5):
                t0 = time.perf_counter()
                w_res = warp_garment(
                    person_front_bgr=views_subj["front"],
                    pose_front=res_subj.poses["front"],
                    calibration=res_subj.calibration,
                    measurements=res_subj.measurements,
                    garment_seg=g_m_seg,
                    garment_spec=spec_m,
                    warp_cfg=pipeline.cfg["warping"],
                    scale_mode_override="true_scale",
                    method_override=w_method,
                )
                t_runs.append((time.perf_counter() - t0) * 1000.0)
            assert w_res is not None
            warp_ms = float(np.mean(t_runs))

            b_res = blend_garment(
                person_front_bgr=views_subj["front"],
                warp=w_res,
                blend_cfg=pipeline.cfg["blending"],
                method_override="feathering",
                use_color_transfer_override=False,
            )
            area_px = int(np.count_nonzero(w_res.warped_mask > 127))
            rec = {
                "folder": folder,
                "subject": subj_label,
                "size_label": "M",
                "scale_mode": "true_scale",
                "blend_method": "feathering",
                "warp_method": w_method,
                "num_control_points": int(len(w_res.src_points)),
                "warp_ms": round(warp_ms, 2),
                "alignment_error_px": round(w_res.alignment_error_px, 6),
                "target_width_px": round(w_res.target_width_px, 1),
                "target_length_px": round(w_res.target_length_px, 1),
                "mask_area_px": area_px,
                "seam_energy": round(b_res.seam_energy, 2),
            }
            warp_records.append(rec)
            csv_rows.append(rec)
            print(
                f"  [WARP] {folder:11s} | {w_method:10s} | time={warp_ms:5.2f} ms | "
                f"err={w_res.alignment_error_px:.2e} px | area={area_px} px | seam={b_res.seam_energy:.2f}"
            )

            if folder == "toi_base":
                anon = strict_anonymize(
                    b_res.composite_bgr,
                    pose=res_subj.poses["front"],
                    card_det=res_subj.calibration.card_detection,
                )
                crop = crop_person_region(anon, res_subj.poses["front"], mode="torso", target_wh=(420, 480))
                title_map = {
                    "affine": "Affine (3 pts, 6 DoF)",
                    "homography": "Homography (4 pts, 8 DoF)",
                    "delaunay": "Delaunay Mesh (14 pts, Piecewise)",
                }
                accent_map = {
                    "affine": (140, 195, 255),
                    "homography": (80, 210, 255),
                    "delaunay": (80, 230, 140),
                }
                panel = add_top_banner(
                    crop,
                    title_map[w_method],
                    f"Warp: {warp_ms:.2f} ms | Err: {w_res.alignment_error_px:.1e} px | Area: {area_px:,} px",
                    accent_bgr=accent_map[w_method],
                    banner_h=56,
                )
                warp_panels_toi.append(panel)

    sep_w = np.full((warp_panels_toi[0].shape[0], 10, 3), 245, dtype=np.uint8)
    warp_cmp = np.hstack([warp_panels_toi[0], sep_w, warp_panels_toi[1], sep_w, warp_panels_toi[2]])
    cv2.imwrite(str(OUT_GRAPHICS_DIR / "exp_warping_comparison.png"), warp_cmp)

    exp3_payload = {
        "fit_transparency_grid_toi": grid_records,
        "warping_methods": warp_records,
    }
    write_json(OUT_EXP_DIR / "exp3_warping.json", exp3_payload)
    write_csv(OUT_EXP_DIR / "exp3_warping.csv", csv_rows)
    return exp3_payload


# ---------------------------------------------------------------------------
# Experiment 4 — Blending & Color Transfer Comparison
# ---------------------------------------------------------------------------


def run_exp4_blending(
    pipeline: SizeAwareTryOnPipeline,
    cached_runs: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]],
) -> Dict[str, Any]:
    print("\n[Exp 4] Running Blending & Color Transfer Comparison...")
    res_toi, views_toi = cached_runs["toi_base"]
    res_em, views_em = cached_runs["emtrai_base"]

    max_dim = int(pipeline.cfg["preprocessing"].get("max_dim", 1280))
    anchor_ratios = pipeline.charts[GARMENT_ID].get("anchor_ratios", {})
    g_m_seg = segment_garment(
        load_image_in_memory(SHIRT_M_PATH, max_dim=max_dim),
        pipeline.cfg["garment_segmentation"],
        anchor_ratios=anchor_ratios,
    )
    spec_m = get_garment_spec(pipeline.charts, GARMENT_ID, "M")

    # Evaluate all 6 configs in JSON/CSV; display the 5 requested configs in exp_blending_comparison.png
    blend_configs = [
        ("direct", False, "Direct Paste", True),
        ("feathering", False, "Feathering", True),
        ("pyramid", False, "Laplacian Pyramid", True),
        ("poisson", False, "Poisson Clone", True),
        ("feathering", True, "Feather + Reinhard CT", True),
        ("pyramid", True, "Pyramid + Reinhard CT", False),
    ]

    records: List[Dict[str, Any]] = []
    panels_toi: List[np.ndarray] = []

    for folder, subj_label, res_subj, views_subj in (
        ("toi_base", "Subject 1 (Toi)", res_toi, views_toi),
        ("emtrai_base", "Subject 2 (Em trai)", res_em, views_em),
    ):
        w_res = warp_garment(
            person_front_bgr=views_subj["front"],
            pose_front=res_subj.poses["front"],
            calibration=res_subj.calibration,
            measurements=res_subj.measurements,
            garment_seg=g_m_seg,
            garment_spec=spec_m,
            warp_cfg=pipeline.cfg["warping"],
            scale_mode_override="true_scale",
            method_override="delaunay",
        )

        for b_method, use_ct, label, show_in_fig in blend_configs:
            # Warm-up 1 call, then average 3 runs
            _ = blend_garment(
                person_front_bgr=views_subj["front"],
                warp=w_res,
                blend_cfg=pipeline.cfg["blending"],
                method_override=b_method,
                use_color_transfer_override=use_ct,
            )
            t_runs: List[float] = []
            b_res = None
            for _ in range(3):
                t0 = time.perf_counter()
                b_res = blend_garment(
                    person_front_bgr=views_subj["front"],
                    warp=w_res,
                    blend_cfg=pipeline.cfg["blending"],
                    method_override=b_method,
                    use_color_transfer_override=use_ct,
                )
                t_runs.append((time.perf_counter() - t0) * 1000.0)
            assert b_res is not None
            blend_ms = float(np.mean(t_runs))

            rec = {
                "folder": folder,
                "subject": subj_label,
                "config_label": label,
                "blend_method": b_method,
                "use_color_transfer": use_ct,
                "seam_energy": round(b_res.seam_energy, 2),
                "blend_ms": round(blend_ms, 2),
            }
            records.append(rec)
            print(
                f"  [BLEND] {folder:11s} | {label:22s} | Seam Energy={b_res.seam_energy:6.2f} | "
                f"time={blend_ms:6.2f} ms"
            )

            if folder == "toi_base" and show_in_fig:
                anon = strict_anonymize(
                    b_res.composite_bgr,
                    pose=res_subj.poses["front"],
                    card_det=res_subj.calibration.card_detection,
                )
                crop = crop_person_region(anon, res_subj.poses["front"], mode="torso", target_wh=(340, 410))
                accent = (90, 230, 140) if b_method in ("pyramid", "poisson") else (
                    (255, 195, 90) if use_ct else (120, 195, 255)
                )
                if b_method == "direct":
                    accent = (90, 100, 245)
                panel = add_top_banner(
                    crop,
                    label,
                    f"Seam: {b_res.seam_energy:.1f} | {blend_ms:.1f} ms",
                    accent_bgr=accent,
                    banner_h=54,
                )
                panels_toi.append(panel)

    sep_b = np.full((panels_toi[0].shape[0], 8, 3), 245, dtype=np.uint8)
    parts: List[np.ndarray] = []
    for i, p in enumerate(panels_toi):
        if i > 0:
            parts.append(sep_b)
        parts.append(p)
    blend_cmp = np.hstack(parts)
    cv2.imwrite(str(OUT_GRAPHICS_DIR / "exp_blending_comparison.png"), blend_cmp)

    exp4_payload = {"records": records}
    write_json(OUT_EXP_DIR / "exp4_blending.json", exp4_payload)
    write_csv(OUT_EXP_DIR / "exp4_blending.csv", records)
    return exp4_payload


# ---------------------------------------------------------------------------
# Experiment 5 — Runtime Breakdown & Failure Cases
# ---------------------------------------------------------------------------


def run_exp5_latency_and_failures(
    pipeline: SizeAwareTryOnPipeline,
    cached_runs: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]],
) -> Dict[str, Any]:
    print("\n[Exp 5] Running Runtime Breakdown (3 Warm Runs) & Failure Case Panels...")
    gt_toi = load_ground_truth("toi_base")
    f, s, b = folder_views("toi_base")

    # Warm-up pass (models already loaded, ensure OS page cache & CPU caches warm)
    res_warm, views_warm = pipeline.run(
        front=f,
        side=s,
        back=b,
        garment=SHIRT_M_PATH,
        garment_id=GARMENT_ID,
        size_label="M",
        height_cm=float(gt_toi["height_cm"]),
        calib_mode="hybrid",
        scale_mode="true_scale",
        warp_method="delaunay",
        blend_method="feathering",
        use_color_transfer=False,
    )

    stage_order = [
        "preprocessing",
        "pose_3views",
        "silhouette_3views",
        "calibration",
        "measurement",
        "garment_segmentation",
        "fit_engine",
        "warping",
        "blending",
    ]
    runs_timings: Dict[str, List[float]] = {k: [] for k in stage_order}
    total_runs: List[float] = []

    for run_idx in range(3):
        res_r, _ = pipeline.run(
            front=f,
            side=s,
            back=b,
            garment=SHIRT_M_PATH,
            garment_id=GARMENT_ID,
            size_label="M",
            height_cm=float(gt_toi["height_cm"]),
            calib_mode="hybrid",
            scale_mode="true_scale",
            warp_method="delaunay",
            blend_method="feathering",
            use_color_transfer=False,
        )
        for k in stage_order:
            runs_timings[k].append(float(res_r.stage_timings_ms[k]))
        total_runs.append(float(res_r.total_ms))
        print(f"  [WARM RUN {run_idx + 1}/3] total={res_r.total_ms:.1f} ms (~{res_r.estimated_fps:.2f} FPS)")

    avg_stages = {k: round(float(np.mean(runs_timings[k])), 2) for k in stage_order}
    std_stages = {k: round(float(np.std(runs_timings[k])), 2) for k in stage_order}
    avg_total_ms = round(float(np.mean(total_runs)), 2)
    onboarding_fps = round(1000.0 / max(1e-3, avg_total_ms), 2)

    # Single-frame Front-only inference + warp + blend (realistic webcam try-on rendering FPS)
    spec_m = get_garment_spec(pipeline.charts, GARMENT_ID, "M")
    front_pose_runs: List[float] = []
    front_warp_runs: List[float] = []
    front_blend_feather_runs: List[float] = []
    front_blend_pyramid_runs: List[float] = []

    for _ in range(3):
        t0 = time.perf_counter()
        pose_f = pipeline.pose_estimator.detect(views_warm["front"], view="front")
        front_pose_runs.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        w_f = warp_garment(
            person_front_bgr=views_warm["front"],
            pose_front=pose_f,
            calibration=res_warm.calibration,
            measurements=res_warm.measurements,
            garment_seg=res_warm.garment_seg,
            garment_spec=spec_m,
            warp_cfg=pipeline.cfg["warping"],
            scale_mode_override="true_scale",
            method_override="delaunay",
        )
        front_warp_runs.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = blend_garment(
            person_front_bgr=views_warm["front"],
            warp=w_f,
            blend_cfg=pipeline.cfg["blending"],
            method_override="feathering",
            use_color_transfer_override=False,
        )
        front_blend_feather_runs.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = blend_garment(
            person_front_bgr=views_warm["front"],
            warp=w_f,
            blend_cfg=pipeline.cfg["blending"],
            method_override="pyramid",
            use_color_transfer_override=False,
        )
        front_blend_pyramid_runs.append((time.perf_counter() - t0) * 1000.0)

    f_pose_ms = round(float(np.mean(front_pose_runs)), 2)
    f_warp_ms = round(float(np.mean(front_warp_runs)), 2)
    f_blend_feather_ms = round(float(np.mean(front_blend_feather_runs)), 2)
    f_blend_pyramid_ms = round(float(np.mean(front_blend_pyramid_runs)), 2)

    single_view_feather_ms = round(f_pose_ms + f_warp_ms + f_blend_feather_ms, 2)
    single_view_feather_fps = round(1000.0 / max(1e-3, single_view_feather_ms), 2)
    single_view_pyramid_ms = round(f_pose_ms + f_warp_ms + f_blend_pyramid_ms, 2)
    single_view_pyramid_fps = round(1000.0 / max(1e-3, single_view_pyramid_ms), 2)
    interactive_switch_ms = round(f_warp_ms + f_blend_feather_ms, 2)
    interactive_switch_fps = round(1000.0 / max(1e-3, interactive_switch_ms), 2)

    print(
        f"  [3-VIEW ONBOARDING] {avg_total_ms:.1f} ms ({onboarding_fps:.2f} FPS)\n"
        f"  [1-VIEW TRY-ON (Feathering)] {single_view_feather_ms:.1f} ms ({single_view_feather_fps:.2f} FPS) "
        f"[pose={f_pose_ms:.1f}, warp={f_warp_ms:.1f}, blend={f_blend_feather_ms:.1f}]\n"
        f"  [1-VIEW TRY-ON (Pyramid)]    {single_view_pyramid_ms:.1f} ms ({single_view_pyramid_fps:.2f} FPS)\n"
        f"  [INTERACTIVE SIZE SWITCH]    {interactive_switch_ms:.1f} ms ({interactive_switch_fps:.2f} FPS)"
    )

    csv_rows: List[Dict[str, Any]] = []
    for k in stage_order:
        pct = round(avg_stages[k] / max(1e-3, avg_total_ms) * 100.0, 2)
        csv_rows.append(
            {
                "stage": k,
                "mean_ms": avg_stages[k],
                "std_ms": std_stages[k],
                "share_pct": pct,
            }
        )
    csv_rows.append({"stage": "TOTAL_3VIEW_ONBOARDING", "mean_ms": avg_total_ms, "std_ms": round(float(np.std(total_runs)), 2), "share_pct": 100.0})
    csv_rows.append({"stage": "1VIEW_FRONT_POSE_WARP_FEATHER", "mean_ms": single_view_feather_ms, "std_ms": 0.0, "share_pct": 0.0})
    csv_rows.append({"stage": "1VIEW_FRONT_POSE_WARP_PYRAMID", "mean_ms": single_view_pyramid_ms, "std_ms": 0.0, "share_pct": 0.0})
    csv_rows.append({"stage": "INTERACTIVE_WARP_FEATHER", "mean_ms": interactive_switch_ms, "std_ms": 0.0, "share_pct": 0.0})

    exp5_payload = {
        "onboarding_3view": {
            "stage_mean_ms": avg_stages,
            "stage_std_ms": std_stages,
            "total_ms": avg_total_ms,
            "fps": onboarding_fps,
        },
        "single_view_tryon": {
            "front_pose_ms": f_pose_ms,
            "front_warp_delaunay_ms": f_warp_ms,
            "front_blend_feathering_ms": f_blend_feather_ms,
            "front_blend_pyramid_ms": f_blend_pyramid_ms,
            "total_feathering_ms": single_view_feather_ms,
            "fps_feathering": single_view_feather_fps,
            "total_pyramid_ms": single_view_pyramid_ms,
            "fps_pyramid": single_view_pyramid_fps,
            "interactive_size_switch_ms": interactive_switch_ms,
            "interactive_size_switch_fps": interactive_switch_fps,
        },
    }
    write_json(OUT_EXP_DIR / "exp5_latency_fps.json", exp5_payload)
    write_csv(OUT_EXP_DIR / "exp5_latency_fps.csv", csv_rows)

    # Plot exp_latency_breakdown.png
    pretty_names = {
        "preprocessing": "1. Preprocessing (3 views + garment)",
        "pose_3views": "2. Pose Estimation (YOLOv8n-pose x3)",
        "silhouette_3views": "3. Silhouette Seg. (YOLOv8n-seg x3)",
        "calibration": "4. Hybrid Calibration (Wrist-ROI Card)",
        "measurement": "5. Multi-View Body Measurement",
        "garment_segmentation": "6. Garment Flat-Lay Segmentation",
        "fit_engine": "7. Fit Engine & Confidence Scoring",
        "warping": "8. Geometric Warping (Delaunay Mesh)",
        "blending": "9. Compositing & Blending (Feathering)",
    }
    y_labels = [pretty_names[k] for k in stage_order][::-1]
    vals = [avg_stages[k] for k in stage_order][::-1]
    shares = [v / max(1e-3, avg_total_ms) * 100.0 for v in vals]

    # Color deep-learning stages vs classical CV stages
    colors = []
    for k in stage_order[::-1]:
        if k in ("pose_3views", "silhouette_3views"):
            colors.append("#2E86AB")
        elif k in ("warping", "blending"):
            colors.append("#2A9D8F")
        else:
            colors.append("#F18F01")

    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    y_pos = np.arange(len(y_labels))
    bars = ax.barh(y_pos, vals, color=colors, edgecolor="#222222", linewidth=0.7, height=0.62, zorder=3)
    max_v = max(vals) if vals else 1.0
    for bar, v, pct in zip(bars, vals, shares):
        ax.text(
            v + max_v * 0.018,
            bar.get_y() + bar.get_height() * 0.5,
            f"{v:.1f} ms  ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#1B1B1B",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontweight="bold")
    ax.set_xlabel("Average Warm-Cache Latency on Local CPU (ms)")
    ax.set_title("Per-Stage CPU Runtime Breakdown (3-View Onboarding, toi_base, avg. 3 runs)", pad=32)
    ax.set_xlim(0, max_v * 1.46)
    ax.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)

    # Callout box cleanly placed in lower-right open space (zero bar/label overlap)
    callout = (
        f"Throughput Summary (100% CPU)\n"
        f"------------------------------------\n"
        f"3-View Onboarding:  {avg_total_ms:.1f} ms  ({onboarding_fps:.2f} FPS)\n"
        f"1-View Live Try-On: {single_view_feather_ms:.1f} ms  ({single_view_feather_fps:.2f} FPS)\n"
        f"   (Pose {f_pose_ms:.0f} + Warp {f_warp_ms:.0f} + Feather {f_blend_feather_ms:.0f} ms)\n"
        f"Size Switch Re-render: {interactive_switch_ms:.1f} ms ({interactive_switch_fps:.1f} FPS)"
    )
    ax.text(
        0.985,
        0.16,
        callout,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.1,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FAFC", edgecolor="#2E86AB", linewidth=1.3),
        zorder=5,
    )

    # Place 3-column horizontal legend cleanly above plot area (zero overlap with bars!)
    from matplotlib.patches import Patch

    legend_elems = [
        Patch(facecolor="#2E86AB", edgecolor="#222222", label="Neural Inference (YOLOv8n)"),
        Patch(facecolor="#F18F01", edgecolor="#222222", label="Classical CV / Calibration / Analytics"),
        Patch(facecolor="#2A9D8F", edgecolor="#222222", label="Warping & Blending"),
    ]
    ax.legend(
        handles=legend_elems,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.095),
        ncol=3,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
    )

    plt.tight_layout()
    fig.savefig(OUT_GRAPHICS_DIR / "exp_latency_breakdown.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Build exp_failure_cases.png (2x2 strictly anonymized diagnostic grid)
    # ------------------------------------------------------------------
    _build_failure_cases_figure(pipeline, cached_runs)
    return exp5_payload


def _draw_skeleton(canvas: np.ndarray, pose: PoseResult) -> None:
    if not pose.valid:
        return
    kps = pose.keypoints
    for i, j in COCO_SKELETON_EDGES:
        if kps[i, 2] >= 0.30 and kps[j, 2] >= 0.30:
            p1 = (int(round(kps[i, 0])), int(round(kps[i, 1])))
            p2 = (int(round(kps[j, 0])), int(round(kps[j, 1])))
            cv2.line(canvas, p1, p2, (255, 165, 0), 2, cv2.LINE_AA)
    for i in range(len(kps)):
        if kps[i, 2] >= 0.30:
            cv2.circle(canvas, (int(round(kps[i, 0])), int(round(kps[i, 1]))), 3, (0, 255, 255), -1)


def _build_failure_cases_figure(
    pipeline: SizeAwareTryOnPipeline,
    cached_runs: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]],
) -> None:
    panel_wh = (460, 560)

    # 1. emtrai_card_occluded: show rejected card box + extended hand blur so card is 100% anonymized
    res_occ, views_occ = cached_runs["emtrai_card_occluded"]
    raw_occ_prep = load_image_in_memory(DATA_PRIVATE / "emtrai_card_occluded" / "front.jpg", max_dim=1280)
    raw_det_occ = detect_reference_card(
        views_occ["front"],
        calib_cfg=pipeline.cfg["calibration"],
        pose_front=res_occ.poses["front"],
        use_clahe=True,
        full_res_bgr=raw_occ_prep.full_res_bgr,
        scale_applied=raw_occ_prep.scale_applied,
    )
    extra_occ = blur_wrist_card_region(res_occ.poses["front"], views_occ["front"].shape[:2])
    if raw_det_occ is not None:
        qx1, qy1 = np.min(raw_det_occ.quad, axis=0)
        qx2, qy2 = np.max(raw_det_occ.quad, axis=0)
        extra_occ.append((int(qx1 - 16), int(qy1 - 16), int(qx2 + 40), int(qy2 + 18)))
    c1 = strict_anonymize(
        views_occ["front"],
        pose=res_occ.poses["front"],
        card_det=raw_det_occ,
        extra_blur_boxes=extra_occ,
    )
    _draw_skeleton(c1, res_occ.poses["front"])
    if raw_det_occ is not None:
        pts = np.round(raw_det_occ.quad).astype(np.int32)
        cv2.polylines(c1, [pts], True, (40, 40, 240), 3, cv2.LINE_AA)
    p1_crop = crop_person_region(c1, res_occ.poses["front"], mode="three_quarter", target_wh=panel_wh)
    occ_warn = next((w for w in res_occ.calibration.warnings if "Rejected" in w), "Card rejected -> height fallback")
    implied_note = "Finger occludes card -> Sanity Guard rejects & falls back"
    if "implied height" in occ_warn:
        try:
            imp_val = occ_warn.split("implied height")[1].split("cm")[0].strip()
            implied_note = f"Implied H={imp_val} cm rejected -> {res_occ.calibration.method_used}"
        except Exception:
            pass
    p1 = add_top_banner(
        p1_crop,
        "(a) Occluded ATM Card (emtrai_card_occluded)",
        implied_note,
        accent_bgr=(70, 90, 245),
        banner_h=58,
    )

    # 2. emtrai_card_nonstd_pose: raised hand near shoulder -> card missed -> fallback
    res_np, views_np = cached_runs["emtrai_card_nonstd_pose"]
    extra_np = blur_wrist_card_region(res_np.poses["front"], views_np["front"].shape[:2])
    # Extend safety blur around the raised hand/card region above & inward from the raised wrist
    kps_np = res_np.poses["front"].keypoints
    sh_w_np = max(80.0, float(res_np.poses["front"].shoulder_width_px))
    for idx in (KP_L_WRIST, KP_R_WRIST):
        if kps_np[idx, 2] >= 0.25 and kps_np[idx, 1] < res_np.poses["front"].shoulder_mid[1] + 0.35 * res_np.poses["front"].torso_height_px:
            wx, wy = float(kps_np[idx, 0]), float(kps_np[idx, 1])
            extra_np.append(
                (
                    int(round(wx - 0.35 * sh_w_np)),
                    int(round(wy - 0.45 * sh_w_np)),
                    int(round(wx + 0.70 * sh_w_np)),
                    int(round(wy + 0.25 * sh_w_np)),
                )
            )
    c2 = strict_anonymize(
        views_np["front"],
        pose=res_np.poses["front"],
        card_det=res_np.calibration.card_detection,
        extra_blur_boxes=extra_np,
    )
    _draw_skeleton(c2, res_np.poses["front"])
    for idx in (KP_L_WRIST, KP_R_WRIST):
        if kps_np[idx, 2] >= 0.30:
            wx, wy = int(round(kps_np[idx, 0])), int(round(kps_np[idx, 1]))
            cv2.circle(c2, (wx, wy), 26, (40, 140, 255), 3, cv2.LINE_AA)
    p2_crop = crop_person_region(c2, res_np.poses["front"], mode="three_quarter", target_wh=panel_wh)
    p2 = add_top_banner(
        p2_crop,
        "(b) Non-Standard Pose (emtrai_card_nonstd_pose)",
        f"Raised hand missed -> {res_np.calibration.method_used} (conf={res_np.fit.confidence_pct:.1f}%)",
        accent_bgr=(40, 165, 255),
        banner_h=58,
    )

    # 3. toi_baggy: oversized shirt inflates V2 waist dramatically
    res_bag, views_bag = cached_runs["toi_baggy"]
    gt_toi = load_ground_truth("toi_baggy")
    extra_bag = (
        None
        if res_bag.calibration.card_detection is not None
        else blur_wrist_card_region(res_bag.poses["front"], views_bag["front"].shape[:2])
    )
    c3 = strict_anonymize(
        views_bag["front"],
        pose=res_bag.poses["front"],
        card_det=res_bag.calibration.card_detection,
        extra_blur_boxes=extra_bag,
    )
    # Overlay silhouette contour + V1/V2/V3 scanlines
    contours_b, _ = cv2.findContours(res_bag.silhouettes["front"].clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(c3, contours_b, -1, (0, 210, 255), 2, cv2.LINE_AA)
    scan_cols = {"chest": (0, 230, 255), "waist": (50, 60, 255), "hip": (255, 160, 60)}
    for name, col in scan_cols.items():
        sp = res_bag.measurements.scanlines.get("front", {}).get(name)
        if sp is not None:
            cv2.line(c3, (sp.x_left, sp.y), (sp.x_right, sp.y), col, 3, cv2.LINE_AA)
            cv2.circle(c3, (sp.x_left, sp.y), 5, col, -1)
            cv2.circle(c3, (sp.x_right, sp.y), 5, col, -1)
    p3_crop = crop_person_region(c3, res_bag.poses["front"], mode="three_quarter", target_wh=panel_wh)
    v2_delta = res_bag.measurements.v2_waist_cm - float(gt_toi["v2_waist_cm"])
    p3 = add_top_banner(
        p3_crop,
        "(c) Baggy Clothing Inflation (toi_baggy)",
        f"V2 Waist={res_bag.measurements.v2_waist_cm:.1f}cm ({v2_delta:+.1f}cm vs GT) -> Rec={res_bag.fit.recommended_size}",
        accent_bgr=(70, 90, 245),
        banner_h=58,
    )

    # 4. GrabCut silhouette failure on cluttered indoor scene (toi_base)
    res_gc, views_gc = cached_runs["toi_base_grabcut"]
    res_ys, _ = cached_runs["toi_base_yoloseg_height"]
    c4 = strict_anonymize(
        views_gc["front"],
        pose=res_gc.poses["front"],
        card_det=cached_runs["toi_base"][0].calibration.card_detection,
    )
    # Tint GrabCut mask in red-orange and draw YOLOv8n-seg reference contour in bright green
    gc_m = res_gc.silhouettes["front"].clean_mask > 127
    tint = np.zeros_like(c4)
    tint[:, :] = (40, 70, 230)
    c4[gc_m] = cv2.addWeighted(c4, 0.65, tint, 0.35, 0)[gc_m]
    cnt_gc, _ = cv2.findContours(res_gc.silhouettes["front"].clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt_ys, _ = cv2.findContours(res_ys.silhouettes["front"].clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(c4, cnt_gc, -1, (40, 80, 255), 2, cv2.LINE_AA)
    cv2.drawContours(c4, cnt_ys, -1, (60, 240, 80), 2, cv2.LINE_AA)
    p4_crop = crop_person_region(c4, res_gc.poses["front"], mode="full", target_wh=panel_wh)
    iou_f = compute_mask_iou(res_gc.silhouettes["front"].clean_mask, res_ys.silhouettes["front"].clean_mask)
    mae_gc = compute_ground_truth_errors(res_gc.measurements, load_ground_truth("toi_base"))["overall"]["mae_cm"]
    p4 = add_top_banner(
        p4_crop,
        "(d) GrabCut on Cluttered Indoor Scene (toi_base)",
        f"Red=GrabCut, Green=YOLOv8n-seg | Front IoU={iou_f:.2f}, MAE={mae_gc:.2f}cm",
        accent_bgr=(60, 180, 255),
        banner_h=58,
    )

    sep_v = np.full((p1.shape[0], 12, 3), 245, dtype=np.uint8)
    row_top = np.hstack([p1, sep_v, p2])
    row_bot = np.hstack([p3, sep_v, p4])
    sep_h = np.full((12, row_top.shape[1], 3), 245, dtype=np.uint8)
    grid = np.vstack([row_top, sep_h, row_bot])
    cv2.imwrite(str(OUT_GRAPHICS_DIR / "exp_failure_cases.png"), grid)


# ---------------------------------------------------------------------------
# Item 6 — Clean Anonymized Pipeline Visual Examples for Chapters 4 & 5
# ---------------------------------------------------------------------------


def save_pipeline_visual_examples(
    pipeline: SizeAwareTryOnPipeline,
    cached_runs: Dict[str, Tuple[PipelineResult, Dict[str, np.ndarray]]],
) -> None:
    print("\n[Item 6] Saving anonymized multiview & garment segmentation examples...")
    res_toi, views_toi = cached_runs["toi_base"]
    viz_cfg = dict(pipeline.cfg.get("visualization", {}))
    viz_cfg["anonymize_face"] = True
    viz_cfg["anonymize_card"] = True
    viz_cfg["blur_kernel_size"] = 55

    diag_3v = render_multiview_diagnostics(
        views_bgr=views_toi,
        poses=res_toi.poses,
        silhouettes=res_toi.silhouettes,
        calibration=res_toi.calibration,
        measurements=res_toi.measurements,
        viz_cfg=viz_cfg,
    )
    cv2.imwrite(str(OUT_GRAPHICS_DIR / "exp_multiview_diagnostics_toi.png"), diag_3v)

    diag_garm = render_garment_diagnostics(res_toi.garment_seg)
    cv2.imwrite(str(OUT_GRAPHICS_DIR / "exp_garment_segmentation.png"), diag_garm)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GRAPHICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== CO3057 Phase 2 Real-Dataset Batch Evaluation ===")
    pipeline = build_pipeline()

    exp1_data, cached = run_exp1_calibration(pipeline)
    exp2_data, extra_cache = run_exp2_silhouette_and_clothing(pipeline, cached)
    cached.update(extra_cache)

    exp3_data = run_exp3_warping(pipeline, cached)
    exp4_data = run_exp4_blending(pipeline, cached)
    exp5_data = run_exp5_latency_and_failures(pipeline, cached)
    save_pipeline_visual_examples(pipeline, cached)

    summary_all = {
        "garment_id": GARMENT_ID,
        "exp1_calibration": exp1_data,
        "exp2_silhouette_clothing": exp2_data,
        "exp3_warping": exp3_data,
        "exp4_blending": exp4_data,
        "exp5_latency_fps": exp5_data,
        "generated_figures": sorted(
            [str(p.name) for p in OUT_GRAPHICS_DIR.glob("exp_*.png")]
        ),
        "total_script_runtime_sec": round(time.perf_counter() - t_start, 2),
    }
    write_json(OUT_EXP_DIR / "summary_all.json", summary_all)
    print(f"\n=== ALL 5 EXPERIMENTS COMPLETE in {summary_all['total_script_runtime_sec']:.1f} s ===")
    print(f"Tables  -> {OUT_EXP_DIR}")
    print(f"Figures -> {OUT_GRAPHICS_DIR}")


if __name__ == "__main__":
    main()
