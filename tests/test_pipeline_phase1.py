"""Phase 1 unit & end-to-end verification tests for Size-Aware Local Virtual Try-On."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration_module import calibrate_multi_view, detect_reference_card
from src.eval_module import (
    anonymize_image,
    compute_ground_truth_errors,
    export_metrics_json,
    render_comparison_panel,
    render_fit_overlay,
    render_garment_diagnostics,
    render_multiview_diagnostics,
)
from src.fit_engine import load_size_charts
from src.measurement_module import ramanujan_ellipse_circumference
from src.pipeline import SizeAwareTryOnPipeline, load_yaml_config
from src.preprocessing import load_image_in_memory
from src.silhouette_module import SilhouetteSegmenter, refine_silhouette_mask
from tests.synthetic_factory import (
    MockPoseEstimator,
    MockSilhouetteSegmenter,
    create_synthetic_subject,
)

CFG_PATH = REPO_ROOT / "configs" / "default.yaml"
CHARTS_PATH = REPO_ROOT / "configs" / "size_charts.json"


def test_preprocessing_formats_and_downscale(tmp_path: Path) -> None:
    rgba = np.zeros((1600, 1200, 4), dtype=np.uint8)
    rgba[200:1400, 200:1000, :3] = (120, 80, 40)
    rgba[200:1400, 200:1000, 3] = 255
    png_path = tmp_path / "garment.png"
    cv2.imwrite(str(png_path), rgba)

    loaded = load_image_in_memory(png_path, max_dim=800)
    assert loaded.bgr.shape == (800, 600, 3)
    assert loaded.alpha is not None and loaded.alpha.shape == (800, 600)
    assert pytest.approx(loaded.scale_applied, rel=1e-3) == 0.5


def test_morphology_refinement_fills_holes_and_removes_noise() -> None:
    raw = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(raw, (40, 40), (160, 160), 255, -1)
    cv2.circle(raw, (100, 100), 12, 0, -1)  # Internal hole
    cv2.rectangle(raw, (5, 5), (8, 8), 255, -1)  # Isolated speckle

    clean = refine_silhouette_mask(raw, open_kernel=5, close_kernel=7)
    assert clean[100, 100] == 255  # Hole filled
    assert clean[6, 6] == 0        # Speckle removed


def test_atm_card_detection_and_dual_calibration_accuracy() -> None:
    cfg = load_yaml_config(CFG_PATH)
    subj = create_synthetic_subject(cm_per_px=0.25, include_card=True)
    pose_est = MockPoseEstimator(subj, cfg["pose"])
    sil_seg = MockSilhouetteSegmenter(subj, cfg["silhouette"])

    poses = {v: pose_est.detect(subj.views_bgr[v], v) for v in ("front", "side", "back")}
    sils = {v: sil_seg.segment(subj.views_bgr[v], poses[v], v) for v in ("front", "side", "back")}

    card = detect_reference_card(subj.views_bgr["front"], cfg["calibration"], poses["front"])
    assert card is not None
    assert abs(card.aspect_ratio - 1.5858) < 0.08
    rel_err = abs(card.cm_per_px - subj.cm_per_px) / subj.cm_per_px
    assert rel_err < 0.05  # Within 5% of exact synthetic cm/px

    # Mode 1: atm_card
    c_card = calibrate_multi_view(subj.views_bgr["front"], poses, sils, cfg["calibration"], mode="atm_card")
    assert c_card.method_used == "atm_card"
    assert abs(c_card.estimated_height_cm - 172.0) < 6.0

    # Mode 2: height
    c_h = calibrate_multi_view(
        subj.views_bgr["front"], poses, sils, cfg["calibration"], mode="height", height_cm=172.0
    )
    assert c_h.method_used == "height"
    assert abs(c_h.cm_per_px_by_view["front"] - subj.cm_per_px) / subj.cm_per_px < 0.03

    # Mode 3: hybrid
    c_hyb = calibrate_multi_view(
        subj.views_bgr["front"], poses, sils, cfg["calibration"], mode="hybrid", height_cm=172.0
    )
    assert c_hyb.method_used == "hybrid"
    assert c_hyb.discrepancy_pct is not None and c_hyb.discrepancy_pct < 6.0
    assert c_hyb.confidence >= 0.80


def test_atm_card_missing_triggers_height_fallback() -> None:
    cfg = load_yaml_config(CFG_PATH)
    subj = create_synthetic_subject(cm_per_px=0.25, include_card=False)
    pose_est = MockPoseEstimator(subj, cfg["pose"])
    sil_seg = MockSilhouetteSegmenter(subj, cfg["silhouette"])

    poses = {v: pose_est.detect(subj.views_bgr[v], v) for v in ("front", "side", "back")}
    sils = {v: sil_seg.segment(subj.views_bgr[v], poses[v], v) for v in ("front", "side", "back")}

    c_fb = calibrate_multi_view(
        subj.views_bgr["front"], poses, sils, cfg["calibration"], mode="atm_card", height_cm=172.0
    )
    assert c_fb.method_used == "height_fallback"
    assert any("Fell back" in w for w in c_fb.warnings)


def test_classical_grabcut_silhouette_backend_runs_offline() -> None:
    cfg = load_yaml_config(CFG_PATH)
    subj = create_synthetic_subject(cm_per_px=0.25, include_card=False)
    pose_est = MockPoseEstimator(subj, cfg["pose"])
    pose_f = pose_est.detect(subj.views_bgr["front"], "front")

    gc_seg = SilhouetteSegmenter(cfg["silhouette"])
    res = gc_seg.segment(subj.views_bgr["front"], pose_f, "front", method_override="grabcut")
    assert res.valid
    assert res.method_used == "grabcut"
    assert res.mask_area_px > 20_000


def test_end_to_end_pipeline_true_scale_vs_autostretch_and_outputs(tmp_path: Path) -> None:
    cfg = load_yaml_config(CFG_PATH)
    subj = create_synthetic_subject(
        height_cm=174.0,
        shoulder_cm=46.5,
        chest_w_cm=36.0,
        chest_d_cm=25.0,
        waist_w_cm=31.0,
        waist_d_cm=22.0,
        hip_w_cm=36.0,
        hip_d_cm=24.0,
        cm_per_px=0.25,
        include_card=True,
    )
    pipeline = SizeAwareTryOnPipeline(
        config_path=CFG_PATH,
        size_charts_path=CHARTS_PATH,
        pose_estimator=MockPoseEstimator(subj, cfg["pose"]),
        silhouette_segmenter=MockSilhouetteSegmenter(subj, cfg["silhouette"]),
    )

    # Run True-Scale on XS (too small) vs XL (oversized)
    res_xs, views = pipeline.run(
        front=subj.views_bgr["front"],
        side=subj.views_bgr["side"],
        back=subj.views_bgr["back"],
        garment=subj.garment_bgr,
        garment_id="tshirt_male_unisex",
        size_label="XS",
        height_cm=174.0,
        calib_mode="hybrid",
        scale_mode="true_scale",
        blend_method="feathering",
    )
    res_xl, _ = pipeline.run(
        front=subj.views_bgr["front"],
        side=subj.views_bgr["side"],
        back=subj.views_bgr["back"],
        garment=subj.garment_bgr,
        garment_id="tshirt_male_unisex",
        size_label="XL",
        height_cm=174.0,
        calib_mode="hybrid",
        scale_mode="true_scale",
        blend_method="feathering",
    )
    res_auto_xs, _ = pipeline.run(
        front=subj.views_bgr["front"],
        side=subj.views_bgr["side"],
        back=subj.views_bgr["back"],
        garment=subj.garment_bgr,
        garment_id="tshirt_male_unisex",
        size_label="XS",
        height_cm=174.0,
        calib_mode="hybrid",
        scale_mode="auto_stretch",
        blend_method="direct",
    )

    # 1. Measurement accuracy against exact synthetic ground truth
    errs = compute_ground_truth_errors(res_xs.measurements, subj.ground_truth_cm)
    assert errs["overall"]["mae_cm"] < 2.5

    # 2. Fit transparency & non-tight recommendation
    assert res_xs.fit.selected_eval.verdict == "Too Tight"
    assert res_xl.fit.selected_eval.verdict == "Oversized"
    assert res_xs.fit.recommended_size in ("M", "L")
    assert 50.0 <= res_xs.fit.confidence_pct <= 98.0

    # 3. True-Scale geometry: XL must render physically wider & longer than XS!
    assert res_xl.warp.target_width_px > res_xs.warp.target_width_px * 1.20
    assert res_xl.warp.target_length_px > res_xs.warp.target_length_px * 1.15
    # Whereas Auto-Stretch stretches XS wider than its true physical width
    assert res_auto_xs.warp.target_width_px != res_xs.warp.target_width_px

    # 4. Blending & seam energy
    assert res_xs.blend.seam_energy > 0.0
    assert res_xs.total_ms > 0.0 and res_xs.estimated_fps > 0.0

    # 5. Visualizers & JSON export + anonymization check
    viz_cfg = cfg["visualization"]
    d3 = render_multiview_diagnostics(
        views, res_xs.poses, res_xs.silhouettes, res_xs.calibration, res_xs.measurements, viz_cfg
    )
    dg = render_garment_diagnostics(res_xs.garment_seg)
    df = render_fit_overlay(res_xs, viz_cfg)
    dc = render_comparison_panel(
        res_auto_xs.blend.composite_bgr,
        res_xs.blend.composite_bgr,
        res_xs.poses["front"],
        res_xs.calibration.card_detection,
        "XS",
        res_xs.fit.selected_eval.verdict,
        viz_cfg,
    )
    assert d3.ndim == 3 and dg.ndim == 3 and df.ndim == 3 and dc.ndim == 3

    out_json = tmp_path / "metrics.json"
    payload = export_metrics_json(res_xs, out_json, ground_truth_cm=subj.ground_truth_cm)
    assert out_json.exists()
    assert payload["ground_truth_errors"]["overall"]["mae_cm"] < 2.5


def test_female_profile_and_non_tight_waist_priority() -> None:
    cfg = load_yaml_config(CFG_PATH)
    # Narrow shoulders (37 cm -> fits S shoulder) but larger waist (V2 ~ 86 cm -> tight in S!)
    subj = create_synthetic_subject(
        height_cm=160.0,
        shoulder_cm=37.0,
        chest_w_cm=30.0,
        chest_d_cm=22.0,
        waist_w_cm=30.0,
        waist_d_cm=24.0,
        hip_w_cm=33.0,
        hip_d_cm=23.0,
        cm_per_px=0.25,
        include_card=True,
    )
    pipeline = SizeAwareTryOnPipeline(
        config_path=CFG_PATH,
        size_charts_path=CHARTS_PATH,
        pose_estimator=MockPoseEstimator(subj, cfg["pose"]),
        silhouette_segmenter=MockSilhouetteSegmenter(subj, cfg["silhouette"]),
    )
    res, _ = pipeline.run(
        front=subj.views_bgr["front"],
        side=subj.views_bgr["side"],
        back=subj.views_bgr["back"],
        garment=subj.garment_bgr,
        garment_id="tshirt_female",
        height_cm=160.0,
        calib_mode="hybrid",
    )
    # Size S waist is 82 cm (< V2 ~ 85 cm), so non-tight recommender must size up to M or L!
    assert res.fit.all_sizes["S"].has_tight_zone is True
    assert res.fit.recommended_size in ("M", "L")
