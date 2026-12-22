"""Phase 2 unit & end-to-end verification tests for Size-Aware Local Virtual Try-On.

Covers:
  - All 3 geometric warping methods ("affine", "homography", "delaunay") across
    "true_scale" and "auto_stretch", monotonic XS..XL scaling, zero cracks/holes,
    and sub-pixel anchor alignment (< 1e-3 px).
  - All 4 compositing/blending methods ("direct", "feathering", "pyramid", "poisson")
    with and without Reinhard CIE Lab color transfer, including odd image dimensions
    and border-touching masks, plus Seam Energy reduction vs. direct paste.
  - End-to-end SizeAwareTryOnPipeline execution with Phase 2 combinations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blending_module import (
    blend_garment,
    compute_seam_energy,
    reinhard_color_transfer,
)
from src.calibration_module import calibrate_multi_view
from src.contracts import WarpResult
from src.eval_module import export_metrics_json
from src.fit_engine import get_garment_spec, load_size_charts
from src.measurement_module import compute_body_measurements
from src.pipeline import SizeAwareTryOnPipeline, load_yaml_config
from src.preprocessing import load_image_in_memory
from src.segmentation_module import segment_garment
from src.silhouette_module import fill_binary_holes
from src.warping_module import warp_garment
from tests.synthetic_factory import (
    MockPoseEstimator,
    MockSilhouetteSegmenter,
    create_synthetic_subject,
)

CFG_PATH = REPO_ROOT / "configs" / "default.yaml"
CHARTS_PATH = REPO_ROOT / "configs" / "size_charts.json"


def _build_synthetic_warp_context():
    """Prepare calibrated poses, measurements, and segmented garment for warp tests."""
    cfg = load_yaml_config(CFG_PATH)
    charts = load_size_charts(CHARTS_PATH)
    subj = create_synthetic_subject(
        height_cm=174.0,
        shoulder_cm=46.0,
        chest_w_cm=35.0,
        chest_d_cm=24.0,
        waist_w_cm=30.0,
        waist_d_cm=21.0,
        hip_w_cm=35.5,
        hip_d_cm=23.5,
        cm_per_px=0.25,
        include_card=True,
    )
    pose_est = MockPoseEstimator(subj, cfg["pose"])
    sil_seg = MockSilhouetteSegmenter(subj, cfg["silhouette"])
    poses = {v: pose_est.detect(subj.views_bgr[v], v) for v in ("front", "side", "back")}
    sils = {v: sil_seg.segment(subj.views_bgr[v], poses[v], v) for v in ("front", "side", "back")}
    calib = calibrate_multi_view(
        front_bgr=subj.views_bgr["front"],
        poses=poses,
        silhouettes=sils,
        calib_cfg=cfg["calibration"],
        mode="hybrid",
        height_cm=174.0,
    )
    meas = compute_body_measurements(
        poses=poses,
        silhouettes=sils,
        calibration=calib,
        pose_cfg=cfg["pose"],
        meas_cfg=cfg["measurement"],
    )
    g_prep = load_image_in_memory(subj.garment_bgr, max_dim=1280)
    g_seg = segment_garment(
        g_prep,
        cfg["garment_segmentation"],
        anchor_ratios=charts["tshirt_male_unisex"]["anchor_ratios"],
    )
    return cfg, charts, subj, poses, sils, calib, meas, g_seg


def _count_interior_holes(mask_u8: np.ndarray) -> int:
    """Count pixels belonging to enclosed interior cracks/holes inside a binary mask."""
    bin_mask = (mask_u8 > 127).astype(np.uint8) * 255
    filled = fill_binary_holes(bin_mask)
    diff = cv2.subtract(filled, bin_mask)
    return int(np.count_nonzero(diff))


@pytest.mark.parametrize("warp_method", ["affine", "homography", "delaunay"])
def test_warp_methods_true_scale_monotonic_and_zero_holes(warp_method: str) -> None:
    cfg, charts, subj, poses, _, calib, meas, g_seg = _build_synthetic_warp_context()
    expected_n_pts = {"affine": 3, "homography": 4, "delaunay": 14}[warp_method]

    prev_w = -1.0
    prev_len = -1.0
    prev_area = -1
    results_by_size = {}

    for size_label in ("XS", "S", "M", "L", "XL"):
        spec = get_garment_spec(charts, "tshirt_male_unisex", size_label)
        res = warp_garment(
            person_front_bgr=subj.views_bgr["front"],
            pose_front=poses["front"],
            calibration=calib,
            measurements=meas,
            garment_seg=g_seg,
            garment_spec=spec,
            warp_cfg=cfg["warping"],
            scale_mode_override="true_scale",
            method_override=warp_method,
        )
        results_by_size[size_label] = res
        area = int(np.count_nonzero(res.warped_mask > 127))

        assert res.warp_method == warp_method
        assert res.scale_mode == "true_scale"
        assert res.src_points.shape == (expected_n_pts, 2)
        assert res.dst_points.shape == (expected_n_pts, 2)
        assert res.warped_bgr.shape == subj.views_bgr["front"].shape
        assert res.warped_mask.shape == subj.views_bgr["front"].shape[:2]
        assert res.alignment_error_px < 1e-3
        assert _count_interior_holes(res.warped_mask) == 0, (
            f"{warp_method} true_scale size {size_label} produced cracks/holes!"
        )
        assert area > 10_000

        # Strictly monotonic physical growth from XS -> S -> M -> L -> XL
        assert res.target_width_px > prev_w
        assert res.target_length_px > prev_len
        assert area > prev_area
        prev_w = res.target_width_px
        prev_len = res.target_length_px
        prev_area = area

    # Verify substantial physical ratio between XL and XS
    assert results_by_size["XL"].target_width_px > results_by_size["XS"].target_width_px * 1.20
    assert results_by_size["XL"].target_length_px > results_by_size["XS"].target_length_px * 1.15


@pytest.mark.parametrize("warp_method", ["affine", "homography", "delaunay"])
def test_warp_methods_auto_stretch_size_invariance_and_zero_holes(warp_method: str) -> None:
    cfg, charts, subj, poses, _, calib, meas, g_seg = _build_synthetic_warp_context()

    res_xs = warp_garment(
        person_front_bgr=subj.views_bgr["front"],
        pose_front=poses["front"],
        calibration=calib,
        measurements=meas,
        garment_seg=g_seg,
        garment_spec=get_garment_spec(charts, "tshirt_male_unisex", "XS"),
        warp_cfg=cfg["warping"],
        scale_mode_override="auto_stretch",
        method_override=warp_method,
    )
    res_xl = warp_garment(
        person_front_bgr=subj.views_bgr["front"],
        pose_front=poses["front"],
        calibration=calib,
        measurements=meas,
        garment_seg=g_seg,
        garment_spec=get_garment_spec(charts, "tshirt_male_unisex", "XL"),
        warp_cfg=cfg["warping"],
        scale_mode_override="auto_stretch",
        method_override=warp_method,
    )

    for res in (res_xs, res_xl):
        assert res.warp_method == warp_method
        assert res.scale_mode == "auto_stretch"
        assert res.alignment_error_px < 1e-3
        assert _count_interior_holes(res.warped_mask) == 0
        assert int(np.count_nonzero(res.warped_mask > 127)) > 10_000

    # Auto-stretch collapses XS and XL to the same body-fitted width & length
    assert pytest.approx(res_xs.target_width_px, rel=1e-4) == res_xl.target_width_px
    assert pytest.approx(res_xs.target_length_px, rel=1e-4) == res_xl.target_length_px


@pytest.mark.parametrize("blend_method", ["direct", "feathering", "pyramid", "poisson"])
@pytest.mark.parametrize("use_color_transfer", [False, True])
def test_blend_methods_standard_and_color_transfer(
    blend_method: str, use_color_transfer: bool
) -> None:
    cfg, charts, subj, poses, _, calib, meas, g_seg = _build_synthetic_warp_context()
    spec_m = get_garment_spec(charts, "tshirt_male_unisex", "M")
    warp_res = warp_garment(
        person_front_bgr=subj.views_bgr["front"],
        pose_front=poses["front"],
        calibration=calib,
        measurements=meas,
        garment_seg=g_seg,
        garment_spec=spec_m,
        warp_cfg=cfg["warping"],
        scale_mode_override="true_scale",
        method_override="delaunay",
    )

    res = blend_garment(
        person_front_bgr=subj.views_bgr["front"],
        warp=warp_res,
        blend_cfg=cfg["blending"],
        method_override=blend_method,
        use_color_transfer_override=use_color_transfer,
    )
    assert res.method == blend_method
    assert res.use_color_transfer is use_color_transfer
    assert res.composite_bgr.shape == subj.views_bgr["front"].shape
    assert res.composite_bgr.dtype == np.uint8
    assert np.isfinite(res.seam_energy) and res.seam_energy >= 0.0


def test_blend_seam_energy_decreases_from_direct_to_pyramid_and_poisson() -> None:
    """Verify seam energy drops significantly when moving from direct paste to pyramid/poisson."""
    h, w = 260, 220
    # Smooth bright background with subtle vertical lighting gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.stack(
        [
            np.clip(210 - 0.15 * yy, 0, 255),
            np.clip(205 - 0.10 * xx, 0, 255),
            np.clip(195 - 0.05 * yy, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    # Contrasting foreground patch inside a centered torso-like mask
    fg = np.zeros_like(bg)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (55, 50), (165, 210), 255, -1)
    fg[mask > 0] = (140, 75, 45)

    warp_stub = WarpResult(
        warped_bgr=fg,
        warped_mask=mask,
        scale_mode="true_scale",
        warp_method="delaunay",
        src_points=np.zeros((3, 2), dtype=np.float32),
        dst_points=np.zeros((3, 2), dtype=np.float32),
        target_width_px=110.0,
        target_length_px=160.0,
        alignment_error_px=0.0,
    )
    blend_cfg = {"feather_radius_px": 9, "pyramid_levels": 4, "color_transfer_strength": 0.35}

    e_direct = blend_garment(bg, warp_stub, blend_cfg, method_override="direct", use_color_transfer_override=False).seam_energy
    e_feather = blend_garment(bg, warp_stub, blend_cfg, method_override="feathering", use_color_transfer_override=False).seam_energy
    e_pyramid = blend_garment(bg, warp_stub, blend_cfg, method_override="pyramid", use_color_transfer_override=False).seam_energy
    e_poisson = blend_garment(bg, warp_stub, blend_cfg, method_override="poisson", use_color_transfer_override=False).seam_energy

    assert e_direct > 50.0
    assert e_feather < e_direct
    assert e_pyramid < e_direct
    assert e_poisson < e_direct
    assert e_poisson < e_feather


@pytest.mark.parametrize("blend_method", ["direct", "feathering", "pyramid", "poisson"])
@pytest.mark.parametrize("use_color_transfer", [False, True])
def test_blend_odd_dimensions_and_border_touching_mask(
    blend_method: str, use_color_transfer: bool
) -> None:
    """Stress-test odd image dimensions (253x197) and masks touching all 4 image borders."""
    h, w = 253, 197
    rng = np.random.default_rng(42)
    bg = rng.integers(140, 210, size=(h, w, 3), dtype=np.uint8)
    fg = rng.integers(40, 120, size=(h, w, 3), dtype=np.uint8)

    # Mask intentionally touches top (y=0), bottom (y=h-1), left (x=0), right (x=w-1)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[0:h, 0:w] = 255
    mask[0:30, 0:30] = 0
    mask[-30:, -30:] = 0

    warp_stub = WarpResult(
        warped_bgr=fg,
        warped_mask=mask,
        scale_mode="true_scale",
        warp_method="homography",
        src_points=np.zeros((4, 2), dtype=np.float32),
        dst_points=np.zeros((4, 2), dtype=np.float32),
        target_width_px=float(w),
        target_length_px=float(h),
        alignment_error_px=0.0,
    )
    blend_cfg = {"feather_radius_px": 9, "pyramid_levels": 5, "color_transfer_strength": 0.35}

    res = blend_garment(
        person_front_bgr=bg,
        warp=warp_stub,
        blend_cfg=blend_cfg,
        method_override=blend_method,
        use_color_transfer_override=use_color_transfer,
    )
    assert res.composite_bgr.shape == (h, w, 3)
    assert res.composite_bgr.dtype == np.uint8
    assert np.isfinite(res.seam_energy)


def test_reinhard_color_transfer_adjusts_luminance_and_handles_edge_cases() -> None:
    h, w = 120, 120
    # Dark source garment placed over bright target background
    src = np.full((h, w, 3), (70, 50, 35), dtype=np.uint8)
    tgt = np.full((h, w, 3), (220, 215, 205), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (30, 30), (90, 90), 255, -1)

    out = reinhard_color_transfer(src, tgt, mask, strength=0.35)
    assert out.shape == src.shape and out.dtype == np.uint8
    # Interior should brighten toward target luminance while outside mask stays unchanged
    assert float(np.mean(out[mask > 0])) > float(np.mean(src[mask > 0])) + 10.0
    assert np.array_equal(out[mask == 0], src[mask == 0])

    # Zero strength and empty mask return unmodified copy
    assert np.array_equal(reinhard_color_transfer(src, tgt, mask, strength=0.0), src)
    assert np.array_equal(reinhard_color_transfer(src, tgt, np.zeros_like(mask), strength=0.5), src)


@pytest.mark.parametrize(
    "warp_method,blend_method,use_ct",
    [
        ("delaunay", "pyramid", True),
        ("homography", "poisson", False),
        ("homography", "poisson", True),
        ("delaunay", "feathering", True),
    ],
)
def test_end_to_end_pipeline_phase2_combinations(
    tmp_path: Path, warp_method: str, blend_method: str, use_ct: bool
) -> None:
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

    res_direct, _ = pipeline.run(
        front=subj.views_bgr["front"],
        side=subj.views_bgr["side"],
        back=subj.views_bgr["back"],
        garment=subj.garment_bgr,
        garment_id="tshirt_male_unisex",
        size_label="M",
        height_cm=174.0,
        calib_mode="hybrid",
        scale_mode="true_scale",
        warp_method=warp_method,
        blend_method="direct",
        use_color_transfer=False,
    )

    res, views = pipeline.run(
        front=subj.views_bgr["front"],
        side=subj.views_bgr["side"],
        back=subj.views_bgr["back"],
        garment=subj.garment_bgr,
        garment_id="tshirt_male_unisex",
        size_label="M",
        height_cm=174.0,
        calib_mode="hybrid",
        scale_mode="true_scale",
        warp_method=warp_method,
        blend_method=blend_method,
        use_color_transfer=use_ct,
    )

    assert res.warp.warp_method == warp_method
    assert res.warp.alignment_error_px < 1e-3
    assert _count_interior_holes(res.warp.warped_mask) == 0
    assert res.blend.method == blend_method
    assert res.blend.use_color_transfer is use_ct
    assert res.blend.composite_bgr.shape == views["front"].shape
    assert res.blend.seam_energy < res_direct.blend.seam_energy
    assert res.total_ms > 0.0 and res.estimated_fps > 0.0

    # Verify JSON serialization works cleanly for Phase 2 runs
    out_json = tmp_path / f"metrics_{warp_method}_{blend_method}_{use_ct}.json"
    payload = export_metrics_json(res, out_json, ground_truth_cm=subj.ground_truth_cm)
    assert out_json.exists()
    assert payload["rendering"]["warp_method"] == warp_method
    assert payload["rendering"]["blend_method"] == blend_method
    assert payload["ground_truth_errors"]["overall"]["mae_cm"] < 2.5
