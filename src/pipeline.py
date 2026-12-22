"""Top-down orchestrator for Size-Aware Local Virtual Try-On (CO3057).

Processes Front, Side, Back images and flat-lay garment strictly in-memory
(Privacy-by-Design), timing every stage for FPS/latency benchmarking.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import yaml

from .blending_module import blend_garment
from .calibration_module import calibrate_multi_view
from .contracts import (
    BlendMethod,
    CalibrationMode,
    PipelineResult,
    ScaleMode,
    ViewName,
    WarpMethod,
)
from .fit_engine import evaluate_fit, get_garment_spec, load_size_charts
from .measurement_module import compute_body_measurements
from .pose_module import PoseEstimator
from .preprocessing import load_image_in_memory, load_views_in_memory
from .segmentation_module import segment_garment
from .silhouette_module import SilhouetteSegmenter
from .warping_module import warp_garment


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class SizeAwareTryOnPipeline:
    """Modular, 100% local CPU pipeline connecting all 10 processing blocks."""

    def __init__(
        self,
        config_path: str | Path = "configs/default.yaml",
        size_charts_path: str | Path = "configs/size_charts.json",
        pose_estimator: Optional[PoseEstimator] = None,
        silhouette_segmenter: Optional[SilhouetteSegmenter] = None,
    ) -> None:
        self.cfg = load_yaml_config(config_path)
        self.charts = load_size_charts(size_charts_path)
        self.pose_estimator = pose_estimator or PoseEstimator(self.cfg["pose"])
        self.silhouette_segmenter = silhouette_segmenter or SilhouetteSegmenter(
            self.cfg["silhouette"]
        )

    def run(
        self,
        front: Union[str, Path, np.ndarray],
        side: Union[str, Path, np.ndarray],
        back: Union[str, Path, np.ndarray],
        garment: Union[str, Path, np.ndarray],
        garment_id: str = "tshirt_male_unisex",
        size_label: Optional[str] = None,
        height_cm: Optional[float] = None,
        calib_mode: Optional[CalibrationMode] = None,
        silhouette_method: Optional[str] = None,
        garment_seg_method: Optional[str] = None,
        scale_mode: Optional[ScaleMode] = None,
        warp_method: Optional[WarpMethod] = None,
        blend_method: Optional[BlendMethod] = None,
        use_color_transfer: Optional[bool] = None,
    ) -> Tuple[PipelineResult, Dict[ViewName, np.ndarray]]:
        """Execute full in-memory pipeline and return (PipelineResult, preprocessed_views)."""
        timings: Dict[str, float] = {}
        max_dim = int(self.cfg["preprocessing"].get("max_dim", 1280))

        # 1. Preprocessing (in-memory load, EXIF fix, anti-aliased resize)
        t0 = time.perf_counter()
        views_prep = load_views_in_memory(front, side, back, max_dim=max_dim)
        garment_prep = load_image_in_memory(garment, max_dim=max_dim)
        views_bgr: Dict[ViewName, np.ndarray] = {
            "front": views_prep["front"].bgr,
            "side": views_prep["side"].bgr,
            "back": views_prep["back"].bgr,
        }
        timings["preprocessing"] = (time.perf_counter() - t0) * 1000.0

        # 2. Pose estimation on Front, Side, Back
        t0 = time.perf_counter()
        poses = {
            v: self.pose_estimator.detect(views_bgr[v], view=v)
            for v in ("front", "side", "back")
        }
        timings["pose_3views"] = (time.perf_counter() - t0) * 1000.0

        # 3. Silhouette segmentation + Morphology on Front, Side, Back
        t0 = time.perf_counter()
        silhouettes = {
            v: self.silhouette_segmenter.segment(
                views_bgr[v], poses[v], view=v, method_override=silhouette_method
            )
            for v in ("front", "side", "back")
        }
        timings["silhouette_3views"] = (time.perf_counter() - t0) * 1000.0

        # 4. Dual / Hybrid Calibration (Subject-first Wrist-ROI ATM card + Height propagation)
        t0 = time.perf_counter()
        calibration = calibrate_multi_view(
            front_bgr=views_bgr["front"],
            poses=poses,
            silhouettes=silhouettes,
            calib_cfg=self.cfg["calibration"],
            mode=calib_mode,
            height_cm=height_cm,
            use_clahe=bool(self.cfg["preprocessing"].get("enable_clahe_for_card", True)),
            front_full_res_bgr=views_prep["front"].full_res_bgr,
            front_scale_applied=views_prep["front"].scale_applied,
        )
        timings["calibration"] = (time.perf_counter() - t0) * 1000.0

        # 5. Multi-view body measurement (Shoulder/Back, V1, V2, V3, Torso)
        t0 = time.perf_counter()
        measurements = compute_body_measurements(
            poses=poses,
            silhouettes=silhouettes,
            calibration=calibration,
            pose_cfg=self.cfg["pose"],
            meas_cfg=self.cfg["measurement"],
        )
        timings["measurement"] = (time.perf_counter() - t0) * 1000.0

        # 6. Garment flat-lay segmentation + anchor detection
        t0 = time.perf_counter()
        anchor_ratios = self.charts[garment_id].get("anchor_ratios", {})
        garment_seg = segment_garment(
            garment_img=garment_prep,
            seg_cfg=self.cfg["garment_segmentation"],
            anchor_ratios=anchor_ratios,
            method_override=garment_seg_method,
        )
        timings["garment_segmentation"] = (time.perf_counter() - t0) * 1000.0

        # 7. Fit Engine (score XS..XL, recommend size + Confidence %)
        t0 = time.perf_counter()
        fit = evaluate_fit(
            measurements=measurements,
            calibration=calibration,
            poses=poses,
            charts=self.charts,
            garment_id=garment_id,
            selected_size=size_label or "M",
            fit_cfg=self.cfg["fit_engine"],
        )
        # If user did not force a specific size, preview the recommended size
        effective_size = size_label.upper() if size_label else fit.recommended_size
        if effective_size != fit.selected_size:
            fit = evaluate_fit(
                measurements=measurements,
                calibration=calibration,
                poses=poses,
                charts=self.charts,
                garment_id=garment_id,
                selected_size=effective_size,
                fit_cfg=self.cfg["fit_engine"],
            )
        spec = get_garment_spec(self.charts, garment_id, fit.selected_size)
        timings["fit_engine"] = (time.perf_counter() - t0) * 1000.0

        # 8. Geometric warping (true_scale vs auto_stretch)
        t0 = time.perf_counter()
        warp = warp_garment(
            person_front_bgr=views_bgr["front"],
            pose_front=poses["front"],
            calibration=calibration,
            measurements=measurements,
            garment_seg=garment_seg,
            garment_spec=spec,
            warp_cfg=self.cfg["warping"],
            scale_mode_override=scale_mode,
            method_override=warp_method,
        )
        timings["warping"] = (time.perf_counter() - t0) * 1000.0

        # 9. Blending & Seam Energy
        t0 = time.perf_counter()
        blend = blend_garment(
            person_front_bgr=views_bgr["front"],
            warp=warp,
            blend_cfg=self.cfg["blending"],
            method_override=blend_method,
            use_color_transfer_override=use_color_transfer,
        )
        timings["blending"] = (time.perf_counter() - t0) * 1000.0

        total_ms = float(sum(timings.values()))
        estimated_fps = 1000.0 / max(1e-3, total_ms)

        result = PipelineResult(
            poses=poses,
            silhouettes=silhouettes,
            calibration=calibration,
            measurements=measurements,
            garment_seg=garment_seg,
            fit=fit,
            warp=warp,
            blend=blend,
            stage_timings_ms=timings,
            total_ms=total_ms,
            estimated_fps=estimated_fps,
            metadata={"garment_id": garment_id, "selected_size": fit.selected_size},
        )
        return result, views_bgr
