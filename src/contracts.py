"""Shared data contracts (dataclasses) for all pipeline modules.

All images travel through the pipeline as in-memory NumPy arrays (BGR uint8)
so raw user images are never written to disk (Privacy-by-Design).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

ViewName = Literal["front", "side", "back"]
CalibrationMode = Literal["atm_card", "height", "hybrid"]
FitVerdict = Literal["Too Tight", "Slim Fit", "Regular Fit", "Oversized"]
ScaleMode = Literal["true_scale", "auto_stretch"]
WarpMethod = Literal["affine", "homography", "delaunay"]
BlendMethod = Literal["direct", "feathering", "pyramid", "poisson"]


@dataclass
class PreprocessedImage:
    """Normalized image loaded in-memory with resize metadata."""

    bgr: np.ndarray
    alpha: Optional[np.ndarray] = None  # Present if input was RGBA PNG
    full_res_bgr: Optional[np.ndarray] = None  # Original full-res BGR kept in-memory for high-res card ROI
    original_shape: Tuple[int, int] = (0, 0)  # (H, W)
    scale_applied: float = 1.0
    source_format: str = "unknown"


@dataclass
class PoseResult:
    """2D skeletal keypoints and pixel-space geometric landmarks for one view."""

    view: ViewName
    keypoints: np.ndarray  # Shape (17, 3) -> [x, y, confidence]
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    shoulder_width_px: float
    hip_width_px: float
    torso_height_px: float
    body_height_px: float
    head_top_y: float
    foot_bottom_y: float
    shoulder_mid: Tuple[float, float]
    hip_mid: Tuple[float, float]
    shoulder_angle_deg: float
    mean_keypoint_conf: float
    is_full_body: bool
    valid: bool = True
    warnings: List[str] = field(default_factory=list)


@dataclass
class SilhouetteResult:
    """Binary person foreground mask for one view."""

    view: ViewName
    raw_mask: np.ndarray  # uint8 (0 or 255)
    clean_mask: np.ndarray  # uint8 (0 or 255) after Morphology
    method_used: str  # "yolo_seg" or "grabcut"
    mask_area_px: int
    top_y: int
    bottom_y: int
    valid: bool = True
    warnings: List[str] = field(default_factory=list)


@dataclass
class CardDetection:
    """Detected ISO/IEC 7810 ID-1 reference card (8.56 cm x 5.398 cm)."""

    quad: np.ndarray  # Shape (4, 2) float32 ordered corners [TL, TR, BR, BL]
    long_side_px: float
    short_side_px: float
    aspect_ratio: float
    extent: float
    solidity: float
    score: float
    cm_per_px: float


@dataclass
class CalibrationResult:
    """Per-view pixel-to-cm scale calibration and cross-check diagnostics."""

    cm_per_px_by_view: Dict[ViewName, float]
    estimated_height_cm: float
    method_used: str  # "atm_card", "height", "hybrid", "height_fallback"
    card_detection: Optional[CardDetection] = None
    card_cm_per_px: Optional[float] = None
    height_cm_per_px: Optional[float] = None
    discrepancy_pct: Optional[float] = None
    confidence: float = 0.0  # [0, 1]
    warnings: List[str] = field(default_factory=list)


@dataclass
class ScanlineSpan:
    """Horizontal body width/depth span measured on a silhouette mask."""

    y: int
    x_left: int
    x_right: int
    width_px: float
    width_cm: float


@dataclass
class BodyMeasurements:
    """Multi-view body measurements (cm) derived from Front, Side, and Back."""

    height_cm: float
    front_shoulder_cm: float
    back_shoulder_cm: float
    effective_shoulder_cm: float
    torso_length_cm: float
    chest_width_cm: float
    chest_depth_cm: float
    v1_chest_cm: float
    waist_width_cm: float
    waist_depth_cm: float
    v2_waist_cm: float
    hip_width_cm: float
    hip_depth_cm: float
    v3_hip_cm: float
    front_back_consistency_pct: float
    measurement_confidence: float  # [0, 1]
    scanlines: Dict[ViewName, Dict[str, ScanlineSpan]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


@dataclass
class GarmentSpec:
    """Physical size specification (cm) for one garment size."""

    garment_id: str
    garment_name: str
    profile: str  # "male_unisex" | "female"
    size_label: str  # "XS" | "S" | "M" | "L" | "XL"
    shoulder_cm: float
    chest_cm: float
    waist_cm: float
    length_cm: float


@dataclass
class GarmentSegResult:
    """Segmented flat-lay garment image, mask, and anchor landmarks."""

    bgr: np.ndarray
    raw_mask: np.ndarray  # uint8 (0 or 255)
    clean_mask: np.ndarray  # uint8 (0 or 255)
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    garment_shoulder_px: float
    garment_chest_px: float
    garment_waist_px: float
    garment_length_px: float
    anchors: Dict[str, Tuple[float, float]]  # left_shoulder, right_shoulder, collar, left_hem, right_hem, chest_left, chest_right
    method_used: str


@dataclass
class ZoneFitDetail:
    """Per-zone fit comparison between garment (cm) and body (cm)."""

    zone: str  # "shoulder" | "chest" | "waist" | "length"
    body_cm: float
    garment_cm: float
    diff_cm: float
    ratio: float
    status: FitVerdict


@dataclass
class SizeScore:
    """Fit evaluation for a single candidate size (XS..XL)."""

    size_label: str
    verdict: FitVerdict
    penalty: float
    has_tight_zone: bool
    zones: Dict[str, ZoneFitDetail]
    note: str


@dataclass
class FitAssessment:
    """Overall size recommendation and detailed evaluation for selected size."""

    selected_size: str
    recommended_size: str
    selected_eval: SizeScore
    all_sizes: Dict[str, SizeScore]
    confidence_pct: float  # 0..100
    confidence_breakdown: Dict[str, float]
    summary_text: str


@dataclass
class WarpResult:
    """Warped garment aligned onto the front person image."""

    warped_bgr: np.ndarray
    warped_mask: np.ndarray  # uint8 (0 or 255)
    scale_mode: ScaleMode
    warp_method: WarpMethod
    src_points: np.ndarray  # Shape (N, 2)
    dst_points: np.ndarray  # Shape (N, 2)
    target_width_px: float
    target_length_px: float
    alignment_error_px: float


@dataclass
class BlendResult:
    """Composited try-on image and quantitative boundary seam energy."""

    composite_bgr: np.ndarray
    method: BlendMethod
    use_color_transfer: bool
    seam_energy: float


@dataclass
class PipelineResult:
    """Complete in-memory output of one end-to-end Size-Aware VTON run."""

    poses: Dict[ViewName, PoseResult]
    silhouettes: Dict[ViewName, SilhouetteResult]
    calibration: CalibrationResult
    measurements: BodyMeasurements
    garment_seg: GarmentSegResult
    fit: FitAssessment
    warp: WarpResult
    blend: BlendResult
    stage_timings_ms: Dict[str, float]
    total_ms: float
    estimated_fps: float
    metadata: Dict[str, Any] = field(default_factory=dict)
