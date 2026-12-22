"""Pose estimation module using lightweight YOLOv8n-pose on CPU (CO3057 Chap 13).

Extracts 17 COCO keypoints and computes pixel-space anthropometric landmarks
for Front, Side, and Back views.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .contracts import PoseResult, ViewName

# COCO 17-keypoint indices
KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16

COCO_SKELETON_EDGES: List[Tuple[int, int]] = [
    (KP_NOSE, KP_L_EYE),
    (KP_NOSE, KP_R_EYE),
    (KP_L_EYE, KP_L_EAR),
    (KP_R_EYE, KP_R_EAR),
    (KP_L_SHOULDER, KP_R_SHOULDER),
    (KP_L_SHOULDER, KP_L_ELBOW),
    (KP_L_ELBOW, KP_L_WRIST),
    (KP_R_SHOULDER, KP_R_ELBOW),
    (KP_R_ELBOW, KP_R_WRIST),
    (KP_L_SHOULDER, KP_L_HIP),
    (KP_R_SHOULDER, KP_R_HIP),
    (KP_L_HIP, KP_R_HIP),
    (KP_L_HIP, KP_L_KNEE),
    (KP_L_KNEE, KP_L_ANKLE),
    (KP_R_HIP, KP_R_KNEE),
    (KP_R_KNEE, KP_R_ANKLE),
]


def _midpoint_from_indices(
    kps: np.ndarray, indices: List[int], conf_thr: float
) -> Optional[Tuple[float, float]]:
    pts = [kps[i, :2] for i in indices if kps[i, 2] >= conf_thr]
    if not pts:
        # Fallback to highest-confidence keypoint among the group
        best_i = max(indices, key=lambda idx: float(kps[idx, 2]))
        if kps[best_i, 2] > 0.05:
            return float(kps[best_i, 0]), float(kps[best_i, 1])
        return None
    arr = np.mean(pts, axis=0)
    return float(arr[0]), float(arr[1])


def build_pose_result_from_keypoints(
    view: ViewName,
    keypoints: np.ndarray,
    bbox: Tuple[int, int, int, int],
    img_shape: Tuple[int, int],
    pose_cfg: Dict[str, Any],
) -> PoseResult:
    """Convert raw (17, 3) keypoints into structured pixel-space body landmarks."""
    kps = np.asarray(keypoints, dtype=np.float32).reshape(17, 3)
    h, w = img_shape[:2]
    conf_thr = float(pose_cfg.get("conf_threshold", 0.35))
    head_top_ratio = float(pose_cfg.get("head_top_ratio", 0.65))
    foot_bottom_ratio = float(pose_cfg.get("foot_bottom_ratio", 0.04))

    warnings: List[str] = []

    sh_mid = _midpoint_from_indices(kps, [KP_L_SHOULDER, KP_R_SHOULDER], conf_thr)
    hip_mid = _midpoint_from_indices(kps, [KP_L_HIP, KP_R_HIP], conf_thr)

    if sh_mid is None or hip_mid is None:
        return PoseResult(
            view=view,
            keypoints=kps,
            bbox=bbox,
            shoulder_width_px=0.0,
            hip_width_px=0.0,
            torso_height_px=0.0,
            body_height_px=0.0,
            head_top_y=float(bbox[1]),
            foot_bottom_y=float(bbox[3]),
            shoulder_mid=(w * 0.5, h * 0.25),
            hip_mid=(w * 0.5, h * 0.55),
            shoulder_angle_deg=0.0,
            mean_keypoint_conf=float(np.mean(kps[:, 2])),
            is_full_body=False,
            valid=False,
            warnings=[f"{view}: missing shoulder or hip keypoints"],
        )

    l_sh, r_sh = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER]
    l_hip, r_hip = kps[KP_L_HIP], kps[KP_R_HIP]

    shoulder_width_px = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
    hip_width_px = float(np.linalg.norm(l_hip[:2] - r_hip[:2]))
    torso_height_px = float(
        math.hypot(hip_mid[0] - sh_mid[0], hip_mid[1] - sh_mid[1])
    )

    # Order left/right in image-x coordinates so upright shoulder tilt stays near 0 deg
    if l_sh[0] <= r_sh[0]:
        left_pt, right_pt = l_sh[:2], r_sh[:2]
    else:
        left_pt, right_pt = r_sh[:2], l_sh[:2]
    dx = float(right_pt[0] - left_pt[0])
    dy = float(right_pt[1] - left_pt[1])
    shoulder_angle_deg = math.degrees(math.atan2(dy, dx)) if abs(dx) > 1e-3 else 0.0

    # Estimate true head top above eyes/ears/nose
    head_ref = _midpoint_from_indices(
        kps, [KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR, KP_NOSE], conf_thr
    )
    if head_ref is not None:
        neck_to_eye = max(10.0, sh_mid[1] - head_ref[1])
        head_top_y = max(0.0, head_ref[1] - head_top_ratio * neck_to_eye)
    else:
        head_top_y = float(bbox[1])
        warnings.append(f"{view}: head keypoints low confidence; used bbox top")

    # Estimate foot sole below ankles
    ankles_visible = [
        kps[i] for i in (KP_L_ANKLE, KP_R_ANKLE) if kps[i, 2] >= conf_thr
    ]
    if ankles_visible:
        is_full_body = True
        ankle_y = float(max(pt[1] for pt in ankles_visible))
        approx_span = max(1.0, ankle_y - head_top_y)
        foot_bottom_y = min(float(h - 1), ankle_y + foot_bottom_ratio * approx_span)
    else:
        is_full_body = False
        foot_bottom_y = float(bbox[3])
        warnings.append(f"{view}: ankles not confidently detected (not full-body)")

    body_height_px = max(1.0, foot_bottom_y - head_top_y)

    # Confidence over key body joints
    core_indices = [KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP, KP_L_ANKLE, KP_R_ANKLE]
    mean_conf = float(np.mean(kps[core_indices, 2]))

    return PoseResult(
        view=view,
        keypoints=kps,
        bbox=bbox,
        shoulder_width_px=shoulder_width_px,
        hip_width_px=hip_width_px,
        torso_height_px=torso_height_px,
        body_height_px=body_height_px,
        head_top_y=head_top_y,
        foot_bottom_y=foot_bottom_y,
        shoulder_mid=sh_mid,
        hip_mid=hip_mid,
        shoulder_angle_deg=shoulder_angle_deg,
        mean_keypoint_conf=mean_conf,
        is_full_body=is_full_body,
        valid=True,
        warnings=warnings,
    )


class PoseEstimator:
    """Wrapper around Ultralytics YOLOv8n-pose running 100% locally on CPU."""

    def __init__(self, pose_cfg: Dict[str, Any]) -> None:
        self.cfg = pose_cfg
        self.model_name = str(pose_cfg.get("model_name", "yolov8n-pose.pt"))
        self.device = str(pose_cfg.get("device", "cpu"))
        self._model = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for PoseEstimator. "
                    "Install it locally via: pip install ultralytics"
                ) from exc
            self._model = YOLO(self.model_name)
        return self._model

    def detect(self, bgr: np.ndarray, view: ViewName) -> PoseResult:
        """Detect the primary subject's 17 COCO keypoints in a single BGR image."""
        model = self._load_model()
        results = model.predict(
            source=bgr,
            device=self.device,
            verbose=False,
        )
        h, w = bgr.shape[:2]
        if not results or results[0].keypoints is None or len(results[0].boxes) == 0:
            return build_pose_result_from_keypoints(
                view=view,
                keypoints=np.zeros((17, 3), dtype=np.float32),
                bbox=(0, 0, w - 1, h - 1),
                img_shape=(h, w),
                pose_cfg=self.cfg,
            )

        res = results[0]
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        # Choose primary subject: large foreground person nearest the horizontal frame center
        areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (
            boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        )
        cx_boxes = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
        center_dist = np.abs(cx_boxes - 0.5 * w) / max(1.0, float(w))
        scores = areas * (1.0 - 0.6 * center_dist)
        best_idx = int(np.argmax(scores))

        x1, y1, x2, y2 = [int(round(v)) for v in boxes_xyxy[best_idx]]
        bbox = (max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2))

        kps_xy = res.keypoints.xy[best_idx].cpu().numpy()
        if res.keypoints.conf is not None:
            kps_conf = res.keypoints.conf[best_idx].cpu().numpy()[:, None]
        else:
            kps_conf = np.ones((17, 1), dtype=np.float32)
        kps = np.hstack([kps_xy, kps_conf]).astype(np.float32)

        return build_pose_result_from_keypoints(
            view=view,
            keypoints=kps,
            bbox=bbox,
            img_shape=(h, w),
            pose_cfg=self.cfg,
        )
