"""Synthetic geometrically exact test generator for offline Phase 1 verification.

Generates synthetic Front, Side, and Back person images with known cm/px scale,
known shoulder/chest/waist/hip widths & depths, an ISO/IEC 7810 ID-1 card
(8.56 cm x 5.398 cm) on the Front view, and a flat-lay T-shirt image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from src.contracts import PoseResult, SilhouetteResult, ViewName
from src.measurement_module import ramanujan_ellipse_circumference
from src.pose_module import (
    KP_L_ANKLE,
    KP_L_EAR,
    KP_L_ELBOW,
    KP_L_EYE,
    KP_L_HIP,
    KP_L_KNEE,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_NOSE,
    KP_R_ANKLE,
    KP_R_EAR,
    KP_R_ELBOW,
    KP_R_EYE,
    KP_R_HIP,
    KP_R_KNEE,
    KP_R_SHOULDER,
    KP_R_WRIST,
    build_pose_result_from_keypoints,
)
from src.silhouette_module import build_silhouette_result


@dataclass
class SyntheticSubject:
    views_bgr: Dict[ViewName, np.ndarray]
    true_masks: Dict[ViewName, np.ndarray]
    true_keypoints: Dict[ViewName, np.ndarray]
    true_bboxes: Dict[ViewName, Tuple[int, int, int, int]]
    garment_bgr: np.ndarray
    cm_per_px: float
    ground_truth_cm: Dict[str, float]


def create_synthetic_subject(
    height_cm: float = 172.0,
    shoulder_cm: float = 45.0,
    chest_w_cm: float = 34.0,
    chest_d_cm: float = 24.0,
    waist_w_cm: float = 29.0,
    waist_d_cm: float = 21.0,
    hip_w_cm: float = 35.0,
    hip_d_cm: float = 23.0,
    cm_per_px: float = 0.25,  # 4 px per cm -> 172 cm = 688 px tall
    include_card: bool = True,
) -> SyntheticSubject:
    """Render geometrically accurate Front/Side/Back views + flat-lay T-shirt."""
    img_h, img_w = 900, 540
    cx = img_w // 2

    def cm2px(val: float) -> float:
        return val / cm_per_px

    h_px = cm2px(height_cm)
    top_y = int(round((img_h - h_px) * 0.5))
    bot_y = int(round(top_y + h_px))

    # Anthropometric vertical positions
    head_r = int(round(0.065 * h_px))
    head_cy = top_y + head_r
    sh_y = top_y + int(round(0.18 * h_px))
    torso_len_cm = 0.32 * height_cm
    hip_y = sh_y + int(round(cm2px(torso_len_cm)))
    knee_y = hip_y + int(round(0.24 * h_px))
    ankle_y = bot_y - int(round(0.04 * h_px))

    chest_y = int(round(sh_y + 0.24 * (hip_y - sh_y)))
    waist_y = int(round(sh_y + 0.68 * (hip_y - sh_y)))

    views_bgr: Dict[ViewName, np.ndarray] = {}
    true_masks: Dict[ViewName, np.ndarray] = {}
    true_kps: Dict[ViewName, np.ndarray] = {}
    true_bboxes: Dict[ViewName, Tuple[int, int, int, int]] = {}

    for view in ("front", "side", "back"):
        bg = np.full((img_h, img_w, 3), (235, 232, 228), dtype=np.uint8)
        mask = np.zeros((img_h, img_w), dtype=np.uint8)

        skin_col = (150, 175, 215)
        torso_col = (85, 95, 110)
        shorts_col = (55, 55, 65)

        if view in ("front", "back"):
            sh_half = int(round(cm2px(shoulder_cm) * 0.5))
            ch_half = int(round(cm2px(chest_w_cm) * 0.5))
            wa_half = int(round(cm2px(waist_w_cm) * 0.5))
            hp_half = int(round(cm2px(hip_w_cm) * 0.5))

            # Head & neck
            cv2.circle(bg, (cx, head_cy), head_r, skin_col, -1)
            cv2.circle(mask, (cx, head_cy), head_r, 255, -1)
            cv2.rectangle(bg, (cx - 14, head_cy + head_r - 6), (cx + 14, sh_y + 6), skin_col, -1)
            cv2.rectangle(mask, (cx - 14, head_cy + head_r - 6), (cx + 14, sh_y + 6), 255, -1)

            # Torso polygon matching exact chest/waist/hip widths
            torso_poly = np.array(
                [
                    [cx - sh_half, sh_y],
                    [cx + sh_half, sh_y],
                    [cx + ch_half, chest_y],
                    [cx + wa_half, waist_y],
                    [cx + hp_half, hip_y],
                    [cx + hp_half, hip_y + 28],
                    [cx - hp_half, hip_y + 28],
                    [cx - hp_half, hip_y],
                    [cx - wa_half, waist_y],
                    [cx - ch_half, chest_y],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(bg, [torso_poly], torso_col)
            cv2.fillPoly(mask, [torso_poly], 255)

            # Separated arms in slight A-pose (so waist scanline isolates torso cleanly)
            arm_thick = 22
            l_sh_pt = (cx - int(round(sh_half * 0.87)), sh_y + 6)
            r_sh_pt = (cx + int(round(sh_half * 0.87)), sh_y + 6)
            l_el_pt = (cx - sh_half - 26, int(round(sh_y + 0.52 * (hip_y - sh_y))))
            r_el_pt = (cx + sh_half + 26, int(round(sh_y + 0.52 * (hip_y - sh_y))))
            l_wr_pt = (cx - sh_half - 44, hip_y + 20)
            r_wr_pt = (cx + sh_half + 44, hip_y + 20)
            for p1, p2 in ((l_sh_pt, l_el_pt), (l_el_pt, l_wr_pt), (r_sh_pt, r_el_pt), (r_el_pt, r_wr_pt)):
                cv2.line(bg, p1, p2, skin_col, arm_thick)
                cv2.line(mask, p1, p2, 255, arm_thick)

            # Legs
            leg_thick = 36
            l_hip_pt = (cx - int(round(hp_half * 0.55)), hip_y + 15)
            r_hip_pt = (cx + int(round(hp_half * 0.55)), hip_y + 15)
            l_kn_pt = (cx - int(round(hp_half * 0.50)), knee_y)
            r_kn_pt = (cx + int(round(hp_half * 0.50)), knee_y)
            l_an_pt = (cx - int(round(hp_half * 0.45)), ankle_y)
            r_an_pt = (cx + int(round(hp_half * 0.45)), ankle_y)
            for p1, p2 in ((l_hip_pt, l_kn_pt), (l_kn_pt, l_an_pt), (r_hip_pt, r_kn_pt), (r_kn_pt, r_an_pt)):
                cv2.line(bg, p1, p2, shorts_col if p1[1] < knee_y else skin_col, leg_thick)
                cv2.line(mask, p1, p2, 255, leg_thick)
            # Feet down to bot_y
            cv2.rectangle(bg, (l_an_pt[0] - 18, ankle_y), (l_an_pt[0] + 18, bot_y), shorts_col, -1)
            cv2.rectangle(bg, (r_an_pt[0] - 18, ankle_y), (r_an_pt[0] + 18, bot_y), shorts_col, -1)
            cv2.rectangle(mask, (l_an_pt[0] - 18, ankle_y), (l_an_pt[0] + 18, bot_y), 255, -1)
            cv2.rectangle(mask, (r_an_pt[0] - 18, ankle_y), (r_an_pt[0] + 18, bot_y), 255, -1)

            # Draw ISO/IEC 7810 ID-1 card (8.56 cm x 5.398 cm) on Front chest
            if view == "front" and include_card:
                cw_px = int(round(cm2px(8.56)))
                ch_px = int(round(cm2px(5.398)))
                x0 = cx - cw_px // 2
                y0 = chest_y + 18
                cv2.rectangle(bg, (x0, y0), (x0 + cw_px - 1, y0 + ch_px - 1), (20, 140, 40), -1)
                cv2.rectangle(bg, (x0 + 1, y0 + 1), (x0 + cw_px - 2, y0 + ch_px - 2), (245, 245, 245), 1)

            kps = np.zeros((17, 3), dtype=np.float32)
            kps[KP_NOSE] = [cx, head_cy + 4, 0.95]
            kps[KP_L_EYE] = [cx - 10, head_cy - 6, 0.95]
            kps[KP_R_EYE] = [cx + 10, head_cy - 6, 0.95]
            kps[KP_L_EAR] = [cx - 22, head_cy - 2, 0.90]
            kps[KP_R_EAR] = [cx + 22, head_cy - 2, 0.90]
            kps[KP_L_SHOULDER] = [l_sh_pt[0], sh_y, 0.96]
            kps[KP_R_SHOULDER] = [r_sh_pt[0], sh_y, 0.96]
            kps[KP_L_ELBOW] = [l_el_pt[0], l_el_pt[1], 0.92]
            kps[KP_R_ELBOW] = [r_el_pt[0], r_el_pt[1], 0.92]
            kps[KP_L_WRIST] = [l_wr_pt[0], l_wr_pt[1], 0.90]
            kps[KP_R_WRIST] = [r_wr_pt[0], r_wr_pt[1], 0.90]
            kps[KP_L_HIP] = [l_hip_pt[0], hip_y, 0.95]
            kps[KP_R_HIP] = [r_hip_pt[0], hip_y, 0.95]
            kps[KP_L_KNEE] = [l_kn_pt[0], knee_y, 0.94]
            kps[KP_R_KNEE] = [r_kn_pt[0], knee_y, 0.94]
            kps[KP_L_ANKLE] = [l_an_pt[0], ankle_y, 0.94]
            kps[KP_R_ANKLE] = [r_an_pt[0], ankle_y, 0.94]
        else:
            # Side profile with exact chest/waist/hip anterior-posterior depths
            ch_dh = int(round(cm2px(chest_d_cm) * 0.5))
            wa_dh = int(round(cm2px(waist_d_cm) * 0.5))
            hp_dh = int(round(cm2px(hip_d_cm) * 0.5))

            cv2.circle(bg, (cx, head_cy), head_r, skin_col, -1)
            cv2.circle(mask, (cx, head_cy), head_r, 255, -1)
            cv2.rectangle(bg, (cx - 12, head_cy + head_r - 6), (cx + 12, sh_y + 6), skin_col, -1)
            cv2.rectangle(mask, (cx - 12, head_cy + head_r - 6), (cx + 12, sh_y + 6), 255, -1)

            side_poly = np.array(
                [
                    [cx - int(ch_dh * 0.75), sh_y],
                    [cx + int(ch_dh * 0.75), sh_y],
                    [cx + ch_dh, chest_y],
                    [cx + wa_dh, waist_y],
                    [cx + hp_dh, hip_y],
                    [cx + hp_dh, hip_y + 28],
                    [cx - hp_dh, hip_y + 28],
                    [cx - hp_dh, hip_y],
                    [cx - wa_dh, waist_y],
                    [cx - ch_dh, chest_y],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(bg, [side_poly], torso_col)
            cv2.fillPoly(mask, [side_poly], 255)
            cv2.line(bg, (cx, hip_y + 15), (cx, ankle_y), shorts_col, 38)
            cv2.line(mask, (cx, hip_y + 15), (cx, ankle_y), 255, 38)
            cv2.rectangle(bg, (cx - 22, ankle_y), (cx + 28, bot_y), shorts_col, -1)
            cv2.rectangle(mask, (cx - 22, ankle_y), (cx + 28, bot_y), 255, -1)

            kps = np.zeros((17, 3), dtype=np.float32)
            kps[KP_NOSE] = [cx + 20, head_cy + 2, 0.90]
            kps[KP_R_EYE] = [cx + 14, head_cy - 6, 0.90]
            kps[KP_R_EAR] = [cx - 4, head_cy - 2, 0.90]
            kps[KP_R_SHOULDER] = [cx, sh_y, 0.95]
            kps[KP_L_SHOULDER] = [cx - 4, sh_y, 0.60]
            kps[KP_R_HIP] = [cx, hip_y, 0.95]
            kps[KP_L_HIP] = [cx - 4, hip_y, 0.60]
            kps[KP_R_KNEE] = [cx, knee_y, 0.92]
            kps[KP_R_ANKLE] = [cx, ankle_y, 0.92]

        ys, xs = np.where(mask > 127)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        views_bgr[view] = bg
        true_masks[view] = mask
        true_kps[view] = kps
        true_bboxes[view] = bbox

    # Flat-lay T-shirt on clean light background
    garment = np.full((520, 480, 3), (246, 246, 246), dtype=np.uint8)
    shirt_col = (165, 95, 45)  # Navy/blue-ish shirt
    shirt_poly = np.array(
        [
            [185, 60],   # Collar left
            [240, 82],   # Collar dip
            [295, 60],   # Collar right
            [365, 95],   # Right shoulder
            [435, 190],  # Right sleeve outer
            [390, 230],  # Right sleeve lower
            [355, 195],  # Right armpit
            [355, 465],  # Right hem
            [125, 465],  # Left hem
            [125, 195],  # Left armpit
            [90, 230],   # Left sleeve lower
            [45, 190],   # Left sleeve outer
            [115, 95],   # Left shoulder
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(garment, [shirt_poly], shirt_col)
    # Add subtle front chest graphic so affine warp visual is obvious
    cv2.rectangle(garment, (195, 175), (285, 225), (235, 220, 195), -1)

    gt = {
        "height_cm": height_cm,
        "shoulder_cm": shoulder_cm,
        "back_shoulder_cm": shoulder_cm,
        "v1_chest_cm": ramanujan_ellipse_circumference(chest_w_cm, chest_d_cm),
        "v2_waist_cm": ramanujan_ellipse_circumference(waist_w_cm, waist_d_cm),
        "v3_hip_cm": ramanujan_ellipse_circumference(hip_w_cm, hip_d_cm),
        "torso_length_cm": torso_len_cm,
    }

    return SyntheticSubject(
        views_bgr=views_bgr,
        true_masks=true_masks,
        true_keypoints=true_kps,
        true_bboxes=true_bboxes,
        garment_bgr=garment,
        cm_per_px=cm_per_px,
        ground_truth_cm=gt,
    )


class MockPoseEstimator:
    """Deterministic PoseEstimator backed by synthetic subject keypoints."""

    def __init__(self, subject: SyntheticSubject, pose_cfg: Dict[str, Any]) -> None:
        self.subject = subject
        self.pose_cfg = pose_cfg

    def detect(self, bgr: np.ndarray, view: ViewName) -> PoseResult:
        return build_pose_result_from_keypoints(
            view=view,
            keypoints=self.subject.true_keypoints[view],
            bbox=self.subject.true_bboxes[view],
            img_shape=bgr.shape[:2],
            pose_cfg=self.pose_cfg,
        )


class MockSilhouetteSegmenter:
    """Deterministic SilhouetteSegmenter backed by synthetic masks + real Morphology."""

    def __init__(self, subject: SyntheticSubject, sil_cfg: Dict[str, Any]) -> None:
        self.subject = subject
        self.sil_cfg = sil_cfg

    def segment(
        self,
        bgr: np.ndarray,
        pose: PoseResult,
        view: ViewName,
        method_override: str | None = None,
    ) -> SilhouetteResult:
        return build_silhouette_result(
            view=view,
            raw_mask=self.subject.true_masks[view],
            method_used=method_override or "synthetic_mask",
            sil_cfg=self.sil_cfg,
        )
