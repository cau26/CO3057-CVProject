"""Person silhouette segmentation module (CO3057 Chap 06-07, 10-11, 13).

Supports:
  - "yolo_seg": lightweight pretrained YOLOv8n-seg on CPU (default, robust to indoor backgrounds)
  - "grabcut": classical GrabCut initialized from pose bbox + skeleton seeds (Chap 10-11 baseline)

Both backends pass through Morphological post-processing (Opening, Closing,
Hole Filling, Largest Connected Component - Chap 06-07).
"""

from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np

from .contracts import PoseResult, SilhouetteResult, ViewName
from .pose_module import COCO_SKELETON_EDGES


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes via border flood-fill (Chap 06-07)."""
    h, w = mask.shape[:2]
    bin_mask = (mask > 127).astype(np.uint8) * 255
    flood = bin_mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    # Seed flood-fill from all 4 image corners that are background
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if flood[sy, sx] == 0:
            cv2.floodFill(flood, ff_mask, (sx, sy), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(bin_mask, holes)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Retain only the largest foreground connected component (Chap 06-07)."""
    bin_mask = (mask > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bin_mask, connectivity=8
    )
    if num_labels <= 1:
        return bin_mask * 255
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(areas))
    return ((labels == largest_label).astype(np.uint8)) * 255


def refine_silhouette_mask(
    raw_mask: np.ndarray,
    open_kernel: int = 5,
    close_kernel: int = 7,
) -> np.ndarray:
    """Apply Opening -> Closing -> Hole Filling -> Largest Connected Component."""
    bin_mask = (raw_mask > 127).astype(np.uint8) * 255
    if open_kernel >= 3:
        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_kernel, open_kernel)
        )
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k_open)
    if close_kernel >= 3:
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_kernel, close_kernel)
        )
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k_close)
    bin_mask = fill_binary_holes(bin_mask)
    bin_mask = keep_largest_component(bin_mask)
    return bin_mask


def build_silhouette_result(
    view: ViewName,
    raw_mask: np.ndarray,
    method_used: str,
    sil_cfg: Dict[str, Any],
    warnings: List[str] | None = None,
) -> SilhouetteResult:
    """Post-process a raw binary mask into a clean SilhouetteResult."""
    open_k = int(sil_cfg.get("morph_open_kernel", 5))
    close_k = int(sil_cfg.get("morph_close_kernel", 7))
    clean_mask = refine_silhouette_mask(raw_mask, open_kernel=open_k, close_kernel=close_k)
    ys = np.where(clean_mask > 127)[0]
    area = int(np.count_nonzero(clean_mask > 127))
    warn_list = list(warnings or [])
    if len(ys) == 0:
        warn_list.append(f"{view}: empty silhouette mask from {method_used}")
        return SilhouetteResult(
            view=view,
            raw_mask=(raw_mask > 127).astype(np.uint8) * 255,
            clean_mask=clean_mask,
            method_used=method_used,
            mask_area_px=0,
            top_y=0,
            bottom_y=0,
            valid=False,
            warnings=warn_list,
        )
    return SilhouetteResult(
        view=view,
        raw_mask=(raw_mask > 127).astype(np.uint8) * 255,
        clean_mask=clean_mask,
        method_used=method_used,
        mask_area_px=area,
        top_y=int(ys.min()),
        bottom_y=int(ys.max()),
        valid=True,
        warnings=warn_list,
    )


class SilhouetteSegmenter:
    """Extracts person foreground silhouette using YOLOv8n-seg or GrabCut."""

    def __init__(self, sil_cfg: Dict[str, Any]) -> None:
        self.cfg = sil_cfg
        self.method = str(sil_cfg.get("method", "yolo_seg"))
        self.model_name = str(sil_cfg.get("model_name", "yolov8n-seg.pt"))
        self.device = str(sil_cfg.get("device", "cpu"))
        self._model = None

    def _load_yolo_seg(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for yolo_seg silhouette method. "
                    "Install via: pip install ultralytics, or use method='grabcut'."
                ) from exc
            self._model = YOLO(self.model_name)
        return self._model

    def segment(
        self,
        bgr: np.ndarray,
        pose: PoseResult,
        view: ViewName,
        method_override: str | None = None,
    ) -> SilhouetteResult:
        """Segment subject silhouette on one view."""
        method = method_override or self.method
        if method == "yolo_seg":
            return self._segment_yolo(bgr, pose, view)
        if method == "grabcut":
            return self._segment_grabcut(bgr, pose, view)
        raise ValueError(f"Unknown silhouette method: {method}")

    def _segment_yolo(
        self, bgr: np.ndarray, pose: PoseResult, view: ViewName
    ) -> SilhouetteResult:
        model = self._load_yolo_seg()
        h, w = bgr.shape[:2]
        results = model.predict(
            source=bgr,
            classes=[0],  # COCO class 0 = person
            device=self.device,
            verbose=False,
        )
        if not results or results[0].masks is None or len(results[0].boxes) == 0:
            return build_silhouette_result(
                view=view,
                raw_mask=np.zeros((h, w), dtype=np.uint8),
                method_used="yolo_seg",
                sil_cfg=self.cfg,
                warnings=[f"{view}: YOLOv8n-seg detected no person mask"],
            )

        res = results[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        masks_data = res.masks.data.cpu().numpy()

        # Select mask with best IoU against pose bbox (fallback to largest area)
        px1, py1, px2, py2 = pose.bbox
        best_idx = 0
        best_score = -1.0
        for idx, box in enumerate(boxes):
            ix1 = max(px1, box[0])
            iy1 = max(py1, box[1])
            ix2 = min(px2, box[2])
            iy2 = min(py2, box[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_b = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            area_p = max(1.0, (px2 - px1) * (py2 - py1))
            iou = inter / max(1.0, area_b + area_p - inter)
            score = iou if pose.valid else area_b
            if score > best_score:
                best_score = score
                best_idx = idx

        mask_small = masks_data[best_idx]
        raw_mask = cv2.resize(
            (mask_small > 0.5).astype(np.uint8) * 255,
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        )
        return build_silhouette_result(
            view=view,
            raw_mask=raw_mask,
            method_used="yolo_seg",
            sil_cfg=self.cfg,
        )

    def _segment_grabcut(
        self, bgr: np.ndarray, pose: PoseResult, view: ViewName
    ) -> SilhouetteResult:
        """Classical GrabCut seeded by pose bounding box and skeleton strokes."""
        h, w = bgr.shape[:2]
        iters = int(self.cfg.get("grabcut_iters", 5))
        x1, y1, x2, y2 = pose.bbox
        pad_x = max(8, int(0.05 * (x2 - x1)))
        pad_y = max(8, int(0.03 * (y2 - y1)))
        rx1 = max(1, x1 - pad_x)
        ry1 = max(1, y1 - pad_y)
        rx2 = min(w - 2, x2 + pad_x)
        ry2 = min(h - 2, y2 + pad_y)

        gc_mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[ry1:ry2, rx1:rx2] = cv2.GC_PR_FGD

        # Mark sure foreground along high-confidence skeleton bones
        if pose.valid:
            kps = pose.keypoints
            for i, j in COCO_SKELETON_EDGES:
                if kps[i, 2] >= 0.35 and kps[j, 2] >= 0.35:
                    p1 = (int(round(kps[i, 0])), int(round(kps[i, 1])))
                    p2 = (int(round(kps[j, 0])), int(round(kps[j, 1])))
                    cv2.line(gc_mask, p1, p2, int(cv2.GC_FGD), thickness=max(3, w // 90))

        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        warnings: List[str] = []
        try:
            cv2.grabCut(
                bgr,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                iters,
                cv2.GC_INIT_WITH_MASK,
            )
            raw_mask = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
        except cv2.error as exc:
            warnings.append(f"{view}: GrabCut failed ({exc})")
            raw_mask = np.zeros((h, w), dtype=np.uint8)

        return build_silhouette_result(
            view=view,
            raw_mask=raw_mask,
            method_used="grabcut",
            sil_cfg=self.cfg,
            warnings=warnings,
        )
