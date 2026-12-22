"""Image loading, EXIF orientation normalization, and anti-aliased resizing.

Supports JPEG, PNG (RGB/RGBA), WEBP, BMP in-memory without persisting copies
of user photos to disk. Anti-aliased downsampling applies Gaussian pre-filtering
prior to resizing (CO3057 Chap 02).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from .contracts import PreprocessedImage

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_image_in_memory(
    source: Union[str, Path, np.ndarray],
    max_dim: int = 1280,
) -> PreprocessedImage:
    """Load an image from disk path or existing array and normalize orientation/size."""
    alpha: Optional[np.ndarray] = None
    source_format = "ndarray"

    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            bgr = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        elif source.shape[2] == 4:
            bgr = source[:, :, :3].copy()
            alpha = source[:, :, 3].copy()
        else:
            bgr = source.copy()
        orig_h, orig_w = bgr.shape[:2]
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        source_format = ext.lstrip(".")
        with Image.open(path) as pil_img:
            # Respect smartphone EXIF rotation tag so portrait photos stay upright
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode in ("RGBA", "LA") or (
                pil_img.mode == "P" and "transparency" in pil_img.info
            ):
                rgba = np.array(pil_img.convert("RGBA"))
                bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
                alpha = rgba[:, :, 3].copy()
            else:
                rgb = np.array(pil_img.convert("RGB"))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        orig_h, orig_w = bgr.shape[:2]

    full_res_bgr = bgr
    scale = 1.0
    if max_dim > 0 and max(orig_h, orig_w) > max_dim:
        scale = max_dim / float(max(orig_h, orig_w))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        # Gaussian low-pass pre-filtering to prevent aliasing on downsampling (Chap 02)
        sigma = max(0.5, 0.5 / scale)
        ksize = int(2 * round(2 * sigma) + 1)
        ksize = min(ksize, 9)
        blurred = cv2.GaussianBlur(bgr, (ksize, ksize), sigmaX=sigma)
        bgr = cv2.resize(blurred, (new_w, new_h), interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return PreprocessedImage(
        bgr=bgr,
        alpha=alpha,
        full_res_bgr=full_res_bgr if scale < 1.0 else None,
        original_shape=(orig_h, orig_w),
        scale_applied=scale,
        source_format=source_format,
    )


def apply_mild_clahe(bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance local contrast on luminance channel (Lab) for uneven indoor lighting."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def load_views_in_memory(
    front: Union[str, Path, np.ndarray],
    side: Union[str, Path, np.ndarray],
    back: Union[str, Path, np.ndarray],
    max_dim: int = 1280,
) -> Dict[str, PreprocessedImage]:
    """Load Front, Side, and Back views into memory with unified preprocessing."""
    return {
        "front": load_image_in_memory(front, max_dim=max_dim),
        "side": load_image_in_memory(side, max_dim=max_dim),
        "back": load_image_in_memory(back, max_dim=max_dim),
    }
