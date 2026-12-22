"""CLI entrypoint for Phase 1 Size-Aware Local Virtual Try-On (CO3057).

Example:
    python scripts/run_tryon.py \
        --front data/user_private/front.jpg \
        --side data/user_private/side.jpg \
        --back data/user_private/back.jpg \
        --garment data/garments/tshirt.png \
        --garment-id tshirt_male_unisex \
        --size M \
        --height-cm 172 \
        --calib-mode hybrid \
        --save-output outputs/demo_run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blending_module import blend_garment
from src.eval_module import (
    anonymize_image,
    export_metrics_json,
    render_comparison_panel,
    render_fit_overlay,
    render_garment_diagnostics,
    render_multiview_diagnostics,
)
from src.fit_engine import get_garment_spec
from src.pipeline import SizeAwareTryOnPipeline
from src.warping_module import warp_garment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Size-Aware Local Virtual Try-On (100% CPU, Privacy-by-Design)"
    )
    parser.add_argument("--front", required=True, help="Path to Front view image")
    parser.add_argument("--side", required=True, help="Path to Side view image")
    parser.add_argument("--back", required=True, help="Path to Back view image")
    parser.add_argument("--garment", required=True, help="Path to flat-lay garment image")
    parser.add_argument(
        "--garment-id",
        default="tshirt_male_unisex",
        help="Garment chart ID in configs/size_charts.json (e.g. tshirt_male_unisex, tshirt_female)",
    )
    parser.add_argument(
        "--size",
        default=None,
        help="Size to preview (XS/S/M/L/XL). Omit to automatically preview recommended size.",
    )
    parser.add_argument(
        "--height-cm",
        type=float,
        default=None,
        help="Optional real subject height in cm (for height/hybrid calibration or fallback).",
    )
    parser.add_argument(
        "--calib-mode",
        choices=["atm_card", "height", "hybrid"],
        default="hybrid",
        help="Scale calibration mode.",
    )
    parser.add_argument(
        "--silhouette-method",
        choices=["yolo_seg", "grabcut"],
        default=None,
        help="Person silhouette backend.",
    )
    parser.add_argument(
        "--garment-seg-method",
        choices=["auto", "threshold", "grabcut"],
        default=None,
        help="Flat-lay garment segmentation backend.",
    )
    parser.add_argument(
        "--scale-mode",
        choices=["true_scale", "auto_stretch"],
        default="true_scale",
        help="Warping scale mode.",
    )
    parser.add_argument(
        "--warp-method",
        choices=["affine", "homography", "delaunay"],
        default="affine",
        help="Geometric warping algorithm.",
    )
    parser.add_argument(
        "--blend-method",
        choices=["direct", "feathering", "pyramid", "poisson"],
        default="feathering",
        help="Image blending method.",
    )
    parser.add_argument(
        "--use-color-transfer",
        action="store_true",
        help="Enable Reinhard Lab color transfer to match ambient room lighting.",
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--size-charts",
        default=str(REPO_ROOT / "configs" / "size_charts.json"),
        help="Path to size charts JSON.",
    )
    parser.add_argument(
        "--ground-truth",
        default=None,
        help="Optional JSON file with tape-measure ground truth cm values.",
    )
    parser.add_argument(
        "--save-output",
        default=None,
        help="Optional output directory to save anonymized diagnostics, try-on result, and metrics.json.",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Also render side-by-side Auto-Stretch vs True-Scale comparison panel.",
    )
    parser.add_argument(
        "--no-anonymize",
        action="store_true",
        help="Disable Gaussian blur on face/ATM card in saved visuals (not recommended for sharing).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = SizeAwareTryOnPipeline(
        config_path=args.config,
        size_charts_path=args.size_charts,
    )

    result, views_bgr = pipeline.run(
        front=args.front,
        side=args.side,
        back=args.back,
        garment=args.garment,
        garment_id=args.garment_id,
        size_label=args.size,
        height_cm=args.height_cm,
        calib_mode=args.calib_mode,
        silhouette_method=args.silhouette_method,
        garment_seg_method=args.garment_seg_method,
        scale_mode=args.scale_mode,
        warp_method=args.warp_method,
        blend_method=args.blend_method,
        use_color_transfer=args.use_color_transfer,
    )

    # Print concise terminal report
    m = result.measurements
    print("\n=== SIZE-AWARE LOCAL VIRTUAL TRY-ON (CO3057) ===")
    print(f"Calibration : {result.calibration.method_used} (conf={result.calibration.confidence:.2f})")
    print(
        f"Body (cm)   : H={m.height_cm:.1f} | Sh(F/B)={m.front_shoulder_cm:.1f}/{m.back_shoulder_cm:.1f} | "
        f"V1={m.v1_chest_cm:.1f} | V2={m.v2_waist_cm:.1f} | V3={m.v3_hip_cm:.1f} | Torso={m.torso_length_cm:.1f}"
    )
    print(f"Fit Result  : {result.fit.summary_text}")
    print(
        f"Performance : total={result.total_ms:.1f} ms (~{result.estimated_fps:.2f} FPS) | "
        f"seam_energy={result.blend.seam_energy:.2f}"
    )
    if result.calibration.warnings or result.measurements.warnings:
        print("Warnings    :")
        for w in result.calibration.warnings + result.measurements.warnings:
            print(f"  - {w}")

    if args.save_output:
        out_dir = Path(args.save_output)
        out_dir.mkdir(parents=True, exist_ok=True)
        viz_cfg = dict(pipeline.cfg.get("visualization", {}))
        if args.no_anonymize:
            viz_cfg["anonymize_face"] = False
            viz_cfg["anonymize_card"] = False

        gt_dict = None
        if args.ground_truth:
            with open(args.ground_truth, "r", encoding="utf-8") as f:
                gt_dict = json.load(f)

        export_metrics_json(result, out_dir / "metrics.json", ground_truth_cm=gt_dict)

        # 1. 3-view pose/calibration/scanline diagnostics
        diag_3v = render_multiview_diagnostics(
            views_bgr=views_bgr,
            poses=result.poses,
            silhouettes=result.silhouettes,
            calibration=result.calibration,
            measurements=result.measurements,
            viz_cfg=viz_cfg,
        )
        cv2.imwrite(str(out_dir / "01_multiview_diagnostics.png"), diag_3v)

        # 2. Garment segmentation diagnostics
        diag_garment = render_garment_diagnostics(result.garment_seg)
        cv2.imwrite(str(out_dir / "02_garment_segmentation.png"), diag_garment)

        # 3. Clean anonymized try-on image
        clean_tryon = anonymize_image(
            result.blend.composite_bgr,
            pose=result.poses["front"],
            card_det=result.calibration.card_detection,
            anonymize_face=bool(viz_cfg.get("anonymize_face", True)),
            anonymize_card=bool(viz_cfg.get("anonymize_card", True)),
            blur_ksize=int(viz_cfg.get("blur_kernel_size", 51)),
        )
        cv2.imwrite(str(out_dir / "03_tryon_result.png"), clean_tryon)

        # 4. Fit transparency overlay + summary dashboard
        fit_panel = render_fit_overlay(result, viz_cfg=viz_cfg)
        cv2.imwrite(str(out_dir / "04_fit_overlay_dashboard.png"), fit_panel)

        # 5. Optional Auto-Stretch vs True-Scale side-by-side comparison
        if args.compare_baseline:
            spec = get_garment_spec(
                pipeline.charts, args.garment_id, result.fit.selected_size
            )
            alt_mode = "auto_stretch" if result.warp.scale_mode == "true_scale" else "true_scale"
            alt_warp = warp_garment(
                person_front_bgr=views_bgr["front"],
                pose_front=result.poses["front"],
                calibration=result.calibration,
                measurements=result.measurements,
                garment_seg=result.garment_seg,
                garment_spec=spec,
                warp_cfg=pipeline.cfg["warping"],
                scale_mode_override=alt_mode,
                method_override=args.warp_method,
            )
            alt_blend = blend_garment(
                person_front_bgr=views_bgr["front"],
                warp=alt_warp,
                blend_cfg=pipeline.cfg["blending"],
                method_override=args.blend_method,
            )
            auto_img = (
                alt_blend.composite_bgr
                if alt_mode == "auto_stretch"
                else result.blend.composite_bgr
            )
            true_img = (
                result.blend.composite_bgr
                if result.warp.scale_mode == "true_scale"
                else alt_blend.composite_bgr
            )
            cmp_panel = render_comparison_panel(
                auto_stretch_bgr=auto_img,
                true_scale_bgr=true_img,
                pose_front=result.poses["front"],
                card_det=result.calibration.card_detection,
                size_label=result.fit.selected_size,
                verdict=result.fit.selected_eval.verdict,
                viz_cfg=viz_cfg,
            )
            cv2.imwrite(str(out_dir / "05_autostretch_vs_truescale.png"), cmp_panel)

        print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
