"""Size-Aware Fit Engine with Non-Tight Priority and Confidence Scoring.

Evaluates XS, S, M, L, XL garment specifications (cm) against multi-view body
measurements (effective shoulder/back, V1 chest, V2 waist, torso length),
recommends the best comfortable size, and computes an evidence-based confidence
score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .contracts import (
    BodyMeasurements,
    CalibrationResult,
    FitAssessment,
    FitVerdict,
    GarmentSpec,
    PoseResult,
    SizeScore,
    ViewName,
    ZoneFitDetail,
)

SIZE_ORDER = ["XS", "S", "M", "L", "XL"]


def load_size_charts(path: str | Path) -> Dict[str, Any]:
    """Load garment size charts from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_garment_spec(
    charts: Dict[str, Any], garment_id: str, size_label: str
) -> GarmentSpec:
    """Build a GarmentSpec dataclass for a specific garment_id and size."""
    if garment_id not in charts:
        raise KeyError(
            f"Unknown garment_id '{garment_id}'. Available: {list(charts.keys())}"
        )
    entry = charts[garment_id]
    sizes = entry["sizes"]
    size_key = size_label.upper()
    if size_key not in sizes:
        raise KeyError(
            f"Unknown size '{size_label}' for '{garment_id}'. Available: {list(sizes.keys())}"
        )
    sz = sizes[size_key]
    return GarmentSpec(
        garment_id=garment_id,
        garment_name=str(entry.get("name", garment_id)),
        profile=str(entry.get("profile", "male_unisex")),
        size_label=size_key,
        shoulder_cm=float(sz["shoulder_cm"]),
        chest_cm=float(sz["chest_cm"]),
        waist_cm=float(sz["waist_cm"]),
        length_cm=float(sz["length_cm"]),
    )


def _classify_ratio(
    ratio: float, tight_thr: float, slim_thr: float, regular_thr: float
) -> FitVerdict:
    if ratio < tight_thr:
        return "Too Tight"
    if ratio < slim_thr:
        return "Slim Fit"
    if ratio < regular_thr:
        return "Regular Fit"
    return "Oversized"


def _evaluate_single_size(
    meas: BodyMeasurements,
    spec: GarmentSpec,
    profile_cfg: Dict[str, float],
    tight_penalty_weight: float,
) -> SizeScore:
    sh_ratio = spec.shoulder_cm / max(1.0, meas.effective_shoulder_cm)
    ch_ratio = spec.chest_cm / max(1.0, meas.v1_chest_cm)
    wa_ratio = spec.waist_cm / max(1.0, meas.v2_waist_cm)

    sh_status = _classify_ratio(
        sh_ratio,
        profile_cfg["shoulder_tight"],
        profile_cfg["shoulder_slim"],
        profile_cfg["shoulder_regular"],
    )
    ch_status = _classify_ratio(
        ch_ratio,
        profile_cfg["chest_tight"],
        profile_cfg["chest_slim"],
        profile_cfg["chest_regular"],
    )
    wa_status = _classify_ratio(
        wa_ratio,
        profile_cfg["waist_tight"],
        profile_cfg["waist_slim"],
        profile_cfg["waist_regular"],
    )

    # Length evaluation relative to torso height (shoulder-to-hip)
    len_diff = spec.length_cm - meas.torso_length_cm
    short_margin = float(profile_cfg.get("length_short_margin_cm", 4.0))
    long_margin = float(profile_cfg.get("length_long_margin_cm", 18.0))
    if len_diff < short_margin:
        len_status: FitVerdict = "Too Tight"  # Too short / cropped
    elif len_diff < short_margin + 5.0:
        len_status = "Slim Fit"
    elif len_diff <= long_margin:
        len_status = "Regular Fit"
    else:
        len_status = "Oversized"

    zones = {
        "shoulder": ZoneFitDetail(
            zone="shoulder",
            body_cm=meas.effective_shoulder_cm,
            garment_cm=spec.shoulder_cm,
            diff_cm=spec.shoulder_cm - meas.effective_shoulder_cm,
            ratio=sh_ratio,
            status=sh_status,
        ),
        "chest": ZoneFitDetail(
            zone="chest",
            body_cm=meas.v1_chest_cm,
            garment_cm=spec.chest_cm,
            diff_cm=spec.chest_cm - meas.v1_chest_cm,
            ratio=ch_ratio,
            status=ch_status,
        ),
        "waist": ZoneFitDetail(
            zone="waist",
            body_cm=meas.v2_waist_cm,
            garment_cm=spec.waist_cm,
            diff_cm=spec.waist_cm - meas.v2_waist_cm,
            ratio=wa_ratio,
            status=wa_status,
        ),
        "length": ZoneFitDetail(
            zone="length",
            body_cm=meas.torso_length_cm,
            garment_cm=spec.length_cm,
            diff_cm=len_diff,
            ratio=spec.length_cm / max(1.0, meas.torso_length_cm),
            status=len_status,
        ),
    }

    # Ideal target midpoint of Regular Fit band for each zone
    targets = {
        "shoulder": 0.5 * (profile_cfg["shoulder_slim"] + profile_cfg["shoulder_regular"]),
        "chest": 0.5 * (profile_cfg["chest_slim"] + profile_cfg["chest_regular"]),
        "waist": 0.5 * (profile_cfg["waist_slim"] + profile_cfg["waist_regular"]),
    }
    weights = {"shoulder": 0.35, "chest": 0.35, "waist": 0.25}

    penalty = 0.0
    tight_zones: List[str] = []
    oversized_zones: List[str] = []

    for z_name, w_z in weights.items():
        zd = zones[z_name]
        err = abs(zd.ratio - targets[z_name])
        if zd.status == "Too Tight":
            tight_zones.append(z_name)
            # Heavily penalize tight zones so recommender avoids uncomfortable fits
            penalty += w_z * (tight_penalty_weight * (1.0 + 4.0 * err))
        elif zd.status == "Oversized":
            oversized_zones.append(z_name)
            penalty += w_z * (1.2 * err)
        else:
            penalty += w_z * err

    # Add modest length penalty
    ideal_len_margin = 0.5 * (short_margin + 5.0 + long_margin)
    len_err = abs(len_diff - ideal_len_margin) / 30.0
    if len_status == "Too Tight":
        tight_zones.append("length")
        penalty += 0.20 * tight_penalty_weight * (0.5 + len_err)
    else:
        penalty += 0.10 * len_err

    has_tight = len(tight_zones) > 0
    # Determine overall verdict for this size
    if any(zones[z].status == "Too Tight" for z in ("shoulder", "chest", "waist")):
        verdict: FitVerdict = "Too Tight"
    elif sum(1 for z in ("shoulder", "chest", "waist") if zones[z].status == "Oversized") >= 2:
        verdict = "Oversized"
    elif sum(1 for z in ("shoulder", "chest", "waist") if zones[z].status == "Slim Fit") >= 2:
        verdict = "Slim Fit"
    else:
        verdict = "Regular Fit"

    # Build concise diagnostic note
    if tight_zones:
        note = f"Tight/short at: {', '.join(tight_zones)}"
    elif oversized_zones:
        note = f"Loose at: {', '.join(oversized_zones)}"
    else:
        note = "Balanced fit across shoulder, chest, waist, and length"

    return SizeScore(
        size_label=spec.size_label,
        verdict=verdict,
        penalty=float(penalty),
        has_tight_zone=has_tight,
        zones=zones,
        note=note,
    )


def evaluate_fit(
    measurements: BodyMeasurements,
    calibration: CalibrationResult,
    poses: Dict[ViewName, PoseResult],
    charts: Dict[str, Any],
    garment_id: str,
    selected_size: str,
    fit_cfg: Dict[str, Any],
) -> FitAssessment:
    """Score all sizes (XS..XL), recommend the best non-tight size, and compute confidence."""
    entry = charts[garment_id]
    profile_name = str(entry.get("profile", "male_unisex"))
    profiles = fit_cfg.get("profiles", {})
    profile_cfg = profiles.get(profile_name, profiles["male_unisex"])
    tight_weight = float(fit_cfg.get("tight_penalty_weight", 2.5))

    available = [s for s in SIZE_ORDER if s in entry["sizes"]]
    all_scores: Dict[str, SizeScore] = {}
    for s_label in available:
        spec = get_garment_spec(charts, garment_id, s_label)
        all_scores[s_label] = _evaluate_single_size(
            measurements, spec, profile_cfg, tight_weight
        )

    ranked: List[Tuple[str, SizeScore]] = sorted(
        all_scores.items(), key=lambda kv: kv[1].penalty
    )
    recommended_size = ranked[0][0]
    sel_key = selected_size.upper()
    if sel_key not in all_scores:
        sel_key = recommended_size

    # Margin between best and 2nd best size (detect borderline body measurements)
    if len(ranked) >= 2:
        p1, p2 = ranked[0][1].penalty, ranked[1][1].penalty
        margin_conf = float(np.clip(0.55 + (p2 - p1) / max(0.08, p2 + 0.05) * 0.45, 0.50, 0.98))
    else:
        margin_conf = 0.80

    full_body_conf = (
        1.0 if all(poses[v].valid and poses[v].is_full_body for v in ("front", "side", "back"))
        else 0.72
    )

    breakdown = {
        "calibration_conf": round(float(calibration.confidence), 3),
        "measurement_conf": round(float(measurements.measurement_confidence), 3),
        "size_margin_conf": round(margin_conf, 3),
        "full_body_conf": round(full_body_conf, 3),
    }

    overall_conf = (
        0.35 * calibration.confidence
        + 0.35 * measurements.measurement_confidence
        + 0.20 * margin_conf
        + 0.10 * full_body_conf
    )
    confidence_pct = round(float(np.clip(overall_conf * 100.0, 15.0, 98.0)), 1)

    sel_eval = all_scores[sel_key]
    summary = (
        f"Recommended: {recommended_size} (Confidence {confidence_pct:.1f}%) | "
        f"Selected {sel_key}: {sel_eval.verdict} ({sel_eval.note})"
    )

    return FitAssessment(
        selected_size=sel_key,
        recommended_size=recommended_size,
        selected_eval=sel_eval,
        all_sizes=all_scores,
        confidence_pct=confidence_pct,
        confidence_breakdown=breakdown,
        summary_text=summary,
    )
