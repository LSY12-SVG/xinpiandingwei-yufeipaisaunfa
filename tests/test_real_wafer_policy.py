from evaluate_real_wafer_photos import (
    DECISION_ALARM,
    DECISION_EXECUTE,
    compute_quality_and_decision,
)
from scripts.twin_state_server import _measurement_scale


def _row(offset_px: float, stage_minor_px: float) -> dict[str, float]:
    return {
        "die_aspect_ratio": 1.0,
        "die_area_px": 10000.0,
        "die_rect_long_px": 100.0,
        "die_rect_short_px": 100.0,
        "stage_edge_completeness": 0.55,
        "clarity_score": 1.0,
        "die_to_stage_offset_radius_px": offset_px,
        "stage_minor_px": stage_minor_px,
    }


def test_real_offset_policy_is_resolution_independent():
    small = compute_quality_and_decision(_row(offset_px=30.0, stage_minor_px=200.0))
    large = compute_quality_and_decision(_row(offset_px=60.0, stage_minor_px=400.0))

    assert small["decision"] == DECISION_EXECUTE
    assert large["decision"] == DECISION_EXECUTE
    assert small["relative_offset_ratio"] == large["relative_offset_ratio"]


def test_real_offset_policy_alarms_beyond_relative_boundary():
    result = compute_quality_and_decision(_row(offset_px=40.0, stage_minor_px=200.0))

    assert result["decision"] == DECISION_ALARM
    assert result["relative_offset_ratio"] == 0.4


def test_pixel_scale_tracks_equivalent_image_resolution():
    calibration = {"mm_per_px": 0.01, "image_width": 1920, "image_height": 1080}

    reference_scale, reference_unit = _measurement_scale(calibration, 1920, 1080)
    half_scale, half_unit = _measurement_scale(calibration, 960, 540)

    assert reference_unit == "mm"
    assert half_unit == "mm"
    assert reference_scale == 0.01
    assert half_scale == 0.02


def test_pixel_scale_rejects_different_aspect_ratio():
    calibration = {"mm_per_px": 0.01, "image_width": 1920, "image_height": 1080}

    scale, unit = _measurement_scale(calibration, 1024, 1024)

    assert scale == 1.0
    assert unit == "px"
