import numpy as np
import pytest

from safevision_twin.calibration import calibration_is_valid, fit_affine_calibration, pixel_delta_to_stage, pixel_point_to_stage, validate_twin_coordinate_map
from safevision_twin.vision_quality import evaluate_image_quality


def test_dark_frame_is_rejected_before_localization():
    result = evaluate_image_quality(np.zeros((240, 320, 3), dtype=np.uint8))

    assert result["passed"] is False
    assert "IMAGE_TOO_DARK" in result["failures"]
    assert "IMAGE_BLURRED" in result["failures"]


def test_textured_well_exposed_frame_passes_quality_gate():
    checker = np.indices((240, 320)).sum(axis=0) % 2
    image = np.repeat((checker * 120 + 60).astype(np.uint8)[:, :, None], 3, axis=2)

    result = evaluate_image_quality(image)

    assert result["passed"] is True
    assert result["sharpness"] > result["thresholds"]["min_sharpness"]


def test_affine_calibration_maps_pixel_delta_to_stage_axes():
    pixels = [[0, 0], [100, 0], [0, 100], [100, 100]]
    stages = [[10, -5], [12, -5], [10, -2], [12, -2]]
    calibration = fit_affine_calibration(pixels, stages, 2448, 2048)

    dx, dy, unit = pixel_delta_to_stage(50, -20, calibration, 2448, 2048)

    assert calibration_is_valid(calibration)
    assert unit == "mm"
    assert dx == pytest.approx(1.0)
    assert dy == pytest.approx(-0.6)


def test_uncommissioned_calibration_never_returns_millimeters():
    calibration = {
        "status": "COMMISSIONING_REQUIRED",
        "mm_per_px": 0.1,
        "image_width": 2448,
        "image_height": 2048,
    }

    dx, dy, unit = pixel_delta_to_stage(5, -2, calibration, 2448, 2048)

    assert calibration_is_valid(calibration) is False
    assert (dx, dy, unit) == (5.0, -2.0, "px")


def test_affine_calibration_reports_quality_and_maps_absolute_point():
    pixels = [[u, v] for v in (100, 1000, 1900) for u in (100, 1200, 2300)]
    stages = [[10 + u * 0.01, -5 + v * 0.02] for u, v in pixels]

    calibration = fit_affine_calibration(pixels, stages, 2448, 2048)

    assert calibration["point_count"] == 9
    assert calibration["pixel_coverage_ratio"] > 0.5
    assert calibration["p95_error_mm"] < 1e-9
    assert pixel_point_to_stage(500, 600, calibration) == pytest.approx((15.0, 7.0))


def test_model_coordinate_map_requires_orthogonal_normalized_axes():
    mapping = validate_twin_coordinate_map(
        {
            "physical_origin": {"x": 200, "y": 125, "z": 2},
            "model_origin": {"x": 0, "y": 0, "z": 0},
            "axis_vectors": {"x": [1, 0, 0], "y": [0, 0, -1], "z": [0, 1, 0]},
            "model_units_per_physical_unit": {"x": 0.025, "y": 0.025, "z": 0.04},
        }
    )

    assert mapping["validated"] is True
    assert mapping["status"] == "VALID"
    assert abs(mapping["basis_determinant"]) == pytest.approx(1.0)
