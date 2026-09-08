from __future__ import annotations

from datetime import datetime
from typing import Dict, Sequence

import numpy as np


def calibration_is_valid(calibration: Dict[str, object]) -> bool:
    if not calibration or str(calibration.get("status", "VALID")).upper() != "VALID":
        return False
    if int(calibration.get("image_width", 0)) <= 0 or int(calibration.get("image_height", 0)) <= 0:
        return False
    transform = calibration.get("pixel_to_stage_affine")
    if transform is not None:
        try:
            matrix = np.asarray(transform, dtype=np.float64)
        except (TypeError, ValueError):
            return False
        if matrix.shape != (2, 3) or not bool(np.isfinite(matrix).all()):
            return False
        linear = matrix[:, :2]
        return abs(float(np.linalg.det(linear))) > 1e-12
    try:
        return float(calibration.get("mm_per_px", 0.0)) > 0
    except (TypeError, ValueError):
        return False


def pixel_delta_to_stage(
    dx_px: float,
    dy_px: float,
    calibration: Dict[str, object],
    image_width: int,
    image_height: int,
) -> tuple[float, float, str]:
    if not calibration_is_valid(calibration):
        return float(dx_px), float(dy_px), "px"
    reference_width = int(calibration["image_width"])
    reference_height = int(calibration["image_height"])
    if abs(image_width / max(image_height, 1) - reference_width / max(reference_height, 1)) > 0.02:
        return float(dx_px), float(dy_px), "px"

    scale_x = reference_width / max(image_width, 1)
    scale_y = reference_height / max(image_height, 1)
    delta = np.array([float(dx_px) * scale_x, float(dy_px) * scale_y], dtype=np.float64)
    if calibration.get("pixel_to_stage_affine") is not None:
        matrix = np.asarray(calibration["pixel_to_stage_affine"], dtype=np.float64)
        stage_delta = matrix[:, :2] @ delta
        return float(stage_delta[0]), float(stage_delta[1]), "mm"
    scale = float(calibration["mm_per_px"])
    return float(delta[0] * scale), float(delta[1] * scale), "mm"


def fit_affine_calibration(
    pixel_points: Sequence[Sequence[float]],
    stage_points_mm: Sequence[Sequence[float]],
    image_width: int,
    image_height: int,
    version: str | None = None,
) -> Dict[str, object]:
    pixels = np.asarray(pixel_points, dtype=np.float64)
    stages = np.asarray(stage_points_mm, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or pixels.shape[0] < 3:
        raise ValueError("affine_calibration_requires_at_least_three_pixel_points")
    if stages.shape != pixels.shape:
        raise ValueError("affine_calibration_point_count_mismatch")
    design = np.column_stack([pixels, np.ones(len(pixels))])
    coefficients, _, rank, _ = np.linalg.lstsq(design, stages, rcond=None)
    if rank < 3:
        raise ValueError("affine_calibration_points_are_degenerate")
    predicted = design @ coefficients
    errors = np.linalg.norm(predicted - stages, axis=1)
    matrix = coefficients.T
    linear = matrix[:, :2]
    determinant = float(np.linalg.det(linear))
    condition_number = float(np.linalg.cond(design))
    pixel_span = np.ptp(pixels, axis=0)
    coverage_ratio = float((pixel_span[0] * pixel_span[1]) / max(float(image_width * image_height), 1.0))
    if abs(determinant) <= 1e-12:
        raise ValueError("affine_calibration_transform_is_singular")
    created_at = datetime.now().isoformat(timespec="seconds")
    return {
        "status": "VALID",
        "version": version or f"affine-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        "method": "pixel_to_stage_affine",
        "image_width": int(image_width),
        "image_height": int(image_height),
        "pixel_to_stage_affine": matrix.tolist(),
        "rotation_sign": 1.0,
        "rms_error_mm": float(np.sqrt(np.mean(errors ** 2))),
        "p95_error_mm": float(np.percentile(errors, 95)),
        "max_error_mm": float(np.max(errors)),
        "point_errors_mm": errors.tolist(),
        "point_count": int(len(pixels)),
        "pixel_coverage_ratio": coverage_ratio,
        "design_condition_number": condition_number,
        "linear_determinant": determinant,
        "axis_orientation": "preserved" if determinant > 0 else "mirrored",
        "created_at": created_at,
    }


def pixel_point_to_stage(u: float, v: float, calibration: Dict[str, object]) -> tuple[float, float]:
    if not calibration_is_valid(calibration) or calibration.get("pixel_to_stage_affine") is None:
        raise ValueError("valid_affine_calibration_required")
    matrix = np.asarray(calibration["pixel_to_stage_affine"], dtype=np.float64)
    result = matrix @ np.asarray([float(u), float(v), 1.0], dtype=np.float64)
    return float(result[0]), float(result[1])


def validate_twin_coordinate_map(mapping: Dict[str, object]) -> Dict[str, object]:
    physical_origin = mapping.get("physical_origin", {})
    model_origin = mapping.get("model_origin", {})
    vectors = mapping.get("axis_vectors", {})
    scales = mapping.get("model_units_per_physical_unit", {})
    if not all(isinstance(item, dict) for item in (physical_origin, model_origin, vectors, scales)):
        raise ValueError("coordinate_map_sections_required")
    for origin_name, origin in (("physical_origin", physical_origin), ("model_origin", model_origin)):
        for axis in ("x", "y", "z"):
            if axis not in origin or not np.isfinite(float(origin[axis])):
                raise ValueError(f"coordinate_map_{origin_name}_{axis}_invalid")
    matrix = np.asarray([vectors.get(axis) for axis in ("x", "y", "z")], dtype=np.float64).T
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("coordinate_map_axis_vectors_invalid")
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(np.abs(norms - 1.0) > 0.02):
        raise ValueError("coordinate_map_axis_vectors_must_be_normalized")
    orthogonality_error = float(np.max(np.abs(matrix.T @ matrix - np.eye(3))))
    determinant = float(np.linalg.det(matrix))
    if orthogonality_error > 0.02 or abs(abs(determinant) - 1.0) > 0.02:
        raise ValueError("coordinate_map_axes_not_orthogonal")
    normalized_scales = {}
    for axis in ("x", "y", "z"):
        value = float(scales.get(axis, 0.0))
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"coordinate_map_scale_{axis}_invalid")
        normalized_scales[axis] = value
    result = dict(mapping)
    result.update(
        {
            "status": "VALID",
            "validated": True,
            "orthogonality_error": orthogonality_error,
            "basis_determinant": determinant,
            "handedness": "right" if determinant > 0 else "left",
            "model_units_per_physical_unit": normalized_scales,
            "validated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    return result
