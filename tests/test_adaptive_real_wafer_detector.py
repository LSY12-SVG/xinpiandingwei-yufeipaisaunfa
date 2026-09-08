import cv2
import numpy as np
import pytest

from evaluate_real_wafer_photos import (
    clarity_metrics,
    die_metrics,
    find_die_contour,
    find_stage_ellipse,
    stage_metrics,
)


def _low_exposure_square_target() -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    image = np.full((640, 768, 3), (14, 14, 14), dtype=np.uint8)
    stage_center = (390.0, 285.0)
    die_center = (408.0, 270.0)
    cv2.circle(image, tuple(map(round, stage_center)), 152, (38, 65, 43), -1, cv2.LINE_AA)
    cv2.circle(image, tuple(map(round, stage_center)), 152, (26, 34, 28), 18, cv2.LINE_AA)

    rect = (die_center, (238.0, 224.0), 17.0)
    quad = np.int32(cv2.boxPoints(rect))
    cv2.fillConvexPoly(image, quad, (126, 132, 130), cv2.LINE_AA)
    texture = np.indices(image.shape[:2]).sum(axis=0) % 9
    target_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(target_mask, quad, 255)
    for channel in range(3):
        values = image[:, :, channel]
        values[target_mask > 0] = np.clip(
            values[target_mask > 0].astype(np.int16) + texture[target_mask > 0] - 4,
            0,
            255,
        ).astype(np.uint8)
    return image, die_center, stage_center


def test_adaptive_detector_finds_low_exposure_bright_square_and_stage():
    image, expected_die_center, expected_stage_center = _low_exposure_square_target()

    die_contour, _ = find_die_contour(image)
    assert die_contour is not None
    stage_ellipse, stage_mask = find_stage_ellipse(image, die_contour)
    assert stage_ellipse is not None

    die = die_metrics(die_contour, image.shape)
    stage = stage_metrics(stage_ellipse, stage_mask, image.shape)
    clarity = clarity_metrics(image, die_contour)

    assert die["die_center_x_px"] == pytest.approx(expected_die_center[0], abs=3.0)
    assert die["die_center_y_px"] == pytest.approx(expected_die_center[1], abs=3.0)
    assert stage["stage_center_x_px"] == pytest.approx(expected_stage_center[0], abs=12.0)
    assert stage["stage_center_y_px"] == pytest.approx(expected_stage_center[1], abs=12.0)
    assert die["die_aspect_ratio"] < 1.15
    assert clarity["clarity_score"] > 0.45


def test_adaptive_detector_rejects_empty_dark_frame():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    die_contour, _ = find_die_contour(image)
    stage_ellipse, _ = find_stage_ellipse(image, die_contour)

    assert die_contour is None
    assert stage_ellipse is None
