"""
TS-FlyAlign - Real wafer/die photo validation.

The real captures contain a square die on a green circular wafer/stage target.
Depending on illumination and material reflectivity the die can be either
bright or dark. They are not the synthetic 3-Mark layout, so this script
validates the real-image subtask that is visible in the data:

1. Adaptive die extraction and center/orientation fitting
2. Green circular stage/wafer center fitting
3. Relative die-to-stage offset, quality score, and safety decision

Outputs are written to data/results/real_wafer_validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alignment_common import ensure_parent, imread_chinese, imwrite_chinese


DECISION_EXECUTE = "execute_compensation"
DECISION_RECAPTURE = "slowdown_recapture"
DECISION_ALARM = "alarm_no_compensation"
BASELINE_EXECUTE_THRESHOLD = 0.84
BASELINE_RECAPTURE_THRESHOLD = 0.62
REAL_EXECUTE_THRESHOLD = 0.74
REAL_RECAPTURE_THRESHOLD = 0.62
REAL_OFFSET_RATIO_LIMIT = 0.35


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _quadrilateral_from_contour(contour: np.ndarray) -> Tuple[np.ndarray, str]:
    # The real die boundary often has a soft green halo. A fitted rotated
    # rectangle is more stable than polygon approximation for center validation.
    return cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32), "min_area_rect"


def _odd_kernel(image_shape: Tuple[int, ...], divisor: float, minimum: int, maximum: int) -> int:
    value = int(round(min(image_shape[:2]) / divisor))
    value = max(minimum, min(maximum, value))
    return value if value % 2 else value + 1


def _find_bright_die_contour(image: np.ndarray) -> Tuple[np.ndarray | None, np.ndarray]:
    """Find a reflective square die without relying on a fixed gray threshold."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_size = _odd_kernel(gray.shape, 420.0, 3, 7)
    gray_blur = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    _, mask = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    open_size = _odd_kernel(gray.shape, 320.0, 3, 9)
    close_size = _odd_kernel(gray.shape, 145.0, 7, 19)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8))

    height, width = gray.shape
    image_area = float(width * height)
    min_area = image_area * 0.018
    max_area = image_area * 0.30
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    best_contour = None
    best_score = -1e18

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 3 or y <= 3 or x + w >= width - 3 or y + h >= height - 3:
            continue
        (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(contour)
        if min(rect_w, rect_h) <= 1.0:
            continue
        aspect = max(rect_w, rect_h) / min(rect_w, rect_h)
        fill = area / max(float(rect_w * rect_h), 1.0)
        if aspect > 1.65 or fill < 0.70:
            continue

        target_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(target_mask, [contour], -1, 255, -1)
        ring_size = _odd_kernel(gray.shape, 120.0, 9, 25)
        outer = cv2.dilate(target_mask, np.ones((ring_size, ring_size), np.uint8), iterations=1)
        ring = cv2.subtract(outer, target_mask)
        inside_values = gray[target_mask > 0]
        outside_values = gray[ring > 0]
        if inside_values.size == 0 or outside_values.size == 0:
            continue
        contrast = float(np.mean(inside_values) - np.mean(outside_values))
        if contrast < 12.0:
            continue

        center = np.asarray(cv2.minAreaRect(contour)[0], dtype=np.float32)
        distance_ratio = float(np.linalg.norm(center - image_center)) / max(float(np.hypot(width, height)), 1.0)
        score = area * fill * min(contrast, 120.0) / (1.0 + abs(aspect - 1.0) + distance_ratio)
        if score > best_score:
            best_score = score
            best_contour = contour

    selected_mask = np.zeros(gray.shape, dtype=np.uint8)
    if best_contour is not None:
        cv2.drawContours(selected_mask, [best_contour], -1, 255, -1)
    return best_contour, selected_mask


def _find_dark_die_contour(image: np.ndarray) -> Tuple[np.ndarray | None, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]

    # Use a strict dark-target threshold. A looser threshold merges the gray
    # background with the die in low-exposure captures. The saturation gate
    # removes the green stage rim/shadow that can otherwise drag the rectangle.
    mask = ((gray_blur < 88) & (saturation < 70)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))

    height, width = gray.shape
    min_area = width * height * 0.012
    max_area = width * height * 0.28
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_contour = None
    best_score = -1e18
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 3 or y <= 3 or x + w >= width - 3 or y + h >= height - 3:
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > 1.8:
            continue
        center = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float32)
        distance_penalty = float(np.linalg.norm(center - image_center)) * 15.0
        score = area - distance_penalty
        if score > best_score:
            best_score = score
            best_contour = contour
    return best_contour, mask


def find_die_contour(image: np.ndarray) -> Tuple[np.ndarray | None, np.ndarray]:
    bright_contour, bright_mask = _find_bright_die_contour(image)
    if bright_contour is not None:
        return bright_contour, bright_mask
    return _find_dark_die_contour(image)


def _circle_from_three_points(points: np.ndarray) -> Tuple[float, float, float] | None:
    (x1, y1), (x2, y2), (x3, y3) = points
    denominator = 2.0 * (
        x1 * (y2 - y3)
        + x2 * (y3 - y1)
        + x3 * (y1 - y2)
    )
    if abs(float(denominator)) < 1e-6:
        return None
    center_x = (
        (x1 * x1 + y1 * y1) * (y2 - y3)
        + (x2 * x2 + y2 * y2) * (y3 - y1)
        + (x3 * x3 + y3 * y3) * (y1 - y2)
    ) / denominator
    center_y = (
        (x1 * x1 + y1 * y1) * (x3 - x2)
        + (x2 * x2 + y2 * y2) * (x1 - x3)
        + (x3 * x3 + y3 * y3) * (x2 - x1)
    ) / denominator
    radius = float(np.hypot(center_x - x1, center_y - y1))
    return float(center_x), float(center_y), radius


def _fit_stage_outer_circle(
    mask: np.ndarray,
    die_center: Tuple[float, float],
    die_long: float,
) -> Tuple[Tuple[float, float], Tuple[float, float], float] | None:
    """Fit visible outer stage arcs while rejecting die-occlusion boundaries."""
    gradient_size = _odd_kernel(mask.shape, 380.0, 3, 7)
    boundary = cv2.morphologyEx(
        mask,
        cv2.MORPH_GRADIENT,
        np.ones((gradient_size, gradient_size), np.uint8),
    )
    points_y, points_x = np.where(boundary > 0)
    if len(points_x) < 80:
        return None
    points = np.column_stack([points_x, points_y]).astype(np.float64)
    if len(points) > 4000:
        points = points[:: max(1, len(points) // 4000)]

    rng = np.random.default_rng(20260724)
    best: Tuple[float, int, float, float, float] | None = None
    die_cx, die_cy = die_center
    expected_radius_ratio = 0.695
    radius_ratio_sigma = 0.018
    inlier_tolerance = max(3.0, die_long * 0.009)
    for _ in range(180):
        sample = points[rng.choice(len(points), 3, replace=False)]
        candidate = _circle_from_three_points(sample)
        if candidate is None:
            continue
        center_x, center_y, radius = candidate
        if not die_long * 0.48 <= radius <= die_long * 0.78:
            continue
        if np.hypot(center_x - die_cx, center_y - die_cy) > die_long * 0.42:
            continue
        residuals = np.abs(np.hypot(points[:, 0] - center_x, points[:, 1] - center_y) - radius)
        inlier_mask = residuals <= inlier_tolerance
        inlier_count = int(np.count_nonzero(inlier_mask))
        if inlier_count < 20:
            continue

        # A partial internal edge can contain more pixels than the actual stage
        # rim. Prefer candidates that cover a broad arc and stay near the
        # stable holder-to-die scale observed under the fixed camera setup.
        inlier_angles = np.arctan2(
            points[inlier_mask, 1] - center_y,
            points[inlier_mask, 0] - center_x,
        )
        angle_bins = np.floor((inlier_angles + np.pi) * (36.0 / (2.0 * np.pi))).astype(np.int32)
        angular_coverage = int(np.unique(np.clip(angle_bins, 0, 35)).size)
        coverage_weight = 0.6 + 0.4 * (angular_coverage / 36.0)
        radius_ratio = radius / die_long
        radius_weight = math.exp(
            -0.5 * ((radius_ratio - expected_radius_ratio) / radius_ratio_sigma) ** 2
        )
        robust_score = float(inlier_count) * coverage_weight * radius_weight
        if best is None or robust_score > best[0]:
            best = (robust_score, inlier_count, center_x, center_y, radius)

    if best is None or best[1] < max(80, int(len(points) * 0.10)):
        return None
    _, _, center_x, center_y, radius = best
    for _ in range(2):
        residuals = np.abs(np.hypot(points[:, 0] - center_x, points[:, 1] - center_y) - radius)
        inliers = points[residuals <= max(4.0, die_long * 0.012)]
        if len(inliers) < 20:
            break
        design = np.column_stack([2.0 * inliers[:, 0], 2.0 * inliers[:, 1], np.ones(len(inliers))])
        target = inliers[:, 0] ** 2 + inliers[:, 1] ** 2
        solution, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        center_x, center_y, constant = solution
        radius = float(np.sqrt(max(constant + center_x * center_x + center_y * center_y, 0.0)))
    return ((float(center_x), float(center_y)), (2.0 * radius, 2.0 * radius), 0.0)


def _guided_stage_ellipse(
    image: np.ndarray,
    die_contour: np.ndarray,
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float], float] | None, np.ndarray]:
    """Fit the dim green circular stage in a target-relative search region."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    green = (
        (hue >= 35)
        & (hue <= 105)
        & (saturation >= 18)
        & (value >= 7)
    ).astype(np.uint8) * 255

    (die_cx, die_cy), (die_w, die_h), _ = cv2.minAreaRect(die_contour)
    die_long = max(float(die_w), float(die_h))
    if die_long <= 1.0:
        return None, np.zeros(image.shape[:2], dtype=np.uint8)

    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    search_radius = die_long * 0.92
    search_mask = (
        (xx - float(die_cx)) ** 2 + (yy - float(die_cy)) ** 2 <= search_radius ** 2
    ).astype(np.uint8) * 255
    mask = cv2.bitwise_and(green, search_mask)
    cv2.drawContours(mask, [die_contour], -1, 0, -1)
    open_size = _odd_kernel(mask.shape, 420.0, 3, 7)
    close_size = _odd_kernel(mask.shape, 145.0, 7, 19)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8))

    points_y, points_x = np.where(mask > 0)
    if len(points_x) < image.shape[0] * image.shape[1] * 0.008:
        return None, mask
    outer_circle = _fit_stage_outer_circle(mask, (float(die_cx), float(die_cy)), die_long)
    if outer_circle is not None:
        return outer_circle, mask

    points = np.column_stack([points_x, points_y]).astype(np.float32)
    sample_step = max(1, len(points) // 40000)
    sampled_points = np.ascontiguousarray(points[::sample_step].reshape(-1, 1, 2), dtype=np.float32)
    ellipse = cv2.fitEllipse(sampled_points)
    (stage_cx, stage_cy), (stage_w, stage_h), _ = ellipse
    stage_long = max(float(stage_w), float(stage_h))
    stage_short = min(float(stage_w), float(stage_h))
    center_distance = float(np.hypot(stage_cx - die_cx, stage_cy - die_cy))
    if (
        stage_short <= 1.0
        or stage_long / stage_short > 1.35
        or stage_long < die_long * 0.92
        or stage_long > die_long * 1.60
        or center_distance > die_long * 0.40
    ):
        return None, mask
    return ellipse, mask


def find_stage_ellipse(
    image: np.ndarray,
    die_contour: np.ndarray | None = None,
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float], float] | None, np.ndarray]:
    if die_contour is not None:
        guided_ellipse, guided_mask = _guided_stage_ellipse(image, die_contour)
        if guided_ellipse is not None:
            return guided_ellipse, guided_mask

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue, green, red = cv2.split(cv2.GaussianBlur(image, (5, 5), 0))

    # Green/cyan circular stage. The die occludes part of it, so fit an ellipse
    # to all remaining green-stage pixels instead of requiring a closed contour.
    hue_mask = cv2.inRange(
        hsv,
        np.array((35, 36, 36), dtype=np.uint8),
        np.array((95, 255, 255), dtype=np.uint8),
    )
    channel_average = cv2.addWeighted(blue, 0.5, red, 0.5, 0.0)
    green_excess = cv2.subtract(green, channel_average)
    excess_mask = cv2.inRange(green_excess, 19, 255)
    mask = cv2.bitwise_or(hue_mask, excess_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = mask.shape
    min_area = width * height * 0.015
    candidates: List[np.ndarray] = []
    for contour in contours:
        if len(contour) < 20:
            continue
        area = float(cv2.contourArea(contour))
        if area >= min_area:
            candidates.append(contour)
    if not candidates:
        return None, mask
    merged = np.vstack(candidates)
    if len(merged) < 20:
        return None, mask
    ellipse = cv2.fitEllipse(merged)
    return ellipse, mask


def die_metrics(contour: np.ndarray, image_shape: Tuple[int, int, int]) -> Dict[str, object]:
    height, width = image_shape[:2]
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    quad, method = _quadrilateral_from_contour(contour)
    center_x, center_y = np.mean(quad, axis=0).astype(float)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 4.0 * math.pi * area / max(perimeter * perimeter, 1e-6)
    rect = cv2.minAreaRect(contour)
    (_, _), (rect_w, rect_h), angle = rect
    rect_w = float(rect_w)
    rect_h = float(rect_h)
    if rect_w < rect_h:
        rect_w, rect_h = rect_h, rect_w
        angle += 90.0
    if angle < 0:
        angle += 180.0
    x, y, w, h = cv2.boundingRect(contour)
    return {
        "die_center_x_px": float(center_x),
        "die_center_y_px": float(center_y),
        "die_center_offset_x_px": float(center_x - image_center[0]),
        "die_center_offset_y_px": float(center_y - image_center[1]),
        "die_center_offset_radius_px": float(math.hypot(center_x - image_center[0], center_y - image_center[1])),
        "die_area_px": area,
        "die_rect_long_px": rect_w,
        "die_rect_short_px": rect_h,
        "die_aspect_ratio": rect_w / max(rect_h, 1.0),
        "die_angle_deg": float(angle),
        "die_circularity": float(circularity),
        "die_bbox_x_px": float(x),
        "die_bbox_y_px": float(y),
        "die_bbox_w_px": float(w),
        "die_bbox_h_px": float(h),
        "die_center_method": method,
        "die_quad_points": quad.reshape(-1).tolist(),
    }


def stage_metrics(ellipse, mask: np.ndarray, image_shape: Tuple[int, int, int]) -> Dict[str, object]:
    (cx, cy), (major, minor), angle = ellipse
    if major < minor:
        major, minor = minor, major
        angle += 90.0
    ellipse_area = math.pi * (major / 2.0) * (minor / 2.0)
    green_area = float(np.count_nonzero(mask))
    edge_completeness = _clip01(green_area / max(ellipse_area, 1.0))
    height, width = image_shape[:2]
    return {
        "stage_center_x_px": float(cx),
        "stage_center_y_px": float(cy),
        "stage_center_offset_x_px": float(cx - width / 2.0),
        "stage_center_offset_y_px": float(cy - height / 2.0),
        "stage_center_offset_radius_px": float(math.hypot(cx - width / 2.0, cy - height / 2.0)),
        "stage_major_px": float(major),
        "stage_minor_px": float(minor),
        "stage_angle_deg": float(angle),
        "stage_area_px": float(green_area),
        "stage_edge_completeness": edge_completeness,
    }


def clarity_metrics(image: np.ndarray, contour: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    target = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(target, [contour], -1, 255, -1)

    kernel = np.ones((13, 13), np.uint8)
    inner = cv2.erode(target, kernel, iterations=1)
    outer = cv2.dilate(target, kernel, iterations=1)
    boundary_band = cv2.subtract(outer, inner)
    outside_ring = cv2.subtract(outer, target)
    inside_ring = cv2.subtract(target, inner)

    inside_values = gray[inside_ring > 0]
    outside_values = gray[outside_ring > 0]
    if len(inside_values) == 0 or len(outside_values) == 0:
        edge_contrast = 0.0
    else:
        edge_contrast = abs(float(np.mean(outside_values)) - float(np.mean(inside_values)))

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(grad_x, grad_y)
    edge_gradient = float(np.mean(grad[boundary_band > 0])) if np.any(boundary_band > 0) else 0.0

    contrast_score = _clip01((edge_contrast - 12.0) / 58.0)
    gradient_score = _clip01((edge_gradient - 10.0) / 75.0)
    clarity = 0.6 * contrast_score + 0.4 * gradient_score
    return {
        "edge_contrast": float(edge_contrast),
        "edge_gradient": float(edge_gradient),
        "edge_contrast_score": float(contrast_score),
        "edge_gradient_score": float(gradient_score),
        "clarity_score": float(clarity),
    }


def decision_from_quality(
    q: float,
    relative_offset: float,
    execute_threshold: float,
    recapture_threshold: float,
    relative_offset_ratio: float | None = None,
) -> Tuple[str, str]:
    if q >= execute_threshold:
        decision = DECISION_EXECUTE
        reason = "quality passed"
    elif q >= recapture_threshold:
        decision = DECISION_RECAPTURE
        reason = "quality below execute threshold"
    else:
        decision = DECISION_ALARM
        reason = "quality below recapture threshold"
    if relative_offset_ratio is not None and relative_offset_ratio > REAL_OFFSET_RATIO_LIMIT:
        decision = DECISION_ALARM
        reason = "die-to-stage offset exceeds safety boundary"
    return decision, reason


def compute_quality_and_decision(
    row: Dict[str, object],
    execute_threshold: float = REAL_EXECUTE_THRESHOLD,
    recapture_threshold: float = REAL_RECAPTURE_THRESHOLD,
) -> Dict[str, object]:
    aspect = float(row["die_aspect_ratio"])
    die_geometry = _clip01(1.0 - abs(aspect - 1.0) / 0.55)
    die_area = float(row["die_area_px"])
    expected_area = float(row["die_rect_long_px"]) * float(row["die_rect_short_px"])
    fill_score = _clip01(die_area / max(expected_area, 1.0))
    stage_score = _clip01(float(row.get("stage_edge_completeness", 0.0)) / 0.55)
    sharpness = float(row["clarity_score"])
    q = 0.35 * die_geometry + 0.25 * fill_score + 0.20 * stage_score + 0.20 * sharpness

    relative_offset = float(row.get("die_to_stage_offset_radius_px", 0.0))
    stage_radius = max(float(row.get("stage_minor_px", 0.0)) / 2.0, 1.0)
    relative_offset_ratio = relative_offset / stage_radius
    baseline_decision, baseline_reason = decision_from_quality(
        q,
        relative_offset,
        BASELINE_EXECUTE_THRESHOLD,
        BASELINE_RECAPTURE_THRESHOLD,
        relative_offset_ratio,
    )
    decision, reason = decision_from_quality(
        q,
        relative_offset,
        execute_threshold,
        recapture_threshold,
        relative_offset_ratio,
    )
    return {
        "geometry_score": float(die_geometry),
        "area_score": float(fill_score),
        "stage_score": float(stage_score),
        "quality_score": float(q),
        "relative_offset_ratio": float(relative_offset_ratio),
        "offset_ratio_limit": float(REAL_OFFSET_RATIO_LIMIT),
        "policy_name": "real_photo_policy",
        "execute_threshold": float(execute_threshold),
        "recapture_threshold": float(recapture_threshold),
        "baseline_execute_threshold": float(BASELINE_EXECUTE_THRESHOLD),
        "baseline_recapture_threshold": float(BASELINE_RECAPTURE_THRESHOLD),
        "baseline_decision": baseline_decision,
        "baseline_decision_reason": baseline_reason,
        "decision": decision,
        "decision_reason": reason,
    }


def draw_overlay(
    image: np.ndarray,
    die_contour: np.ndarray | None,
    stage_ellipse,
    row: Dict[str, object],
    image_name: str,
) -> np.ndarray:
    vis = image.copy()
    if stage_ellipse is not None:
        cv2.ellipse(vis, stage_ellipse, (255, 180, 0), 4, cv2.LINE_AA)
        sc = (int(round(float(row["stage_center_x_px"]))), int(round(float(row["stage_center_y_px"]))))
        cv2.drawMarker(vis, sc, (255, 180, 0), cv2.MARKER_CROSS, 38, 3, cv2.LINE_AA)
    if die_contour is not None:
        quad = np.asarray(row["die_quad_points"], dtype=np.float32).reshape(4, 2).astype(np.int32)
        cv2.drawContours(vis, [die_contour], -1, (0, 255, 0), 3)
        cv2.drawContours(vis, [quad], -1, (0, 0, 255), 3)
        dc = (int(round(float(row["die_center_x_px"]))), int(round(float(row["die_center_y_px"]))))
        cv2.drawMarker(vis, dc, (0, 255, 255), cv2.MARKER_CROSS, 38, 3, cv2.LINE_AA)
        if stage_ellipse is not None:
            sc = (int(round(float(row["stage_center_x_px"]))), int(round(float(row["stage_center_y_px"]))))
            cv2.line(vis, sc, dc, (0, 128, 255), 3, cv2.LINE_AA)

    texts = [
        image_name,
        f"die=({row.get('die_center_x_px', 0):.1f},{row.get('die_center_y_px', 0):.1f}) px",
        f"stage=({row.get('stage_center_x_px', 0):.1f},{row.get('stage_center_y_px', 0):.1f}) px",
        f"relative={row.get('die_to_stage_offset_radius_px', 0):.1f}px angle={row.get('die_angle_deg', 0):.2f}deg",
        f"Q={row.get('quality_score', 0):.3f} decision={row.get('decision', 'n/a')}",
    ]
    for idx, text in enumerate(texts):
        y = 38 + idx * 32
        cv2.putText(vis, text, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, text, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def save_contact_sheet(overlay_paths: List[Path], output_path: Path) -> None:
    thumbs = []
    for path in overlay_paths:
        image = imread_chinese(str(path))
        if image is None:
            continue
        scale = 330 / image.shape[1]
        thumbs.append(cv2.resize(image, (330, int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA))
    if not thumbs:
        return
    rows = []
    for idx in range(0, len(thumbs), 4):
        row = thumbs[idx : idx + 4]
        max_h = max(item.shape[0] for item in row)
        padded = []
        for item in row:
            if item.shape[0] < max_h:
                item = cv2.copyMakeBorder(item, 0, max_h - item.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            padded.append(item)
        while len(padded) < 4:
            padded.append(np.zeros((max_h, 330, 3), dtype=np.uint8))
        rows.append(cv2.hconcat(padded))
    sheet = cv2.vconcat(rows)
    imwrite_chinese(str(output_path), sheet)


def summarize(rows: List[Dict[str, object]], total_images: int, failed: List[str]) -> Dict[str, object]:
    quality = np.array([float(row["quality_score"]) for row in rows], dtype=np.float32)
    relative = np.array([float(row["die_to_stage_offset_radius_px"]) for row in rows], dtype=np.float32)
    die_x = np.array([float(row["die_center_x_px"]) for row in rows], dtype=np.float32)
    die_y = np.array([float(row["die_center_y_px"]) for row in rows], dtype=np.float32)
    stage_x = np.array([float(row["stage_center_x_px"]) for row in rows], dtype=np.float32)
    stage_y = np.array([float(row["stage_center_y_px"]) for row in rows], dtype=np.float32)
    decisions = {name: sum(1 for row in rows if row["decision"] == name) for name in (DECISION_EXECUTE, DECISION_RECAPTURE, DECISION_ALARM)}
    baseline_decisions = {name: sum(1 for row in rows if row["baseline_decision"] == name) for name in (DECISION_EXECUTE, DECISION_RECAPTURE, DECISION_ALARM)}
    return {
        "num_images": total_images,
        "num_valid_detections": len(rows),
        "success_rate_percent": float(len(rows) / max(total_images, 1) * 100.0),
        "failed_images": failed,
        "die_center_x_std_px": float(die_x.std()) if len(rows) else None,
        "die_center_y_std_px": float(die_y.std()) if len(rows) else None,
        "stage_center_x_std_px": float(stage_x.std()) if len(rows) else None,
        "stage_center_y_std_px": float(stage_y.std()) if len(rows) else None,
        "relative_offset_mean_px": float(relative.mean()) if len(rows) else None,
        "relative_offset_p95_px": float(np.percentile(relative, 95)) if len(rows) else None,
        "quality_mean": float(quality.mean()) if len(rows) else None,
        "quality_min": float(quality.min()) if len(rows) else None,
        "quality_max": float(quality.max()) if len(rows) else None,
        "policy_name": rows[0].get("policy_name", "real_photo_policy") if rows else None,
        "execute_threshold": rows[0].get("execute_threshold") if rows else None,
        "recapture_threshold": rows[0].get("recapture_threshold") if rows else None,
        "baseline_execute_threshold": BASELINE_EXECUTE_THRESHOLD,
        "baseline_recapture_threshold": BASELINE_RECAPTURE_THRESHOLD,
        "baseline_decision_counts": baseline_decisions,
        "decision_counts": decisions,
    }


def save_metric_figure(rows: List[Dict[str, object]], output_path: Path) -> None:
    indices = np.arange(1, len(rows) + 1)
    rel = np.array([float(row["die_to_stage_offset_radius_px"]) for row in rows], dtype=np.float32)
    q = np.array([float(row["quality_score"]) for row in rows], dtype=np.float32)
    angles = np.array([float(row["die_angle_deg"]) for row in rows], dtype=np.float32)
    die_x = np.array([float(row["die_center_x_px"]) for row in rows], dtype=np.float32)
    die_y = np.array([float(row["die_center_y_px"]) for row in rows], dtype=np.float32)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    axes[0, 0].scatter(die_x, die_y, c=indices, s=48, cmap="viridis")
    axes[0, 0].set_title("Real Wafer/Die Centers")
    axes[0, 0].set_xlabel("die center x (px)")
    axes[0, 0].set_ylabel("die center y (px)")
    axes[0, 0].grid(True, alpha=0.25)

    axes[0, 1].plot(indices, rel, marker="o", linewidth=2, color="#0c46d4")
    axes[0, 1].set_title("Die-to-Stage Relative Offset")
    axes[0, 1].set_xlabel("image index")
    axes[0, 1].set_ylabel("offset (px)")
    axes[0, 1].grid(True, alpha=0.25)

    axes[1, 0].plot(indices, q, marker="o", linewidth=2, color="#059669")
    execute_threshold = float(rows[0].get("execute_threshold", REAL_EXECUTE_THRESHOLD))
    recapture_threshold = float(rows[0].get("recapture_threshold", REAL_RECAPTURE_THRESHOLD))
    axes[1, 0].axhline(execute_threshold, color="#22c55e", linestyle="--", linewidth=1.5, label="real execute")
    axes[1, 0].axhline(recapture_threshold, color="#f59e0b", linestyle="--", linewidth=1.5, label="recapture")
    axes[1, 0].axhline(BASELINE_EXECUTE_THRESHOLD, color="#64748b", linestyle=":", linewidth=1.5, label="baseline execute")
    axes[1, 0].set_title("Quality Score Q")
    axes[1, 0].set_xlabel("image index")
    axes[1, 0].set_ylabel("Q")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].plot(indices, angles, marker="o", linewidth=2, color="#d97706")
    axes[1, 1].set_title("Die Orientation")
    axes[1, 1].set_xlabel("image index")
    axes[1, 1].set_ylabel("angle (deg)")
    axes[1, 1].grid(True, alpha=0.25)

    ensure_parent(str(output_path))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    ensure_parent(str(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_policy_comparison(rows: List[Dict[str, object]], output_path: Path) -> None:
    q = np.array([float(row["quality_score"]) for row in rows], dtype=np.float32)
    labels = ["baseline\n0.84/0.62", "real-photo\n0.74/0.62"]
    execute_counts = [
        sum(1 for row in rows if row["baseline_decision"] == DECISION_EXECUTE),
        sum(1 for row in rows if row["decision"] == DECISION_EXECUTE),
    ]
    recapture_counts = [
        sum(1 for row in rows if row["baseline_decision"] == DECISION_RECAPTURE),
        sum(1 for row in rows if row["decision"] == DECISION_RECAPTURE),
    ]
    alarm_counts = [
        sum(1 for row in rows if row["baseline_decision"] == DECISION_ALARM),
        sum(1 for row in rows if row["decision"] == DECISION_ALARM),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    bins = np.linspace(0.55, 0.90, 15)
    axes[0].hist(q, bins=bins, color="#0f766e", alpha=0.82)
    axes[0].axvline(BASELINE_EXECUTE_THRESHOLD, color="#64748b", linestyle=":", linewidth=2, label="baseline execute")
    axes[0].axvline(REAL_EXECUTE_THRESHOLD, color="#16a34a", linestyle="--", linewidth=2, label="real-photo execute")
    axes[0].axvline(REAL_RECAPTURE_THRESHOLD, color="#f59e0b", linestyle="--", linewidth=2, label="recapture")
    axes[0].set_title("Real Photo Q Distribution")
    axes[0].set_xlabel("Q")
    axes[0].set_ylabel("count")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend()

    x = np.arange(len(labels))
    axes[1].bar(x, execute_counts, color="#16a34a", label="execute")
    axes[1].bar(x, recapture_counts, bottom=execute_counts, color="#f59e0b", label="recapture")
    bottom = np.array(execute_counts) + np.array(recapture_counts)
    axes[1].bar(x, alarm_counts, bottom=bottom, color="#dc2626", label="alarm")
    axes[1].set_xticks(x, labels)
    axes[1].set_title("Decision Policy Comparison")
    axes[1].set_ylabel("image count")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend()

    ensure_parent(str(output_path))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--image-dir", default=str(project_root.parents[0] / "实拍晶元照片"))
    parser.add_argument("--output-dir", default=str(project_root / "data" / "results" / "real_wafer_validation"))
    parser.add_argument("--execute-threshold", type=float, default=REAL_EXECUTE_THRESHOLD)
    parser.add_argument("--recapture-threshold", type=float, default=REAL_RECAPTURE_THRESHOLD)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted([*image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg"), *image_dir.glob("*.png"), *image_dir.glob("*.bmp")])
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    rows: List[Dict[str, object]] = []
    failed: List[str] = []
    overlay_paths: List[Path] = []
    print("=" * 72)
    print("Real wafer/die photo validation")
    print("=" * 72)
    print(f"Image directory: {image_dir}")
    print(f"Num images: {len(image_paths)}")

    for image_path in image_paths:
        image = imread_chinese(str(image_path))
        if image is None:
            failed.append(image_path.name)
            continue
        die_contour, _die_mask = find_die_contour(image)
        stage_ellipse, stage_mask = find_stage_ellipse(image, die_contour)
        if die_contour is None or stage_ellipse is None:
            failed.append(image_path.name)
            continue

        row: Dict[str, object] = {"image_name": image_path.name}
        row.update(die_metrics(die_contour, image.shape))
        row.update(stage_metrics(stage_ellipse, stage_mask, image.shape))
        row["die_to_stage_offset_x_px"] = float(row["die_center_x_px"]) - float(row["stage_center_x_px"])
        row["die_to_stage_offset_y_px"] = float(row["die_center_y_px"]) - float(row["stage_center_y_px"])
        row["die_to_stage_offset_radius_px"] = float(math.hypot(float(row["die_to_stage_offset_x_px"]), float(row["die_to_stage_offset_y_px"])))
        row.update(clarity_metrics(image, die_contour))
        row.update(
            compute_quality_and_decision(
                row,
                execute_threshold=args.execute_threshold,
                recapture_threshold=args.recapture_threshold,
            )
        )
        rows.append(row)

        overlay = draw_overlay(image, die_contour, stage_ellipse, row, image_path.name)
        overlay_path = overlay_dir / f"overlay_{image_path.stem}.png"
        imwrite_chinese(str(overlay_path), overlay)
        overlay_paths.append(overlay_path)
        print(
            f"  {image_path.name}: die=({row['die_center_x_px']:.1f},{row['die_center_y_px']:.1f}) "
            f"stage=({row['stage_center_x_px']:.1f},{row['stage_center_y_px']:.1f}) "
            f"rel={row['die_to_stage_offset_radius_px']:.1f}px Q={row['quality_score']:.3f}"
        )

    if not rows:
        raise RuntimeError("No valid wafer/die detections.")

    csv_path = output_dir / "real_wafer_detection_results.csv"
    summary_path = output_dir / "real_wafer_detection_summary.json"
    fig_path = output_dir / "real_wafer_detection_summary.png"
    contact_path = output_dir / "real_wafer_overlay_contact_sheet.jpg"
    policy_fig_path = output_dir / "real_wafer_policy_comparison.png"
    write_rows(csv_path, rows)
    summary = summarize(rows, len(image_paths), failed)
    ensure_parent(str(summary_path))
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    save_metric_figure(rows, fig_path)
    save_policy_comparison(rows, policy_fig_path)
    save_contact_sheet(overlay_paths, contact_path)

    print("\nSummary")
    print("-" * 72)
    print(f"Success rate: {summary['success_rate_percent']:.1f}%")
    print(f"Relative offset mean: {summary['relative_offset_mean_px']:.2f} px")
    print(f"Relative offset p95: {summary['relative_offset_p95_px']:.2f} px")
    print(f"Quality mean/min/max: {summary['quality_mean']:.3f}/{summary['quality_min']:.3f}/{summary['quality_max']:.3f}")
    print(f"Baseline decision counts: {summary['baseline_decision_counts']}")
    print(f"Decision counts: {summary['decision_counts']}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved figure: {fig_path}")
    print(f"Saved policy figure: {policy_fig_path}")
    print(f"Saved overlay sheet: {contact_path}")


if __name__ == "__main__":
    main()
