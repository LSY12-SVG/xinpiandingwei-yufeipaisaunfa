"""
TS-FlyAlign - Mark Point Detection

Primary path:
1. Fast contour-based candidate extraction
2. Geometry-aware triplet scoring
3. Template matching fallback only when needed
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from alignment_common import IMAGE_CENTER, TEMPLATE_MARKS, imread_chinese
from decision_policy import BASELINE_EXECUTE_THRESHOLD, BASELINE_RECAPTURE_THRESHOLD

TEMPLATE_MATCH_THRESHOLD = 0.55
TEMPLATE_PATCH_SIZE = 51
THRESHOLD_VALUE = 180
MIN_COMPONENT_AREA = 150
MAX_COMPONENT_AREA = 3000
MIN_RADIUS = 8.0
MAX_RADIUS = 35.0
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_SIZE = 8
LOCAL_REFINEMENT_PATCH_SIZE = 41
GEOMETRY_SCORE_FLOOR = 0.55
QUALITY_EXECUTE_THRESHOLD = BASELINE_EXECUTE_THRESHOLD
QUALITY_REVIEW_THRESHOLD = BASELINE_RECAPTURE_THRESHOLD
RIGID_DISTANCE_TOLERANCE = 0.22

TEMPLATE_DISTANCES = np.sort(
    [
        np.linalg.norm(TEMPLATE_MARKS[1] - TEMPLATE_MARKS[0]),
        np.linalg.norm(TEMPLATE_MARKS[2] - TEMPLATE_MARKS[0]),
        np.linalg.norm(TEMPLATE_MARKS[2] - TEMPLATE_MARKS[1]),
    ]
).astype(np.float32)

_TEMPLATE_CACHE: Dict[Tuple[str, Tuple[int, int]], Dict[str, np.ndarray]] = {}


def _normalize_score(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _clip_patch(img_gray: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray | None:
    half = size // 2
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x2 = x1 + size
    y2 = y1 + size
    if x1 < 0 or y1 < 0 or x2 > img_gray.shape[1] or y2 > img_gray.shape[0]:
        return None
    return img_gray[y1:y2, x1:x2]


def _compute_clarity_score(img_gray: np.ndarray) -> float:
    lap_var = float(cv2.Laplacian(img_gray, cv2.CV_32F).var())
    return _normalize_score(lap_var, 45.0, 185.0)


def create_single_mark_template(template_path: str, mark_position: Sequence[int]) -> np.ndarray:
    template = imread_chinese(template_path)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template

    mx, my = int(mark_position[0]), int(mark_position[1])
    half = TEMPLATE_PATCH_SIZE // 2
    patch = template_gray[my - half : my + half + 1, mx - half : mx + half + 1]
    if patch.shape != (TEMPLATE_PATCH_SIZE, TEMPLATE_PATCH_SIZE):
        raise ValueError(f"Failed to extract template patch at ({mx}, {my})")
    return patch


def _get_template_context(template_path: str, mark_position: Sequence[int]) -> Dict[str, np.ndarray]:
    cache_key = (os.path.abspath(template_path), (int(mark_position[0]), int(mark_position[1])))
    if cache_key not in _TEMPLATE_CACHE:
        patch = create_single_mark_template(template_path, mark_position)
        _TEMPLATE_CACHE[cache_key] = {
            "patch": patch,
            "expected_area": np.pi * 20.0 * 20.0,
        }
    return _TEMPLATE_CACHE[cache_key]


def _candidate_template_score(img_gray: np.ndarray, patch: np.ndarray, cx: float, cy: float) -> float:
    local = _clip_patch(img_gray, cx, cy, patch.shape[0])
    if local is None or local.shape != patch.shape:
        return 0.0
    result = cv2.matchTemplate(local, patch, cv2.TM_CCOEFF_NORMED)
    return float(result[0, 0])

def _candidate_from_contour(
    contour: np.ndarray,
    img_gray: np.ndarray,
    template_patch: np.ndarray,
    expected_area: float,
) -> Dict[str, float] | None:
    area = float(cv2.contourArea(contour))
    if area < MIN_COMPONENT_AREA or area > MAX_COMPONENT_AREA:
        return None

    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0:
        return None
    circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
    if circularity < 0.35:
        return None

    (cx, cy), radius = cv2.minEnclosingCircle(contour)
    if radius < MIN_RADIUS or radius > MAX_RADIUS:
        return None

    moments = cv2.moments(contour)
    if moments["m00"] > 1e-6:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

    template_score = _candidate_template_score(img_gray, template_patch, cx, cy)
    area_score = 1.0 - min(abs(area - expected_area) / expected_area, 1.0)
    local_patch = _clip_patch(img_gray, cx, cy, template_patch.shape[0])
    intensity_score = 0.0
    if local_patch is not None:
        intensity_score = _normalize_score(float(local_patch.mean()), 70.0, 180.0)

    return {
        "x_px": float(cx),
        "y_px": float(cy),
        "radius_px": float(radius),
        "area_px": area,
        "circularity": circularity,
        "template_score": template_score,
        "area_score": area_score,
        "intensity_score": intensity_score,
        "source": "threshold",
    }


def _deduplicate_candidates(candidates: List[Dict[str, float]], min_distance: float = 18.0) -> List[Dict[str, float]]:
    candidates = sorted(
        candidates,
        key=lambda item: (item["template_score"] + item["area_score"] + item["circularity"]),
        reverse=True,
    )
    selected: List[Dict[str, float]] = []
    for candidate in candidates:
        if all(
            np.hypot(candidate["x_px"] - existing["x_px"], candidate["y_px"] - existing["y_px"]) >= min_distance
            for existing in selected
        ):
            selected.append(candidate)
    return selected


def _build_threshold_views(img_gray: np.ndarray) -> List[np.ndarray]:
    kernel = np.ones((3, 3), np.uint8)

    _, fixed_binary = cv2.threshold(img_gray, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)
    fixed_binary = cv2.morphologyEx(fixed_binary, cv2.MORPH_OPEN, kernel)
    fixed_binary = cv2.morphologyEx(fixed_binary, cv2.MORPH_CLOSE, kernel)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=(CLAHE_TILE_SIZE, CLAHE_TILE_SIZE))
    normalized = clahe.apply(img_gray)
    normalized = cv2.GaussianBlur(normalized, (5, 5), 0)
    _, otsu_binary = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_binary = cv2.morphologyEx(otsu_binary, cv2.MORPH_OPEN, kernel)
    otsu_binary = cv2.morphologyEx(otsu_binary, cv2.MORPH_CLOSE, kernel)

    return [fixed_binary, otsu_binary]


def _refine_template_candidate(img_gray: np.ndarray, candidate: Dict[str, float], expected_area: float) -> Dict[str, float]:
    if candidate.get("source") != "template":
        return candidate

    local = _clip_patch(img_gray, float(candidate["x_px"]), float(candidate["y_px"]), LOCAL_REFINEMENT_PATCH_SIZE)
    if local is None:
        return candidate

    half = LOCAL_REFINEMENT_PATCH_SIZE // 2
    local_center = np.array([half, half], dtype=np.float32)
    x1 = int(round(float(candidate["x_px"]))) - half
    y1 = int(round(float(candidate["y_px"]))) - half

    thresholds = [254, 252, 250, 248, 245, 242, 238, 232]
    best_centroid = None
    best_score = -1.0
    for threshold_value in thresholds:
        _, binary = cv2.threshold(local, threshold_value, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 250.0 or area > 1600.0:
                continue

            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0:
                continue
            circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
            if circularity < 0.65:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] <= 1e-6:
                continue

            local_x = float(moments["m10"] / moments["m00"])
            local_y = float(moments["m01"] / moments["m00"])
            local_point = np.array([local_x, local_y], dtype=np.float32)
            distance_to_center = float(np.linalg.norm(local_point - local_center))
            if distance_to_center > 4.0:
                continue

            area_score = 1.0 - min(abs(area - expected_area) / expected_area, 1.0)
            score = 0.55 * circularity + 0.35 * area_score + 0.10 * (1.0 - distance_to_center / 4.0)
            if score > best_score:
                best_score = score
                best_centroid = (local_x, local_y)

    if best_centroid is None:
        return candidate

    refined = dict(candidate)
    refined["x_px"] = float(x1 + best_centroid[0])
    refined["y_px"] = float(y1 + best_centroid[1])
    refined["source"] = "template_refined"
    return refined


def _extract_threshold_candidates(img_gray: np.ndarray, template_patch: np.ndarray, expected_area: float) -> List[Dict[str, float]]:
    candidates = []
    for binary in _build_threshold_views(img_gray):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            candidate = _candidate_from_contour(contour, img_gray, template_patch, expected_area)
            if candidate is not None:
                candidates.append(candidate)
    return _deduplicate_candidates(candidates)


def _extract_template_candidates(img_gray: np.ndarray, template_patch: np.ndarray) -> List[Dict[str, float]]:
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    result = cv2.matchTemplate(blurred, template_patch, cv2.TM_CCOEFF_NORMED)
    maxima = cv2.dilate(result, np.ones((9, 9), np.float32))
    ys, xs = np.where((result >= TEMPLATE_MATCH_THRESHOLD) & (result == maxima))

    candidates: List[Dict[str, float]] = []
    half_w = template_patch.shape[1] / 2.0
    half_h = template_patch.shape[0] / 2.0
    for x, y in zip(xs.tolist(), ys.tolist()):
        candidates.append(
            {
                "x_px": float(x + half_w),
                "y_px": float(y + half_h),
                "radius_px": 20.0,
                "area_px": float(np.pi * 20.0 * 20.0),
                "circularity": 1.0,
                "template_score": float(result[y, x]),
                "area_score": 1.0,
                "intensity_score": 1.0,
                "source": "template",
            }
        )
    return _deduplicate_candidates(candidates, min_distance=22.0)


def _score_triplet(candidates: Sequence[Dict[str, float]], clarity_score: float) -> Tuple[float, Dict[str, float]]:
    points = np.array([[item["x_px"], item["y_px"]] for item in candidates], dtype=np.float32)
    distances = np.sort(
        [
            np.linalg.norm(points[1] - points[0]),
            np.linalg.norm(points[2] - points[0]),
            np.linalg.norm(points[2] - points[1]),
        ]
    )
    scale = float(np.mean(distances / TEMPLATE_DISTANCES))
    expected = TEMPLATE_DISTANCES * scale
    distance_error = float(np.mean(np.abs(distances - expected) / np.maximum(expected, 1.0)))
    geometry_score = max(0.0, 1.0 - distance_error / RIGID_DISTANCE_TOLERANCE)

    triangle_area = abs(np.cross(points[1] - points[0], points[2] - points[0])) / 2.0
    if triangle_area < 800.0:
        geometry_score = 0.0

    template_score = float(np.mean([item["template_score"] for item in candidates]))
    area_values = np.array([item["area_px"] for item in candidates], dtype=np.float32)
    area_consistency = max(0.0, 1.0 - float(np.std(area_values) / np.maximum(np.mean(area_values), 1.0)))
    candidate_stability = max(0.0, 1.0 - abs(len(candidates) - 3) * 0.05)

    quality_score = (
        0.40 * template_score
        + 0.30 * geometry_score
        + 0.20 * clarity_score
        + 0.10 * area_consistency
    )

    return quality_score, {
        "template_match": template_score,
        "geometry": geometry_score,
        "clarity": clarity_score,
        "area_consistency": area_consistency,
        "candidate_stability": candidate_stability,
    }


def _assign_template_order(candidates: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
    points = np.asarray([[item["x_px"], item["y_px"]] for item in candidates], dtype=np.float32)
    template_order = np.argsort(
        np.arctan2(TEMPLATE_MARKS[:, 1] - IMAGE_CENTER[1], TEMPLATE_MARKS[:, 0] - IMAGE_CENTER[0])
    )
    point_order = np.argsort(np.arctan2(points[:, 1] - IMAGE_CENTER[1], points[:, 0] - IMAGE_CENTER[0]))
    assigned: List[Dict[str, float]] = [None, None, None]  # type: ignore[assignment]
    for template_rank, point_idx in zip(template_order.tolist(), point_order.tolist()):
        candidate = dict(candidates[point_idx])
        candidate["mark_id"] = int(template_rank)
        assigned[template_rank] = candidate
    return assigned


def _refine_selected_marks(
    img_gray: np.ndarray,
    marks: Sequence[Dict[str, float]],
    template_patch: np.ndarray,
    expected_area: float,
) -> List[Dict[str, float]]:
    refined = []
    for mark in marks:
        updated = _refine_template_candidate(img_gray, dict(mark), expected_area)
        updated["template_score"] = _candidate_template_score(
            img_gray,
            template_patch,
            float(updated["x_px"]),
            float(updated["y_px"]),
        )
        refined.append(updated)
    return refined


def _select_best_triplet(candidates: List[Dict[str, float]], clarity_score: float):
    if len(candidates) < 3:
        return None

    best_quality = -1.0
    best_triplet = None
    best_scores = None
    top_candidates = candidates[:10]
    for triplet in itertools.combinations(top_candidates, 3):
        quality_score, score_parts = _score_triplet(triplet, clarity_score)
        if score_parts["geometry"] <= 0:
            continue
        if quality_score > best_quality:
            best_quality = quality_score
            best_triplet = triplet
            best_scores = score_parts

    if best_triplet is None:
        return None

    marks = _assign_template_order(best_triplet)
    return {
        "marks": marks,
        "quality_score": best_quality,
        "scores": best_scores,
    }


def detect_marks(image_or_path, template_path: str, mark_position=(180, 180)) -> Dict[str, object]:
    if isinstance(image_or_path, str):
        image = imread_chinese(image_or_path)
        image_name = os.path.basename(image_or_path)
    else:
        image = image_or_path
        image_name = None

    if image is None:
        return {
            "success": False,
            "marks": [],
            "quality_score": 0.0,
            "scores": {},
            "failure_reason": "image_not_found",
            "candidate_count": 0,
            "image_name": image_name,
        }

    img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    clarity_score = _compute_clarity_score(img_gray)
    template_ctx = _get_template_context(template_path, mark_position)
    template_patch = template_ctx["patch"]
    expected_area = float(template_ctx["expected_area"])

    threshold_candidates = _extract_threshold_candidates(img_gray, template_patch, expected_area)
    threshold_ranked = sorted(
        threshold_candidates,
        key=lambda item: (item["template_score"] + item["area_score"] + item["circularity"]),
        reverse=True,
    )
    selected = _select_best_triplet(threshold_ranked, clarity_score)

    failure_reason = ""
    all_candidates = threshold_ranked
    if selected is None or selected["scores"]["geometry"] < GEOMETRY_SCORE_FLOOR:
        template_candidates = _extract_template_candidates(img_gray, template_patch)
        all_candidates = _deduplicate_candidates(threshold_ranked + template_candidates)
        all_candidates = sorted(
            all_candidates,
            key=lambda item: (item["template_score"] + item["area_score"] + item["circularity"]),
            reverse=True,
        )
        selected = _select_best_triplet(all_candidates, clarity_score)
        failure_reason = "fallback_template_match"

    if selected is None:
        return {
            "success": False,
            "marks": [],
            "quality_score": 0.0,
            "scores": {
                "template_match": 0.0,
                "geometry": 0.0,
                "clarity": clarity_score,
                "area_consistency": 0.0,
                "candidate_stability": _normalize_score(len(all_candidates), 0.0, 3.0),
            },
            "failure_reason": "insufficient_consistent_candidates",
            "candidate_count": len(all_candidates),
            "image_name": image_name,
        }

    quality_score = float(selected["quality_score"])
    refined_marks = _refine_selected_marks(img_gray, selected["marks"], template_patch, expected_area)
    selected["marks"] = _assign_template_order(refined_marks)
    if quality_score >= QUALITY_EXECUTE_THRESHOLD:
        decision = "execute_compensation"
        status = "ALIGN_OK"
    elif quality_score >= QUALITY_REVIEW_THRESHOLD:
        decision = "slowdown_recapture"
        status = "SLOWDOWN_RECAPTURE"
    else:
        decision = "alarm_no_compensation"
        status = "ALIGN_ALARM"

    return {
        "success": True,
        "marks": selected["marks"],
        "quality_score": quality_score,
        "scores": selected["scores"],
        "failure_reason": failure_reason,
        "candidate_count": len(all_candidates),
        "decision": decision,
        "status": status,
        "image_name": image_name,
    }


def detect_marks_in_image(img_path: str, template_path: str, mark_position, return_details: bool = False):
    result = detect_marks(img_path, template_path, mark_position)
    if return_details:
        return result
    return [
        (float(mark["x_px"]), float(mark["y_px"]), float(mark["template_score"]))
        for mark in result.get("marks", [])
    ]


def detect_marks_in_folder(folder_path: str, template_path: str, mark_position, return_details: bool = False):
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    image_extensions = {".png", ".jpg", ".jpeg", ".bmp"}
    image_files = sorted([item for item in folder.iterdir() if item.suffix.lower() in image_extensions])
    results = {}
    for img_file in image_files:
        detection = detect_marks_in_image(str(img_file), template_path, mark_position, return_details=True)
        results[img_file.name] = detection if return_details else [
            (float(mark["x_px"]), float(mark["y_px"]), float(mark["template_score"]))
            for mark in detection.get("marks", [])
        ]
        print(
            f"Detected {len(detection.get('marks', []))} marks in {img_file.name} "
            f"(quality={detection.get('quality_score', 0.0):.3f})"
        )
    return results


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    synthetic_folder = os.path.join(project_root, "data", "synthetic", "images")
    test_img = os.path.join(synthetic_folder, "synthetic_0000.png")
    if os.path.exists(test_img):
        detection = detect_marks_in_image(test_img, template_path, (180, 180), return_details=True)
        print(detection)


if __name__ == "__main__":
    main()
