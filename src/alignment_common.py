"""
Shared utilities for TS-FlyAlign generation, detection, and evaluation.
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

IMG_SIZE = 1024
REAL_SIZE_MM = 100.0
PX_TO_MM = REAL_SIZE_MM / IMG_SIZE
MM_TO_PX = 1.0 / PX_TO_MM
IMAGE_CENTER = np.array([IMG_SIZE / 2.0, IMG_SIZE / 2.0], dtype=np.float32)

TEMPLATE_MARKS = np.array(
    [
        [180.0, 180.0],
        [844.0, 180.0],
        [512.0, 844.0],
    ],
    dtype=np.float32,
)

SUBSET_SEEDS: Dict[str, int] = {
    "synthetic": 42,
    "clean": 1001,
    "illumination": 1002,
    "noise": 1003,
    "blur": 1004,
    "occlusion": 1005,
    "perspective": 1006,
    "loading_shift_anomaly": 2001,
    "rotation_anomaly": 2002,
    "mark_damage_anomaly": 2003,
}


def imread_chinese(path: str, flags: int = cv2.IMREAD_COLOR):
    with open(path, "rb") as handle:
        data = handle.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), flags)


def imwrite_chinese(path: str, image) -> bool:
    path = path.replace("\\", "/")
    ext = os.path.splitext(path)[1]
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    with open(path, "wb") as handle:
        handle.write(encoded.tobytes())
    return True


def get_rng(name: str) -> np.random.Generator:
    return np.random.default_rng(SUBSET_SEEDS[name])


def ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def template_marks_dict() -> Dict[int, Dict[str, float]]:
    return {
        idx: {"x": float(point[0]), "y": float(point[1])}
        for idx, point in enumerate(TEMPLATE_MARKS)
    }


def sort_points_like_template(points: Sequence[Sequence[float]]) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    template_order = np.argsort(
        np.arctan2(TEMPLATE_MARKS[:, 1] - IMAGE_CENTER[1], TEMPLATE_MARKS[:, 0] - IMAGE_CENTER[0])
    )
    point_order = np.argsort(np.arctan2(pts[:, 1] - IMAGE_CENTER[1], pts[:, 0] - IMAGE_CENTER[0]))
    sorted_pts = np.zeros_like(pts)
    sorted_pts[template_order.argsort()] = pts[point_order]
    return sorted_pts


def rigid_transform_points(
    points: Sequence[Sequence[float]],
    dx_px: float,
    dy_px: float,
    dtheta_deg: float,
    center: Sequence[float] = IMAGE_CENTER,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    translated = cv2.transform(pts, np.float32([[1, 0, dx_px], [0, 1, dy_px]]))
    rotation = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), float(dtheta_deg), 1.0)
    rotated = cv2.transform(translated, rotation)
    return rotated.reshape(-1, 2)


def build_perspective_matrix(
    width: int,
    height: int,
    corner_noise: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    src_pts = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    noise = rng.integers(-corner_noise, corner_noise + 1, size=(4, 2)).astype(np.float32)
    dst_pts = np.float32(
        [
            [noise[0, 0], noise[0, 1]],
            [width + noise[1, 0], noise[1, 1]],
            [width + noise[2, 0], height + noise[2, 1]],
            [noise[3, 0], height + noise[3, 1]],
        ]
    )
    return cv2.getPerspectiveTransform(src_pts, dst_pts), dst_pts


def perspective_transform_points(points: Sequence[Sequence[float]], matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(pts, matrix)
    return transformed.reshape(-1, 2)


def apply_rigid_transform_to_image(
    image,
    dx_px: float,
    dy_px: float,
    dtheta_deg: float,
    center: Tuple[int, int] = (IMG_SIZE // 2, IMG_SIZE // 2),
    border_value: int = 40,
):
    height, width = image.shape[:2]
    translation = np.float32([[1, 0, dx_px], [0, 1, dy_px]])
    translated = cv2.warpAffine(image, translation, (width, height), borderValue=border_value)
    rotation = cv2.getRotationMatrix2D(center, dtheta_deg, 1.0)
    return cv2.warpAffine(translated, rotation, (width, height), borderValue=border_value)


def write_csv(path: str, fieldnames: Sequence[str], rows: Iterable[Dict[str, object]]) -> None:
    ensure_parent(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def marks_to_flat_columns(marks: np.ndarray) -> Dict[str, float]:
    flat: Dict[str, float] = {}
    for idx, point in enumerate(np.asarray(marks, dtype=np.float32)):
        flat[f"mark{idx}_x_px"] = round(float(point[0]), 4)
        flat[f"mark{idx}_y_px"] = round(float(point[1]), 4)
    return flat


def flat_columns_to_marks(row: Dict[str, str]) -> np.ndarray:
    points = []
    for idx in range(3):
        points.append([float(row[f"mark{idx}_x_px"]), float(row[f"mark{idx}_y_px"])])
    return np.asarray(points, dtype=np.float32)


def json_dumps_compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
