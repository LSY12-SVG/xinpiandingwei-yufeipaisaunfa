from __future__ import annotations

from typing import Dict, Iterable

import cv2
import numpy as np


DEFAULT_QUALITY_GATE = {
    "min_mean_gray": 15.0,
    "max_mean_gray": 235.0,
    "min_p99_gray": 40.0,
    "max_dark_ratio": 0.90,
    "max_saturated_ratio": 0.08,
    "min_sharpness": 20.0,
}


def _number(settings: Dict[str, object], key: str) -> float:
    return float(settings.get(key, DEFAULT_QUALITY_GATE[key]))


def evaluate_image_quality(
    image: np.ndarray,
    settings: Dict[str, object] | None = None,
) -> Dict[str, object]:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image_quality_requires_non_empty_array")
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("image_quality_requires_gray_or_bgr_image")

    config = dict(DEFAULT_QUALITY_GATE)
    config.update(settings or {})
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1).astype(np.float64)
    pixel_count = int(gray.size)
    cumulative = np.cumsum(histogram)

    def histogram_percentile(percentile: float) -> float:
        position = (pixel_count - 1) * percentile
        lower_index = int(np.floor(position))
        upper_index = int(np.ceil(position))
        lower_value = int(np.searchsorted(cumulative, lower_index, side="right"))
        upper_value = int(np.searchsorted(cumulative, upper_index, side="right"))
        fraction = position - lower_index
        return float(lower_value + (upper_value - lower_value) * fraction)

    mean_gray = float(np.dot(np.arange(256, dtype=np.float64), histogram) / pixel_count)
    p01_gray = histogram_percentile(0.01)
    p99_gray = histogram_percentile(0.99)
    dark_ratio = float(np.sum(histogram[:9]) / pixel_count)
    saturated_ratio = float(np.sum(histogram[250:]) / pixel_count)

    sample = gray
    max_dimension = max(gray.shape)
    if max_dimension > 1024:
        scale = 1024.0 / max_dimension
        sample = cv2.resize(
            gray,
            (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    sharpness = float(cv2.Laplacian(sample, cv2.CV_64F).var())

    failures: list[str] = []
    if mean_gray < _number(config, "min_mean_gray") or p99_gray < _number(config, "min_p99_gray"):
        failures.append("IMAGE_TOO_DARK")
    if mean_gray > _number(config, "max_mean_gray"):
        failures.append("IMAGE_TOO_BRIGHT")
    if dark_ratio > _number(config, "max_dark_ratio"):
        failures.append("DARK_PIXEL_RATIO_EXCEEDED")
    if saturated_ratio > _number(config, "max_saturated_ratio"):
        failures.append("SATURATED_PIXEL_RATIO_EXCEEDED")
    if sharpness < _number(config, "min_sharpness"):
        failures.append("IMAGE_BLURRED")

    return {
        "passed": not failures,
        "failures": failures,
        "mean_gray": mean_gray,
        "p01_gray": p01_gray,
        "p99_gray": p99_gray,
        "dark_ratio": dark_ratio,
        "saturated_ratio": saturated_ratio,
        "sharpness": sharpness,
        "thresholds": {key: float(config[key]) for key in DEFAULT_QUALITY_GATE},
    }


def quality_failure_message(failures: Iterable[str]) -> str:
    labels = {
        "IMAGE_TOO_DARK": "图像曝光不足",
        "IMAGE_TOO_BRIGHT": "图像整体过曝",
        "DARK_PIXEL_RATIO_EXCEEDED": "暗区比例过高",
        "SATURATED_PIXEL_RATIO_EXCEEDED": "饱和像素比例过高",
        "IMAGE_BLURRED": "图像清晰度不足",
    }
    messages = [labels.get(item, item) for item in failures]
    return "、".join(messages) + "，禁止输出补偿命令。"
