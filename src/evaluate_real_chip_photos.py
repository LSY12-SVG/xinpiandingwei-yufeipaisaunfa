"""
TS-FlyAlign - Real chip photo consistency validation

These real images do not contain the 3-Mark fiducial layout required by the
main fly-shot alignment pipeline. This script therefore validates a narrower
but still useful capability on real captures:

1. Stable extraction of the dark chip target
2. Consistent center localization across frames
3. Consistent bounding box / area / orientation measurement

Outputs:
- per-image CSV
- summary JSON
- overlay visualizations
- compact metric figure
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alignment_common import ensure_parent, imread_chinese, imwrite_chinese


def find_chip_contour(image: np.ndarray) -> Tuple[np.ndarray | None, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    blue, green, red = cv2.split(blur)
    green_excess = green.astype(np.int16) - (
        blue.astype(np.int16) + red.astype(np.int16)
    ) / 2.0

    # The fixture is green and can be as dark as the chip. Combining intensity
    # with green-excess suppression isolates the neutral/dark chip surface.
    mask = ((gray < 155) & (green_excess < 10)).astype(np.uint8) * 255
    kernel_open = np.ones((7, 7), np.uint8)
    kernel_close = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    height, width = gray.shape
    img_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    min_area = max(5000.0, width * height * 0.01)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_contour = None
    best_score = -1.0

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        touches_border = x <= 5 or y <= 5 or x + w >= width - 5 or y + h >= height - 5
        if touches_border:
            continue

        contour_center = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float32)
        center_distance = float(np.linalg.norm(contour_center - img_center))
        score = area - center_distance * 20.0
        if score > best_score:
            best_score = score
            best_contour = contour

    return best_contour, mask


def _quadrilateral_from_contour(contour: np.ndarray) -> Tuple[np.ndarray, str]:
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for epsilon_ratio in (0.04, 0.05, 0.07, 0.10):
        polygon = cv2.approxPolyDP(hull, epsilon_ratio * perimeter, True)
        if len(polygon) == 4:
            return polygon[:, 0, :].astype(np.float32), "convex_quad"
    return cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32), "min_area_rect"


def contour_metrics(contour: np.ndarray, image_shape: Tuple[int, int, int]) -> Dict[str, float]:
    height, width = image_shape[:2]
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 0.0
    if perimeter > 1e-6:
        circularity = float(4.0 * math.pi * area / (perimeter * perimeter))

    moments = cv2.moments(contour)
    centroid_x = float(moments["m10"] / moments["m00"]) if moments["m00"] > 1e-6 else 0.0
    centroid_y = float(moments["m01"] / moments["m00"]) if moments["m00"] > 1e-6 else 0.0
    quadrilateral, center_method = _quadrilateral_from_contour(contour)
    center_x, center_y = np.mean(quadrilateral, axis=0).astype(float)

    rect = cv2.minAreaRect(contour)
    (_, _), (rect_w, rect_h), rect_angle = rect
    rect_w = float(rect_w)
    rect_h = float(rect_h)

    if rect_w < rect_h:
        rect_w, rect_h = rect_h, rect_w
        rect_angle = rect_angle + 90.0
    if rect_angle < 0:
        rect_angle += 180.0

    bounding_x, bounding_y, bounding_w, bounding_h = cv2.boundingRect(contour)
    aspect_ratio = rect_w / max(rect_h, 1e-6)
    center_offset_x = center_x - float(image_center[0])
    center_offset_y = center_y - float(image_center[1])
    center_offset_radius = float(math.hypot(center_offset_x, center_offset_y))

    return {
        "center_x_px": center_x,
        "center_y_px": center_y,
        "area_centroid_x_px": centroid_x,
        "area_centroid_y_px": centroid_y,
        "center_method": center_method,
        "quad_points": quadrilateral.reshape(-1).tolist(),
        "center_offset_x_px": center_offset_x,
        "center_offset_y_px": center_offset_y,
        "center_offset_radius_px": center_offset_radius,
        "contour_area_px": area,
        "bounding_w_px": float(bounding_w),
        "bounding_h_px": float(bounding_h),
        "rect_long_px": rect_w,
        "rect_short_px": rect_h,
        "aspect_ratio": aspect_ratio,
        "angle_deg": float(rect_angle),
        "circularity": circularity,
        "bbox_x_px": float(bounding_x),
        "bbox_y_px": float(bounding_y),
    }


def draw_overlay(image: np.ndarray, contour: np.ndarray, metrics: Dict[str, float], image_name: str) -> np.ndarray:
    vis = image.copy()
    box = np.asarray(metrics["quad_points"], dtype=np.float32).reshape(4, 2).astype(np.int32)
    cv2.drawContours(vis, [contour], -1, (0, 255, 0), 3)
    cv2.drawContours(vis, [box], -1, (0, 0, 255), 3)

    center = (int(round(metrics["center_x_px"])), int(round(metrics["center_y_px"])))
    cv2.circle(vis, center, 8, (255, 0, 0), -1)
    cv2.line(vis, (center[0] - 24, center[1]), (center[0] + 24, center[1]), (255, 0, 0), 2)
    cv2.line(vis, (center[0], center[1] - 24), (center[0], center[1] + 24), (255, 0, 0), 2)

    texts = [
        f"{image_name}",
        f"center=({metrics['center_x_px']:.1f}, {metrics['center_y_px']:.1f}) px",
        f"offset={metrics['center_offset_radius_px']:.1f} px",
        f"size={metrics['rect_long_px']:.1f} x {metrics['rect_short_px']:.1f} px",
        f"angle={metrics['angle_deg']:.2f} deg",
    ]
    for idx, text in enumerate(texts):
        cv2.putText(
            vis,
            text,
            (24, 36 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            text,
            (24, 36 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def circular_std_deg(angles_deg: np.ndarray) -> float:
    if len(angles_deg) == 0:
        return 0.0
    radians = np.deg2rad(angles_deg)
    sin_mean = np.mean(np.sin(radians))
    cos_mean = np.mean(np.cos(radians))
    r = math.hypot(sin_mean, cos_mean)
    if r <= 1e-8:
        return 180.0 / math.sqrt(12.0)
    return float(np.rad2deg(math.sqrt(max(0.0, -2.0 * math.log(r)))))


def summarize(rows: List[Dict[str, float]]) -> Dict[str, float]:
    center_radius = np.array([row["center_offset_radius_px"] for row in rows], dtype=np.float32)
    area = np.array([row["contour_area_px"] for row in rows], dtype=np.float32)
    long_side = np.array([row["rect_long_px"] for row in rows], dtype=np.float32)
    short_side = np.array([row["rect_short_px"] for row in rows], dtype=np.float32)
    angles = np.array([row["angle_deg"] for row in rows], dtype=np.float32)
    center_x = np.array([row["center_x_px"] for row in rows], dtype=np.float32)
    center_y = np.array([row["center_y_px"] for row in rows], dtype=np.float32)

    return {
        "num_images": len(rows),
        "success_rate_percent": 100.0,
        "center_offset_mean_px": float(center_radius.mean()),
        "center_offset_std_px": float(center_radius.std()),
        "center_offset_p95_px": float(np.percentile(center_radius, 95)),
        "center_x_std_px": float(center_x.std()),
        "center_y_std_px": float(center_y.std()),
        "contour_area_mean_px": float(area.mean()),
        "contour_area_cv_percent": float(area.std() / max(area.mean(), 1e-6) * 100.0),
        "rect_long_mean_px": float(long_side.mean()),
        "rect_long_std_px": float(long_side.std()),
        "rect_short_mean_px": float(short_side.mean()),
        "rect_short_std_px": float(short_side.std()),
        "angle_circular_std_deg": circular_std_deg(angles),
    }


def save_metric_figure(rows: List[Dict[str, float]], output_path: str) -> None:
    indices = np.arange(1, len(rows) + 1)
    center_x = np.array([row["center_x_px"] for row in rows], dtype=np.float32)
    center_y = np.array([row["center_y_px"] for row in rows], dtype=np.float32)
    center_r = np.array([row["center_offset_radius_px"] for row in rows], dtype=np.float32)
    angles = np.array([row["angle_deg"] for row in rows], dtype=np.float32)
    areas = np.array([row["contour_area_px"] for row in rows], dtype=np.float32)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    axes[0, 0].scatter(center_x, center_y, s=40, c=indices, cmap="viridis")
    axes[0, 0].set_title("Detected Centers")
    axes[0, 0].set_xlabel("x (px)")
    axes[0, 0].set_ylabel("y (px)")
    axes[0, 0].grid(True, alpha=0.25)

    axes[0, 1].plot(indices, center_r, marker="o", color="#0c46d4", linewidth=2)
    axes[0, 1].set_title("Center Offset Radius")
    axes[0, 1].set_xlabel("Image Index")
    axes[0, 1].set_ylabel("Offset (px)")
    axes[0, 1].grid(True, alpha=0.25)

    axes[1, 0].plot(indices, angles, marker="o", color="#d97706", linewidth=2)
    axes[1, 0].set_title("Orientation Trend")
    axes[1, 0].set_xlabel("Image Index")
    axes[1, 0].set_ylabel("Angle (deg)")
    axes[1, 0].grid(True, alpha=0.25)

    axes[1, 1].plot(indices, areas, marker="o", color="#059669", linewidth=2)
    axes[1, 1].set_title("Contour Area Trend")
    axes[1, 1].set_xlabel("Image Index")
    axes[1, 1].set_ylabel("Area (px^2)")
    axes[1, 1].grid(True, alpha=0.25)

    ensure_parent(output_path)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_csv(path: str, rows: List[Dict[str, float]]) -> None:
    import csv

    ensure_parent(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-dir",
        default=str(Path(__file__).resolve().parents[2] / "实拍照片"),
        help="Directory containing real chip photos.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "results" / "real_chip_validation"),
        help="Output directory for validation artifacts.",
    )
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        [*image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg"), *image_dir.glob("*.png"), *image_dir.glob("*.bmp")]
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    result_rows: List[Dict[str, float]] = []
    failed_images: List[str] = []

    print("=" * 72)
    print("Real chip photo consistency validation")
    print("=" * 72)
    print(f"Image directory: {image_dir}")
    print(f"Num images: {len(image_paths)}")

    for image_path in image_paths:
        image = imread_chinese(str(image_path))
        if image is None:
            failed_images.append(image_path.name)
            continue

        contour, _mask = find_chip_contour(image)
        if contour is None:
            failed_images.append(image_path.name)
            continue

        metrics = contour_metrics(contour, image.shape)
        row = {"image_name": image_path.name, **metrics}
        result_rows.append(row)

        overlay = draw_overlay(image, contour, metrics, image_path.name)
        imwrite_chinese(str(overlay_dir / f"overlay_{image_path.stem}.png"), overlay)
        print(
            f"  {image_path.name}: center=({metrics['center_x_px']:.1f}, {metrics['center_y_px']:.1f}) "
            f"offset={metrics['center_offset_radius_px']:.1f}px angle={metrics['angle_deg']:.2f}deg"
        )

    if not result_rows:
        raise RuntimeError("No valid detections on the provided real photos.")

    summary = summarize(result_rows)
    summary["failed_images"] = failed_images
    summary["success_rate_percent"] = float(len(result_rows) / len(image_paths) * 100.0)

    csv_path = output_dir / "real_chip_detection_results.csv"
    summary_path = output_dir / "real_chip_detection_summary.json"
    figure_path = output_dir / "real_chip_detection_summary.png"

    write_csv(str(csv_path), result_rows)
    ensure_parent(str(summary_path))
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    save_metric_figure(result_rows, str(figure_path))

    print("\nSummary")
    print("-" * 72)
    print(f"Success rate: {summary['success_rate_percent']:.1f}%")
    print(f"Center offset mean: {summary['center_offset_mean_px']:.2f} px")
    print(f"Center offset p95: {summary['center_offset_p95_px']:.2f} px")
    print(f"Center std (x, y): {summary['center_x_std_px']:.2f}, {summary['center_y_std_px']:.2f} px")
    print(f"Area CV: {summary['contour_area_cv_percent']:.2f}%")
    print(f"Angle circular std: {summary['angle_circular_std_deg']:.2f} deg")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
