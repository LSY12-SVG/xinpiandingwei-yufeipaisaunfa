"""
Generate publication-style algorithm figures for real wafer/die photos.

The figures explain the real-image processing pipeline instead of only showing
final overlays:
original -> illumination-normalized grayscale -> die/stage masks -> geometry fit.
"""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alignment_common import ensure_parent, imread_chinese
from evaluate_real_wafer_photos import find_die_contour, find_stage_ellipse


def read_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_illumination(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), 45)
    corrected = cv2.divide(gray, background, scale=160)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(corrected)


def make_mask_panel(die_mask: np.ndarray, stage_mask: np.ndarray) -> np.ndarray:
    panel = np.zeros((die_mask.shape[0], die_mask.shape[1], 3), dtype=np.uint8)
    panel[:, :, 1] = die_mask
    panel[:, :, 0] = stage_mask
    panel[:, :, 2] = np.maximum(die_mask // 2, 0)
    return panel


def draw_fit_overlay(image: np.ndarray, row: Dict[str, str], die_contour, stage_ellipse) -> np.ndarray:
    vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if stage_ellipse is not None:
        cv2.ellipse(vis, stage_ellipse, (0, 180, 255), 5, cv2.LINE_AA)
    if die_contour is not None:
        cv2.drawContours(vis, [die_contour], -1, (0, 220, 0), 4, cv2.LINE_AA)
        quad = np.asarray(ast.literal_eval(row["die_quad_points"]), dtype=np.float32).reshape(4, 2).astype(np.int32)
        cv2.drawContours(vis, [quad], -1, (255, 70, 40), 5, cv2.LINE_AA)

    die = (int(float(row["die_center_x_px"])), int(float(row["die_center_y_px"])))
    stage = (int(float(row["stage_center_x_px"])), int(float(row["stage_center_y_px"])))
    cv2.drawMarker(vis, die, (255, 240, 0), cv2.MARKER_CROSS, 42, 4, cv2.LINE_AA)
    cv2.drawMarker(vis, stage, (0, 220, 255), cv2.MARKER_CROSS, 42, 4, cv2.LINE_AA)
    cv2.line(vis, stage, die, (255, 140, 0), 4, cv2.LINE_AA)
    return vis


def save_pipeline_figure(row: Dict[str, str], image_dir: Path, output_dir: Path) -> Path:
    image = imread_chinese(str(image_dir / row["image_name"]))
    die_contour, die_mask = find_die_contour(image)
    stage_ellipse, stage_mask = find_stage_ellipse(image, die_contour)
    corrected = normalize_illumination(image)
    mask_panel = make_mask_panel(die_mask, stage_mask)
    fit = draw_fit_overlay(image, row, die_contour, stage_ellipse)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("A. Real Capture")
    axes[1].imshow(corrected, cmap="gray")
    axes[1].set_title("B. Illumination Normalization")
    axes[2].imshow(mask_panel)
    axes[2].set_title("C. Die / Stage Masks")
    axes[3].imshow(fit)
    axes[3].set_title("D. Geometry Fit + Decision")
    for ax in axes:
        ax.set_axis_off()

    fig.suptitle(
        f"{row['image_name']} | Q={float(row['quality_score']):.3f} | "
        f"relative offset={float(row['die_to_stage_offset_radius_px']):.1f}px | "
        f"decision={row['decision']}",
        fontsize=13,
        fontweight="bold",
    )
    ensure_parent(str(output_dir / "placeholder.png"))
    out_path = output_dir / f"pipeline_{Path(row['image_name']).stem}.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def save_research_summary(rows: List[Dict[str, str]], output_path: Path) -> None:
    index = np.arange(1, len(rows) + 1)
    q = np.array([float(row["quality_score"]) for row in rows], dtype=np.float32)
    rel = np.array([float(row["die_to_stage_offset_radius_px"]) for row in rows], dtype=np.float32)
    clarity = np.array([float(row["clarity_score"]) for row in rows], dtype=np.float32)
    geom = np.array([float(row["geometry_score"]) for row in rows], dtype=np.float32)
    stage = np.array([float(row["stage_score"]) for row in rows], dtype=np.float32)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), constrained_layout=True)
    axes[0, 0].plot(index, q, marker="o", color="#0f766e", linewidth=2.2)
    execute_threshold = float(rows[0].get("execute_threshold", 0.74))
    recapture_threshold = float(rows[0].get("recapture_threshold", 0.62))
    baseline_execute = float(rows[0].get("baseline_execute_threshold", 0.84))
    axes[0, 0].axhline(baseline_execute, linestyle=":", color="#64748b", label="baseline execute")
    axes[0, 0].axhline(execute_threshold, linestyle="--", color="#16a34a", label="real-photo execute")
    axes[0, 0].axhline(recapture_threshold, linestyle="--", color="#f59e0b", label="recapture threshold")
    axes[0, 0].set_title("Quality Score on Real Wafer Photos")
    axes[0, 0].set_xlabel("image index")
    axes[0, 0].set_ylabel("Q")
    axes[0, 0].set_ylim(0, 1.02)
    axes[0, 0].grid(True, alpha=0.25)
    axes[0, 0].legend()

    axes[0, 1].boxplot([geom, clarity, stage], labels=["geometry", "clarity", "stage"], patch_artist=True)
    axes[0, 1].set_title("Q Component Distribution")
    axes[0, 1].set_ylabel("score")
    axes[0, 1].set_ylim(0, 1.02)
    axes[0, 1].grid(True, axis="y", alpha=0.25)

    axes[1, 0].bar(index, rel, color="#1d4ed8")
    axes[1, 0].set_title("Die-to-Stage Relative Offset")
    axes[1, 0].set_xlabel("image index")
    axes[1, 0].set_ylabel("offset (px)")
    axes[1, 0].grid(True, axis="y", alpha=0.25)

    axes[1, 1].scatter(rel, q, c=index, cmap="viridis", s=64)
    axes[1, 1].set_title("Quality vs Relative Offset")
    axes[1, 1].set_xlabel("relative offset (px)")
    axes[1, 1].set_ylabel("Q")
    axes[1, 1].set_ylim(0, 1.02)
    axes[1, 1].grid(True, alpha=0.25)

    ensure_parent(str(output_path))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--image-dir", default=str(project_root.parents[0] / "实拍晶元照片"))
    parser.add_argument("--result-csv", default=str(project_root / "data" / "results" / "real_wafer_validation" / "real_wafer_detection_results.csv"))
    parser.add_argument("--output-dir", default=str(project_root / "data" / "results" / "real_wafer_validation" / "algorithm_figures"))
    parser.add_argument("--num-samples", type=int, default=4)
    args = parser.parse_args()

    rows = read_rows(Path(args.result_csv))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pick representative samples: high Q, low Q, low offset, high offset.
    candidates = [
        max(rows, key=lambda row: float(row["quality_score"])),
        min(rows, key=lambda row: float(row["quality_score"])),
        min(rows, key=lambda row: float(row["die_to_stage_offset_radius_px"])),
        max(rows, key=lambda row: float(row["die_to_stage_offset_radius_px"])),
    ]
    selected: List[Dict[str, str]] = []
    seen = set()
    for row in candidates + rows:
        if row["image_name"] in seen:
            continue
        selected.append(row)
        seen.add(row["image_name"])
        if len(selected) >= args.num_samples:
            break

    print("=" * 72)
    print("Real wafer algorithm figure generation")
    print("=" * 72)
    for row in selected:
        path = save_pipeline_figure(row, Path(args.image_dir), output_dir)
        print(f"Saved pipeline figure: {path}")

    summary_path = output_dir / "real_wafer_research_summary.png"
    save_research_summary(rows, summary_path)
    print(f"Saved research summary: {summary_path}")


if __name__ == "__main__":
    main()
