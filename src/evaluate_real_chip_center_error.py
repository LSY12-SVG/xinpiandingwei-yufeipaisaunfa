"""
Evaluate manual center annotations against detected centers on real chip photos.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alignment_common import ensure_parent


def read_csv_map(path: Path, key: str) -> Dict[str, Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {row[key]: row for row in reader}


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--prediction-csv",
        default=str(project_root / "data" / "results" / "real_chip_validation" / "real_chip_detection_results.csv"),
    )
    parser.add_argument(
        "--annotation-csv",
        default=str(project_root / "data" / "results" / "real_chip_validation" / "manual_center_annotations.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "data" / "results" / "real_chip_validation"),
    )
    args = parser.parse_args()

    prediction_map = read_csv_map(Path(args.prediction_csv), "image_name")
    annotation_map = read_csv_map(Path(args.annotation_csv), "image_name")
    output_dir = Path(args.output_dir)

    rows: List[Dict[str, float | str]] = []
    for image_name, ann in annotation_map.items():
        gt_x = ann.get("gt_center_x_px", "")
        gt_y = ann.get("gt_center_y_px", "")
        if gt_x == "" or gt_y == "":
            continue
        pred = prediction_map.get(image_name)
        if pred is None:
            continue
        pred_x = float(pred["center_x_px"])
        pred_y = float(pred["center_y_px"])
        gt_x_f = float(gt_x)
        gt_y_f = float(gt_y)
        err_x = pred_x - gt_x_f
        err_y = pred_y - gt_y_f
        err_r = float(np.hypot(err_x, err_y))
        baseline_x = float(ann["pred_center_x_px"])
        baseline_y = float(ann["pred_center_y_px"])
        baseline_error = float(np.hypot(baseline_x - gt_x_f, baseline_y - gt_y_f))
        short_side = float(pred["rect_short_px"])
        normalized_error = err_r / max(short_side, 1.0)
        review_required = normalized_error > 0.20
        rows.append(
            {
                "image_name": image_name,
                "gt_center_x_px": gt_x_f,
                "gt_center_y_px": gt_y_f,
                "pred_center_x_px": pred_x,
                "pred_center_y_px": pred_y,
                "error_x_px": err_x,
                "error_y_px": err_y,
                "error_radius_px": err_r,
                "baseline_error_radius_px": baseline_error,
                "improvement_percent": (baseline_error - err_r) / max(baseline_error, 1e-6) * 100.0,
                "normalized_error_short_side": normalized_error,
                "annotation_review_required": review_required,
            }
        )

    if not rows:
        raise RuntimeError("No annotated rows found. Please fill manual_center_annotations.csv first.")

    errors = np.array([row["error_radius_px"] for row in rows], dtype=np.float32)
    error_x = np.array([row["error_x_px"] for row in rows], dtype=np.float32)
    error_y = np.array([row["error_y_px"] for row in rows], dtype=np.float32)
    baseline_errors = np.array([row["baseline_error_radius_px"] for row in rows], dtype=np.float32)
    reviewed_errors = np.array(
        [row["error_radius_px"] for row in rows if not row["annotation_review_required"]],
        dtype=np.float32,
    )
    review_images = [row["image_name"] for row in rows if row["annotation_review_required"]]

    summary = {
        "num_annotated_images": len(rows),
        "baseline_mean_center_error_px": float(baseline_errors.mean()),
        "mean_center_error_px": float(errors.mean()),
        "median_center_error_px": float(np.median(errors)),
        "p95_center_error_px": float(np.percentile(errors, 95)),
        "max_center_error_px": float(errors.max()),
        "mean_abs_error_x_px": float(np.mean(np.abs(error_x))),
        "mean_abs_error_y_px": float(np.mean(np.abs(error_y))),
        "mean_error_reduction_percent": float(
            (baseline_errors.mean() - errors.mean()) / max(baseline_errors.mean(), 1e-6) * 100.0
        ),
        "annotation_review_images": review_images,
        "reviewed_sample_count": int(len(reviewed_errors)),
        "reviewed_mean_center_error_px": float(reviewed_errors.mean()) if len(reviewed_errors) else None,
        "reviewed_p95_center_error_px": (
            float(np.percentile(reviewed_errors, 95)) if len(reviewed_errors) else None
        ),
    }

    csv_path = output_dir / "real_chip_center_error_results.csv"
    summary_path = output_dir / "real_chip_center_error_summary.json"
    fig_path = output_dir / "real_chip_center_error_summary.png"

    ensure_parent(str(csv_path))
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    indices = np.arange(1, len(rows) + 1)
    axes[0].bar(indices - 0.2, baseline_errors, width=0.4, color="#94a3b8", label="Area centroid")
    axes[0].bar(indices + 0.2, errors, width=0.4, color="#0c46d4", label="Quadrilateral center")
    axes[0].set_title("Center Error: Baseline vs Improved")
    axes[0].set_xlabel("Image Index")
    axes[0].set_ylabel("Error (px)")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].scatter(error_x, error_y, s=50, c=np.arange(1, len(rows) + 1), cmap="viridis")
    axes[1].axhline(0, color="#999999", linewidth=1)
    axes[1].axvline(0, color="#999999", linewidth=1)
    axes[1].set_title("Center Error Scatter")
    axes[1].set_xlabel("error_x (px)")
    axes[1].set_ylabel("error_y (px)")
    axes[1].grid(True, alpha=0.25)
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    print("=" * 72)
    print("Real chip center error evaluation")
    print("=" * 72)
    print(f"Annotated images: {summary['num_annotated_images']}")
    print(f"Baseline mean error: {summary['baseline_mean_center_error_px']:.3f} px")
    print(f"Mean center error: {summary['mean_center_error_px']:.3f} px")
    print(f"Mean error reduction: {summary['mean_error_reduction_percent']:.1f}%")
    print(f"P95 center error: {summary['p95_center_error_px']:.3f} px")
    print(f"Max center error: {summary['max_center_error_px']:.3f} px")
    print(f"Annotation review required: {', '.join(review_images) if review_images else 'none'}")
    if len(reviewed_errors):
        print(f"Reviewed-set mean error: {summary['reviewed_mean_center_error_px']:.3f} px")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
