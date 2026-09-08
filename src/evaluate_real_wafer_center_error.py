"""
Evaluate manual die/stage center annotations against real wafer detections.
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
        return {row[key]: row for row in csv.DictReader(handle)}


def _has_pair(row: Dict[str, str], x_key: str, y_key: str) -> bool:
    return row.get(x_key, "") not in ("", None) and row.get(y_key, "") not in ("", None)


def _error(pred_x: float, pred_y: float, gt_x: float, gt_y: float) -> tuple[float, float, float]:
    ex = pred_x - gt_x
    ey = pred_y - gt_y
    return ex, ey, float(np.hypot(ex, ey))


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--prediction-csv", default=str(project_root / "data" / "results" / "real_wafer_validation" / "real_wafer_detection_results.csv"))
    parser.add_argument("--annotation-csv", default=str(project_root / "data" / "results" / "real_wafer_validation" / "manual_wafer_center_annotations.csv"))
    parser.add_argument("--output-dir", default=str(project_root / "data" / "results" / "real_wafer_validation"))
    args = parser.parse_args()

    prediction_map = read_csv_map(Path(args.prediction_csv), "image_name")
    annotation_map = read_csv_map(Path(args.annotation_csv), "image_name")
    output_dir = Path(args.output_dir)

    rows: List[Dict[str, object]] = []
    for image_name, ann in annotation_map.items():
        pred = prediction_map.get(image_name)
        if pred is None:
            continue
        has_die = _has_pair(ann, "gt_die_center_x_px", "gt_die_center_y_px")
        has_stage = _has_pair(ann, "gt_stage_center_x_px", "gt_stage_center_y_px")
        if not has_die and not has_stage:
            continue

        row: Dict[str, object] = {"image_name": image_name}
        if has_die:
            gt_x = float(ann["gt_die_center_x_px"])
            gt_y = float(ann["gt_die_center_y_px"])
            pred_x = float(pred["die_center_x_px"])
            pred_y = float(pred["die_center_y_px"])
            ex, ey, er = _error(pred_x, pred_y, gt_x, gt_y)
            row.update(
                {
                    "gt_die_center_x_px": gt_x,
                    "gt_die_center_y_px": gt_y,
                    "pred_die_center_x_px": pred_x,
                    "pred_die_center_y_px": pred_y,
                    "die_error_x_px": ex,
                    "die_error_y_px": ey,
                    "die_error_radius_px": er,
                }
            )
        else:
            row.update({"die_error_x_px": "", "die_error_y_px": "", "die_error_radius_px": ""})

        if has_stage:
            gt_x = float(ann["gt_stage_center_x_px"])
            gt_y = float(ann["gt_stage_center_y_px"])
            pred_x = float(pred["stage_center_x_px"])
            pred_y = float(pred["stage_center_y_px"])
            ex, ey, er = _error(pred_x, pred_y, gt_x, gt_y)
            row.update(
                {
                    "gt_stage_center_x_px": gt_x,
                    "gt_stage_center_y_px": gt_y,
                    "pred_stage_center_x_px": pred_x,
                    "pred_stage_center_y_px": pred_y,
                    "stage_error_x_px": ex,
                    "stage_error_y_px": ey,
                    "stage_error_radius_px": er,
                }
            )
        else:
            row.update({"stage_error_x_px": "", "stage_error_y_px": "", "stage_error_radius_px": ""})

        if has_die and has_stage:
            gt_rel_x = float(ann["gt_die_center_x_px"]) - float(ann["gt_stage_center_x_px"])
            gt_rel_y = float(ann["gt_die_center_y_px"]) - float(ann["gt_stage_center_y_px"])
            pred_rel_x = float(pred["die_to_stage_offset_x_px"])
            pred_rel_y = float(pred["die_to_stage_offset_y_px"])
            ex, ey, er = _error(pred_rel_x, pred_rel_y, gt_rel_x, gt_rel_y)
            row.update(
                {
                    "gt_relative_x_px": gt_rel_x,
                    "gt_relative_y_px": gt_rel_y,
                    "pred_relative_x_px": pred_rel_x,
                    "pred_relative_y_px": pred_rel_y,
                    "relative_error_x_px": ex,
                    "relative_error_y_px": ey,
                    "relative_error_radius_px": er,
                }
            )
        else:
            row.update({"relative_error_x_px": "", "relative_error_y_px": "", "relative_error_radius_px": ""})

        row["quality_score"] = float(pred["quality_score"])
        row["decision"] = pred["decision"]
        row["quality_label"] = ann.get("quality_label", "")
        row["expected_decision"] = ann.get("expected_decision", "")
        rows.append(row)

    if not rows:
        raise RuntimeError("No annotated rows found. Please run annotate_real_wafer_centers.py first.")

    die_errors = np.array([float(row["die_error_radius_px"]) for row in rows if row["die_error_radius_px"] != ""], dtype=np.float32)
    stage_errors = np.array([float(row["stage_error_radius_px"]) for row in rows if row["stage_error_radius_px"] != ""], dtype=np.float32)
    rel_errors = np.array([float(row["relative_error_radius_px"]) for row in rows if row["relative_error_radius_px"] != ""], dtype=np.float32)
    quality = np.array([float(row["quality_score"]) for row in rows], dtype=np.float32)

    summary = {
        "num_annotated_images": len(rows),
        "die_annotated_count": int(len(die_errors)),
        "stage_annotated_count": int(len(stage_errors)),
        "relative_annotated_count": int(len(rel_errors)),
        "die_mean_center_error_px": float(die_errors.mean()) if len(die_errors) else None,
        "die_p95_center_error_px": float(np.percentile(die_errors, 95)) if len(die_errors) else None,
        "die_max_center_error_px": float(die_errors.max()) if len(die_errors) else None,
        "stage_mean_center_error_px": float(stage_errors.mean()) if len(stage_errors) else None,
        "stage_p95_center_error_px": float(np.percentile(stage_errors, 95)) if len(stage_errors) else None,
        "relative_mean_error_px": float(rel_errors.mean()) if len(rel_errors) else None,
        "relative_p95_error_px": float(np.percentile(rel_errors, 95)) if len(rel_errors) else None,
        "quality_mean": float(quality.mean()),
        "quality_min": float(quality.min()),
    }

    csv_path = output_dir / "real_wafer_center_error_results.csv"
    summary_path = output_dir / "real_wafer_center_error_summary.json"
    fig_path = output_dir / "real_wafer_center_error_summary.png"
    ensure_parent(str(csv_path))
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    indices = np.arange(1, len(rows) + 1)
    if len(die_errors):
        axes[0].bar(indices, [float(row["die_error_radius_px"]) if row["die_error_radius_px"] != "" else 0 for row in rows], color="#0c46d4", label="die")
    if len(stage_errors):
        axes[0].plot(indices, [float(row["stage_error_radius_px"]) if row["stage_error_radius_px"] != "" else np.nan for row in rows], marker="o", color="#f59e0b", label="stage")
    axes[0].set_title("Manual GT Center Error")
    axes[0].set_xlabel("image index")
    axes[0].set_ylabel("error (px)")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend()

    rel_x = [float(row["relative_error_x_px"]) for row in rows if row["relative_error_x_px"] != ""]
    rel_y = [float(row["relative_error_y_px"]) for row in rows if row["relative_error_y_px"] != ""]
    if rel_x:
        axes[1].scatter(rel_x, rel_y, s=52, c=np.arange(1, len(rel_x) + 1), cmap="viridis")
    axes[1].axhline(0, color="#999999", linewidth=1)
    axes[1].axvline(0, color="#999999", linewidth=1)
    axes[1].set_title("Relative Offset Error")
    axes[1].set_xlabel("error_x (px)")
    axes[1].set_ylabel("error_y (px)")
    axes[1].grid(True, alpha=0.25)
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    print("=" * 72)
    print("Real wafer center error evaluation")
    print("=" * 72)
    print(f"Annotated images: {summary['num_annotated_images']}")
    print(f"Die mean error: {summary['die_mean_center_error_px']}")
    print(f"Stage mean error: {summary['stage_mean_center_error_px']}")
    print(f"Relative mean error: {summary['relative_mean_error_px']}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
