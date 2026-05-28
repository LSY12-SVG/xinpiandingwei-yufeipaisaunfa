"""
TS-FlyAlign - Robustness evaluator with rigid/non-rigid split metrics.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import numpy as np

from alignment_common import flat_columns_to_marks, read_csv_rows, write_csv
from detect_mark import detect_marks_in_image
from estimate_pose import estimate_pose


def load_label_map(labels_path: str) -> Dict[str, Dict[str, object]]:
    labels = {}
    for row in read_csv_rows(labels_path):
        labels[row["image_name"]] = {
            "subset": row["subset"],
            "dx_gt_mm": float(row["dx_gt_mm"]),
            "dy_gt_mm": float(row["dy_gt_mm"]),
            "dtheta_gt_deg": float(row["dtheta_gt_deg"]),
            "gt_marks": flat_columns_to_marks(row),
            "is_non_rigid_gt": bool(int(row.get("is_non_rigid_gt", "0"))),
            "perturbation_type": row.get("perturbation_type", row["subset"]),
            "perturbation_params": row.get("perturbation_params", ""),
        }
    return labels


def evaluate_subset(subset_name: str, images_dir: str, labels_dict: Dict[str, Dict[str, object]], template_path: str):
    results: List[Dict[str, object]] = []
    image_files = sorted(Path(images_dir).glob("*.png"))

    for image_file in image_files:
        label = labels_dict.get(image_file.name)
        if label is None:
            continue

        detection = detect_marks_in_image(str(image_file), template_path, (180, 180), return_details=True)
        record: Dict[str, object] = {
            "image_name": image_file.name,
            "subset": subset_name,
            "perturbation_type": label["perturbation_type"],
            "perturbation_params": label["perturbation_params"],
            "detection_success": bool(detection.get("success", False)),
            "detected_mark_count": len(detection.get("marks", [])),
            "quality_score": float(detection.get("quality_score", 0.0)),
            "decision": detection.get("decision", "reject_capture"),
            "status": detection.get("status", "ALIGN_ALARM"),
            "dx_gt_mm": label["dx_gt_mm"],
            "dy_gt_mm": label["dy_gt_mm"],
            "dtheta_gt_deg": label["dtheta_gt_deg"],
            "is_non_rigid_gt": int(bool(label["is_non_rigid_gt"])),
        }

        if not detection.get("success"):
            record.update(
                {
                    "dx_pred_mm": "",
                    "dy_pred_mm": "",
                    "dtheta_pred_deg": "",
                    "error_x_mm": "",
                    "error_y_mm": "",
                    "error_theta_deg": "",
                    "rigid_residual_px": "",
                    "rigid_residual_mm": "",
                    "mark_reprojection_error_px": "",
                    "is_non_rigid_pred": "",
                }
            )
            results.append(record)
            continue

        pose = estimate_pose(detection["marks"])
        detected_points = np.asarray([[mark["x_px"], mark["y_px"]] for mark in detection["marks"]], dtype=np.float32)
        gt_points = np.asarray(label["gt_marks"], dtype=np.float32)
        reprojection_error_px = float(np.mean(np.linalg.norm(detected_points - gt_points, axis=1)))

        record.update(
            {
                "dx_pred_mm": round(float(pose["dx_mm"]), 6),
                "dy_pred_mm": round(float(pose["dy_mm"]), 6),
                "dtheta_pred_deg": round(float(pose["dtheta_deg"]), 6),
                "rigid_residual_px": round(float(pose["rigid_residual_px"]), 6),
                "rigid_residual_mm": round(float(pose["rigid_residual_mm"]), 6),
                "mark_reprojection_error_px": round(reprojection_error_px, 6),
                "is_non_rigid_pred": int(bool(pose["is_non_rigid"])),
            }
        )

        if not label["is_non_rigid_gt"]:
            error_theta = abs(float(pose["dtheta_deg"]) - float(label["dtheta_gt_deg"]))
            if error_theta > 180.0:
                error_theta = 360.0 - error_theta
            record.update(
                {
                    "error_x_mm": round(abs(float(pose["dx_mm"]) - float(label["dx_gt_mm"])), 6),
                    "error_y_mm": round(abs(float(pose["dy_mm"]) - float(label["dy_gt_mm"])), 6),
                    "error_theta_deg": round(error_theta, 6),
                }
            )
        else:
            record.update({"error_x_mm": "", "error_y_mm": "", "error_theta_deg": ""})

        results.append(record)

    return results


def summarize_subset(results: List[Dict[str, object]]) -> Dict[str, object]:
    total = len(results)
    successful = [row for row in results if row["detection_success"]]
    rigid = [row for row in successful if not int(row["is_non_rigid_gt"])]
    non_rigid = [row for row in successful if int(row["is_non_rigid_gt"])]

    summary: Dict[str, object] = {
        "subset": results[0]["subset"] if results else "",
        "count": len(successful),
        "total": total,
        "detection_rate": (len(successful) / total * 100.0) if total else 0.0,
        "quality_score_mean": float(np.mean([float(row["quality_score"]) for row in successful])) if successful else 0.0,
    }

    if rigid:
        err_x = np.asarray([float(row["error_x_mm"]) for row in rigid], dtype=np.float32)
        err_y = np.asarray([float(row["error_y_mm"]) for row in rigid], dtype=np.float32)
        err_theta = np.asarray([float(row["error_theta_deg"]) for row in rigid], dtype=np.float32)
        rigid_residual = np.asarray([float(row["rigid_residual_px"]) for row in rigid], dtype=np.float32)
        reprojection = np.asarray([float(row["mark_reprojection_error_px"]) for row in rigid], dtype=np.float32)
        pos_error = np.sqrt(err_x**2 + err_y**2)
        summary.update(
            {
                "pose_error_x_mean_mm": float(err_x.mean()),
                "pose_error_y_mean_mm": float(err_y.mean()),
                "pose_error_theta_mean_deg": float(err_theta.mean()),
                "pose_error_pos_p95_mm": float(np.percentile(pos_error, 95)),
                "rigid_residual_mean_px": float(rigid_residual.mean()),
                "mark_reprojection_mean_px": float(reprojection.mean()),
                "mark_reprojection_p95_px": float(np.percentile(reprojection, 95)),
            }
        )
    else:
        summary.update(
            {
                "pose_error_x_mean_mm": "",
                "pose_error_y_mean_mm": "",
                "pose_error_theta_mean_deg": "",
                "pose_error_pos_p95_mm": "",
                "rigid_residual_mean_px": "",
                "mark_reprojection_mean_px": "",
                "mark_reprojection_p95_px": "",
            }
        )

    if non_rigid:
        reprojection = np.asarray([float(row["mark_reprojection_error_px"]) for row in non_rigid], dtype=np.float32)
        rigid_residual = np.asarray([float(row["rigid_residual_px"]) for row in non_rigid], dtype=np.float32)
        summary.update(
            {
                "non_rigid_mark_reprojection_mean_px": float(reprojection.mean()),
                "non_rigid_mark_reprojection_p95_px": float(np.percentile(reprojection, 95)),
                "non_rigid_rigid_residual_mean_px": float(rigid_residual.mean()),
            }
        )
    else:
        summary.update(
            {
                "non_rigid_mark_reprojection_mean_px": "",
                "non_rigid_mark_reprojection_p95_px": "",
                "non_rigid_rigid_residual_mean_px": "",
            }
        )

    return summary


def evaluate_robustness(robustness_dir: str, template_path: str, output_dir: str):
    labels_dict = load_label_map(os.path.join(robustness_dir, "labels_robustness.csv"))
    subsets = ["clean", "illumination", "noise", "blur", "occlusion", "perspective"]
    all_results: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []

    for subset in subsets:
        print(f"\nEvaluating subset: {subset}")
        images_dir = os.path.join(robustness_dir, subset, "images")
        results = evaluate_subset(subset, images_dir, labels_dict, template_path)
        all_results.extend(results)
        summary = summarize_subset(results)
        summaries.append(summary)
        print(f"  Detection rate: {summary['detection_rate']:.1f}%")
        if summary["pose_error_x_mean_mm"] != "":
            print(
                f"  Rigid ΔX/ΔY/Δθ mean: {summary['pose_error_x_mean_mm']:.4f} mm / "
                f"{summary['pose_error_y_mean_mm']:.4f} mm / {summary['pose_error_theta_mean_deg']:.4f} deg"
            )
            print(
                f"  Rigid reprojection mean/p95: {summary['mark_reprojection_mean_px']:.4f} / "
                f"{summary['mark_reprojection_p95_px']:.4f} px"
            )
        if summary["non_rigid_mark_reprojection_mean_px"] != "":
            print(
                f"  Non-rigid reprojection mean/p95: {summary['non_rigid_mark_reprojection_mean_px']:.4f} / "
                f"{summary['non_rigid_mark_reprojection_p95_px']:.4f} px"
            )

    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "robustness_results.csv")
    result_fields = [
        "image_name",
        "subset",
        "perturbation_type",
        "perturbation_params",
        "dx_gt_mm",
        "dy_gt_mm",
        "dtheta_gt_deg",
        "dx_pred_mm",
        "dy_pred_mm",
        "dtheta_pred_deg",
        "error_x_mm",
        "error_y_mm",
        "error_theta_deg",
        "quality_score",
        "decision",
        "status",
        "detected_mark_count",
        "detection_success",
        "rigid_residual_px",
        "rigid_residual_mm",
        "mark_reprojection_error_px",
        "is_non_rigid_gt",
        "is_non_rigid_pred",
    ]
    write_csv(results_path, result_fields, all_results)

    summary_path = os.path.join(output_dir, "robustness_summary.csv")
    summary_fields = [
        "subset",
        "count",
        "total",
        "detection_rate",
        "quality_score_mean",
        "pose_error_x_mean_mm",
        "pose_error_y_mean_mm",
        "pose_error_theta_mean_deg",
        "pose_error_pos_p95_mm",
        "rigid_residual_mean_px",
        "mark_reprojection_mean_px",
        "mark_reprojection_p95_px",
        "non_rigid_mark_reprojection_mean_px",
        "non_rigid_mark_reprojection_p95_px",
        "non_rigid_rigid_residual_mean_px",
    ]
    write_csv(summary_path, summary_fields, summaries)

    print(f"\nResults saved to:\n  {results_path}\n  {summary_path}")
    return summaries


def print_summary_table(summary_data: List[Dict[str, object]]):
    print("\n" + "=" * 112)
    print("ROBUSTNESS EVALUATION SUMMARY")
    print("=" * 112)
    print(
        f"{'Subset':<15} {'Detect%':>8} {'QMean':>8} {'ΔX(mm)':>10} {'ΔY(mm)':>10} "
        f"{'Δθ(deg)':>10} {'RigidP95':>10} {'NR Reproj':>12}"
    )
    print("-" * 112)
    for row in summary_data:
        rigid_p95 = row["pose_error_pos_p95_mm"] if row["pose_error_pos_p95_mm"] != "" else "N/A"
        nr_reproj = (
            f"{row['non_rigid_mark_reprojection_mean_px']:.3f}"
            if row["non_rigid_mark_reprojection_mean_px"] != ""
            else "N/A"
        )
        dx = f"{row['pose_error_x_mean_mm']:.4f}" if row["pose_error_x_mean_mm"] != "" else "N/A"
        dy = f"{row['pose_error_y_mean_mm']:.4f}" if row["pose_error_y_mean_mm"] != "" else "N/A"
        dt = f"{row['pose_error_theta_mean_deg']:.4f}" if row["pose_error_theta_mean_deg"] != "" else "N/A"
        rigid_p95_txt = f"{rigid_p95:.4f}" if rigid_p95 != "N/A" else "N/A"
        print(
            f"{row['subset']:<15} {row['detection_rate']:>8.1f} {row['quality_score_mean']:>8.3f} "
            f"{dx:>10} {dy:>10} {dt:>10} {rigid_p95_txt:>10} {nr_reproj:>12}"
        )
    print("=" * 112)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    robustness_dir = os.path.join(project_root, "data", "robustness")
    output_dir = os.path.join(project_root, "data", "results")

    print("Starting robustness evaluation...")
    print(f"Template: {template_path}")
    print(f"Data directory: {robustness_dir}")
    summaries = evaluate_robustness(robustness_dir, template_path, output_dir)
    print_summary_table(summaries)


if __name__ == "__main__":
    main()
