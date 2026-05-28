"""
TS-FlyAlign - Pose estimation and static rigid evaluation.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Sequence

import cv2
import numpy as np

from alignment_common import (
    IMAGE_CENTER,
    PX_TO_MM,
    TEMPLATE_MARKS,
    flat_columns_to_marks,
    read_csv_rows,
    template_marks_dict,
    write_csv,
)
from detect_mark import detect_marks_in_folder

IMG_SIZE = 1024
REAL_SIZE = 100.0
TEMPLATE_MARKS_DICT = template_marks_dict()
RIGID_RESIDUAL_THRESHOLD_PX = 6.0


def _marks_to_points(detected_marks: Sequence) -> np.ndarray:
    if len(detected_marks) < 3:
        raise ValueError(f"Need at least 3 marks, got {len(detected_marks)}")

    points = []
    for mark in detected_marks[:3]:
        if isinstance(mark, dict):
            points.append([float(mark["x_px"]), float(mark["y_px"])])
        else:
            points.append([float(mark[0]), float(mark[1])])
    return np.asarray(points, dtype=np.float32)


def _normalize_angle(angle_deg: float) -> float:
    while angle_deg > 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    return angle_deg


def estimate_pose(detected_marks: Sequence, rigid_residual_threshold_px: float = RIGID_RESIDUAL_THRESHOLD_PX) -> Dict[str, object]:
    dst_points = _marks_to_points(detected_marks)
    src_points = TEMPLATE_MARKS.astype(np.float32)

    matrix, _ = cv2.estimateAffinePartial2D(src_points, dst_points, method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("Rigid transform estimation failed")

    a, b = float(matrix[0, 0]), float(matrix[0, 1])
    theta_deg = _normalize_angle(math.degrees(math.atan2(b, a)))
    transformed = cv2.transform(src_points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    residuals_px = np.linalg.norm(transformed - dst_points, axis=1)
    rigid_residual_px = float(np.mean(residuals_px))
    rigid_residual_mm = rigid_residual_px * PX_TO_MM

    inverse_rotation = cv2.getRotationMatrix2D((float(IMAGE_CENTER[0]), float(IMAGE_CENTER[1])), -theta_deg, 1.0)
    unrotated_points = cv2.transform(dst_points.reshape(-1, 1, 2), inverse_rotation).reshape(-1, 2)
    rigid_translation = np.mean(unrotated_points - src_points, axis=0)
    dx_mm = float(rigid_translation[0] * PX_TO_MM)
    dy_mm = float(rigid_translation[1] * PX_TO_MM)

    return {
        "success": True,
        "dx_mm": dx_mm,
        "dy_mm": dy_mm,
        "dtheta_deg": theta_deg,
        "rigid_residual_px": rigid_residual_px,
        "rigid_residual_mm": rigid_residual_mm,
        "mark_reprojection_error_px": rigid_residual_px,
        "is_non_rigid": bool(rigid_residual_px > rigid_residual_threshold_px),
        "transform_matrix": matrix,
    }


def estimate_pose_from_marks(detected_marks: Sequence, return_details: bool = False):
    result = estimate_pose(detected_marks)
    if return_details:
        return result
    return result["dx_mm"], result["dy_mm"], result["dtheta_deg"]


def _load_label_map(labels_file: str) -> Dict[str, Dict[str, object]]:
    labels = {}
    for row in read_csv_rows(labels_file):
        labels[row["image_name"]] = {
            "dx_gt_mm": float(row["dx_gt_mm"]),
            "dy_gt_mm": float(row["dy_gt_mm"]),
            "dtheta_gt_deg": float(row["dtheta_gt_deg"]),
            "is_non_rigid_gt": bool(int(row.get("is_non_rigid_gt", "0"))),
            "gt_marks": flat_columns_to_marks(row),
        }
    return labels


def run_evaluation(labels_file: str, mark_detection_results: Dict[str, Dict[str, object]]) -> List[Dict[str, object]]:
    gt_labels = _load_label_map(labels_file)
    errors: List[Dict[str, object]] = []

    for img_name, detection in mark_detection_results.items():
        gt = gt_labels.get(img_name)
        if gt is None:
            continue

        record: Dict[str, object] = {
            "image_name": img_name,
            "dx_gt_mm": gt["dx_gt_mm"],
            "dy_gt_mm": gt["dy_gt_mm"],
            "dtheta_gt_deg": gt["dtheta_gt_deg"],
            "quality_score": float(detection.get("quality_score", 0.0)),
            "decision": detection.get("decision", "reject_capture"),
            "status": detection.get("status", "ALIGN_ALARM"),
            "detection_success": bool(detection.get("success", False)),
            "candidate_count": int(detection.get("candidate_count", 0)),
            "is_non_rigid_gt": int(bool(gt["is_non_rigid_gt"])),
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
            errors.append(record)
            continue

        pose = estimate_pose(detection["marks"])
        detected_points = _marks_to_points(detection["marks"])
        reprojection_error_px = float(np.mean(np.linalg.norm(detected_points - gt["gt_marks"], axis=1)))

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

        if not gt["is_non_rigid_gt"]:
            error_theta = abs(float(pose["dtheta_deg"]) - float(gt["dtheta_gt_deg"]))
            if error_theta > 180.0:
                error_theta = 360.0 - error_theta
            record.update(
                {
                    "error_x_mm": round(abs(float(pose["dx_mm"]) - float(gt["dx_gt_mm"])), 6),
                    "error_y_mm": round(abs(float(pose["dy_mm"]) - float(gt["dy_gt_mm"])), 6),
                    "error_theta_deg": round(error_theta, 6),
                }
            )
        else:
            record.update({"error_x_mm": "", "error_y_mm": "", "error_theta_deg": ""})

        errors.append(record)

    return errors


def compute_error_statistics(errors: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, float]] | None:
    rigid_records = [row for row in errors if row["detection_success"] and not int(row["is_non_rigid_gt"])]
    if not rigid_records:
        return None

    error_x = np.asarray([float(row["error_x_mm"]) for row in rigid_records], dtype=np.float32)
    error_y = np.asarray([float(row["error_y_mm"]) for row in rigid_records], dtype=np.float32)
    error_theta = np.asarray([float(row["error_theta_deg"]) for row in rigid_records], dtype=np.float32)
    reprojection = np.asarray([float(row["mark_reprojection_error_px"]) for row in rigid_records], dtype=np.float32)

    return {
        "count": {"value": float(len(rigid_records))},
        "error_x": {"mean": float(error_x.mean()), "std": float(error_x.std()), "max": float(error_x.max())},
        "error_y": {"mean": float(error_y.mean()), "std": float(error_y.std()), "max": float(error_y.max())},
        "error_theta": {
            "mean": float(error_theta.mean()),
            "std": float(error_theta.std()),
            "max": float(error_theta.max()),
        },
        "reprojection": {
            "mean": float(reprojection.mean()),
            "p95": float(np.percentile(reprojection, 95)),
            "max": float(reprojection.max()),
        },
    }


def print_error_table(errors: Sequence[Dict[str, object]], stats=None, limit: int = 10) -> None:
    print("\n" + "=" * 96)
    print("STATIC RIGID EVALUATION")
    print("=" * 96)
    if stats:
        count = int(stats["count"]["value"])
        print(f"Rigid samples: {count}")
        print(
            f"X Error Mean={stats['error_x']['mean']:.4f} mm, "
            f"Y Error Mean={stats['error_y']['mean']:.4f} mm, "
            f"Theta Error Mean={stats['error_theta']['mean']:.4f} deg"
        )
        print(
            f"Reprojection Mean={stats['reprojection']['mean']:.4f} px, "
            f"P95={stats['reprojection']['p95']:.4f} px"
        )

    print("-" * 96)
    print(
        f"{'Image':<20} {'Q':>6} {'DX Err':>10} {'DY Err':>10} {'DTH Err':>10} "
        f"{'RigidRes':>10} {'Reproj':>10} {'Decision':>16}"
    )
    print("-" * 96)
    shown = 0
    for row in errors:
        if not row["detection_success"]:
            continue
        dx_err = row["error_x_mm"] if row["error_x_mm"] != "" else "N/A"
        dy_err = row["error_y_mm"] if row["error_y_mm"] != "" else "N/A"
        dt_err = row["error_theta_deg"] if row["error_theta_deg"] != "" else "N/A"
        print(
            f"{row['image_name']:<20} {float(row['quality_score']):>6.3f} "
            f"{str(dx_err):>10} {str(dy_err):>10} {str(dt_err):>10} "
            f"{float(row['rigid_residual_px']):>10.4f} {float(row['mark_reprojection_error_px']):>10.4f} "
            f"{str(row['decision']):>16}"
        )
        shown += 1
        if shown >= limit:
            break
    print("=" * 96)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    synthetic_folder = os.path.join(project_root, "data", "synthetic", "images")
    labels_file = os.path.join(project_root, "data", "synthetic", "labels_gt.csv")

    print("\nDetecting marks in all synthetic images...")
    detection_results = detect_marks_in_folder(synthetic_folder, template_path, (180, 180), return_details=True)

    print("\nEvaluating rigid pose estimation...")
    errors = run_evaluation(labels_file, detection_results)
    stats = compute_error_statistics(errors)
    print_error_table(errors, stats, limit=10)

    results_dir = os.path.join(project_root, "data", "results")
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, "evaluation_results.csv")
    fieldnames = [
        "image_name",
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
        "candidate_count",
        "rigid_residual_px",
        "rigid_residual_mm",
        "mark_reprojection_error_px",
        "detection_success",
        "is_non_rigid_gt",
        "is_non_rigid_pred",
    ]
    write_csv(results_file, fieldnames, errors)
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
