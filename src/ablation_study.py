"""
TS-FlyAlign - Detector/estimator ablation on synthetic rigid data.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from alignment_common import read_csv_rows, write_csv
from detect_mark import create_single_mark_template, detect_marks, imread_chinese
from estimate_pose import estimate_pose


def load_labels(labels_path: str):
    labels = {}
    for row in read_csv_rows(labels_path):
        labels[row["image_name"]] = {
            "dx": float(row["dx_gt_mm"]),
            "dy": float(row["dy_gt_mm"]),
            "dtheta": float(row["dtheta_gt_deg"]),
        }
    return labels


def detect_template_only(image_path: str, template_path: str):
    image = imread_chinese(image_path)
    image_gray = image if image.ndim == 2 else __import__("cv2").cvtColor(image, __import__("cv2").COLOR_BGR2GRAY)
    patch = create_single_mark_template(template_path, (180, 180))
    result = __import__("cv2").matchTemplate(image_gray, patch, __import__("cv2").TM_CCOEFF_NORMED)
    ys, xs = np.where(result >= 0.55)
    points = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        points.append((x + patch.shape[1] / 2.0, y + patch.shape[0] / 2.0, float(result[y, x])))
    points = sorted(points, key=lambda item: item[2], reverse=True)[:3]
    return points


def run_ablation_study():
    print("=" * 76)
    print("TS-FlyAlign Ablation Study")
    print("=" * 76)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    labels = load_labels(os.path.join(project_root, "data", "synthetic", "labels_gt.csv"))
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    image_files = sorted(Path(os.path.join(project_root, "data", "synthetic", "images")).glob("*.png"))[:100]

    methods = {
        "template_only": {"name": "template_only_top3", "errors_x": [], "errors_y": [], "errors_theta": []},
        "geometry_detector": {"name": "geometry_detector+svd", "errors_x": [], "errors_y": [], "errors_theta": []},
    }

    for image_file in image_files:
        gt = labels[image_file.name]

        template_marks = detect_template_only(str(image_file), template_path)
        if len(template_marks) == 3:
            try:
                pose = estimate_pose(template_marks)
                methods["template_only"]["errors_x"].append(abs(float(pose["dx_mm"]) - gt["dx"]))
                methods["template_only"]["errors_y"].append(abs(float(pose["dy_mm"]) - gt["dy"]))
                methods["template_only"]["errors_theta"].append(abs(float(pose["dtheta_deg"]) - gt["dtheta"]))
            except Exception:
                pass

        detection = detect_marks(str(image_file), template_path, (180, 180))
        if detection["success"]:
            pose = estimate_pose(detection["marks"])
            methods["geometry_detector"]["errors_x"].append(abs(float(pose["dx_mm"]) - gt["dx"]))
            methods["geometry_detector"]["errors_y"].append(abs(float(pose["dy_mm"]) - gt["dy"]))
            methods["geometry_detector"]["errors_theta"].append(abs(float(pose["dtheta_deg"]) - gt["dtheta"]))

    print(f"\n{'Method':<28} {'ΔX MAE(mm)':>12} {'ΔY MAE(mm)':>12} {'Δθ MAE(deg)':>14}")
    print("-" * 72)
    rows = []
    for key, method in methods.items():
        if not method["errors_x"]:
            continue
        row = {
            "method": method["name"],
            "dx_mean_mm": float(np.mean(method["errors_x"])),
            "dx_std_mm": float(np.std(method["errors_x"])),
            "dy_mean_mm": float(np.mean(method["errors_y"])),
            "dy_std_mm": float(np.std(method["errors_y"])),
            "dtheta_mean_deg": float(np.mean(method["errors_theta"])),
            "dtheta_std_deg": float(np.std(method["errors_theta"])),
        }
        rows.append(row)
        print(
            f"{method['name']:<28} {row['dx_mean_mm']:>12.4f} {row['dy_mean_mm']:>12.4f} {row['dtheta_mean_deg']:>14.4f}"
        )

    results_dir = os.path.join(project_root, "data", "results")
    output_path = os.path.join(results_dir, "ablation_study.csv")
    write_csv(
        output_path,
        ["method", "dx_mean_mm", "dx_std_mm", "dy_mean_mm", "dy_std_mm", "dtheta_mean_deg", "dtheta_std_deg"],
        rows,
    )
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    run_ablation_study()
