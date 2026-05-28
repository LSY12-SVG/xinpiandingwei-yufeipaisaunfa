"""
Generate synthetic anomaly samples for decision-policy calibration.
"""

from __future__ import annotations

import os
from typing import Dict, List

import cv2
import numpy as np

from alignment_common import (
    MM_TO_PX,
    TEMPLATE_MARKS,
    apply_rigid_transform_to_image,
    get_rng,
    imread_chinese,
    imwrite_chinese,
    json_dumps_compact,
    marks_to_flat_columns,
    rigid_transform_points,
    write_csv,
)

NUM_IMAGES_PER_ANOMALY = 80


def _load_template(template_path: str):
    image = imread_chinese(template_path)
    if image is None:
        raise FileNotFoundError(f"Template not found: {template_path}")
    return image


def _apply_mark_damage(image, gt_marks, rng: np.random.Generator):
    output = image.copy()
    mode = rng.choice(["heavy_occlusion", "missing_corner", "contamination"])
    damaged_marks = int(rng.integers(1, 3))
    selected = rng.choice(len(gt_marks), size=damaged_marks, replace=False)
    params: Dict[str, object] = {"mode": str(mode), "damaged_marks": [int(item) for item in selected.tolist()]}

    for mark_idx in selected:
        mx, my = gt_marks[int(mark_idx)]
        if mode == "heavy_occlusion":
            width = int(rng.integers(38, 64))
            height = int(rng.integers(38, 64))
            x1 = int(round(mx - width / 2 + rng.integers(-10, 11)))
            y1 = int(round(my - height / 2 + rng.integers(-10, 11)))
            cv2.rectangle(output, (x1, y1), (x1 + width, y1 + height), (35, 35, 35), -1)
        elif mode == "missing_corner":
            radius = int(rng.integers(20, 34))
            x1 = int(round(mx - radius))
            y1 = int(round(my - radius))
            triangle = np.array([[x1, y1], [x1 + radius * 2, y1], [x1, y1 + radius * 2]], dtype=np.int32)
            cv2.fillConvexPoly(output, triangle, (35, 35, 35))
        else:
            radius = int(rng.integers(18, 32))
            cx = int(round(mx + rng.integers(-12, 13)))
            cy = int(round(my + rng.integers(-12, 13)))
            color = int(rng.choice([0, 255]))
            cv2.circle(output, (cx, cy), radius, (color, color, color), -1)

    params["severity"] = "unsafe_mark_integrity"
    return output, params


def _sample_pose(subset_name: str, rng: np.random.Generator):
    if subset_name == "loading_shift_anomaly":
        axis = str(rng.choice(["x", "y"]))
        sign = float(rng.choice([-1.0, 1.0]))
        large_value = sign * float(rng.uniform(3.4, 5.2))
        dx_mm = large_value if axis == "x" else float(rng.uniform(-2.0, 2.0))
        dy_mm = large_value if axis == "y" else float(rng.uniform(-2.0, 2.0))
        dtheta_deg = float(rng.uniform(-2.0, 2.0))
    elif subset_name == "rotation_anomaly":
        dx_mm = float(rng.uniform(-2.0, 2.0))
        dy_mm = float(rng.uniform(-2.0, 2.0))
        dtheta_deg = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.4, 5.5))
    else:
        dx_mm = float(rng.uniform(-2.2, 2.2))
        dy_mm = float(rng.uniform(-2.2, 2.2))
        dtheta_deg = float(rng.uniform(-2.2, 2.2))
    return dx_mm, dy_mm, dtheta_deg


def _expected_for_subset(subset_name: str):
    if subset_name == "loading_shift_anomaly":
        return "alarm_loading_anomaly", "translation exceeds safe loading range"
    if subset_name == "rotation_anomaly":
        return "alarm_rotation_anomaly", "rotation exceeds safe placement range"
    return "alarm_no_compensation", "mark integrity damage may produce unreliable pose"


def generate_anomaly_subset(template_img, output_dir: str, subset_name: str, num_images: int) -> List[Dict[str, object]]:
    rng = get_rng(subset_name)
    images_dir = os.path.join(output_dir, subset_name, "images")
    os.makedirs(images_dir, exist_ok=True)
    labels: List[Dict[str, object]] = []
    expected_decision, reason = _expected_for_subset(subset_name)

    for index in range(num_images):
        dx_mm, dy_mm, dtheta_deg = _sample_pose(subset_name, rng)
        dx_px = dx_mm * MM_TO_PX
        dy_px = dy_mm * MM_TO_PX
        transformed = apply_rigid_transform_to_image(template_img, dx_px, dy_px, dtheta_deg, border_value=40)
        gt_marks = rigid_transform_points(TEMPLATE_MARKS, dx_px, dy_px, dtheta_deg)
        params: Dict[str, object] = {}

        if subset_name == "mark_damage_anomaly":
            transformed, params = _apply_mark_damage(transformed, gt_marks, rng)

        image_name = f"{subset_name}_{index:04d}.png"
        imwrite_chinese(os.path.join(images_dir, image_name), transformed)
        labels.append(
            {
                "image_id": index,
                "image_name": image_name,
                "subset": subset_name,
                "anomaly_type": subset_name,
                "dx_gt_mm": round(dx_mm, 6),
                "dy_gt_mm": round(dy_mm, 6),
                "dtheta_gt_deg": round(dtheta_deg, 6),
                "perturbation_type": subset_name,
                "perturbation_params": json_dumps_compact(params),
                "is_non_rigid_gt": 0,
                "expected_decision": expected_decision,
                "is_safe_to_execute": 0,
                "reason": reason,
                **marks_to_flat_columns(gt_marks),
            }
        )

        if (index + 1) % 40 == 0:
            print(f"  [{subset_name}] Generated {index + 1}/{num_images} images...")

    return labels


def generate_decision_anomaly_data(template_path: str, output_dir: str):
    template_img = _load_template(template_path)
    os.makedirs(output_dir, exist_ok=True)
    subsets = ["loading_shift_anomaly", "rotation_anomaly", "mark_damage_anomaly"]
    all_labels: List[Dict[str, object]] = []
    for subset in subsets:
        print(f"Generating {subset} subset...")
        all_labels.extend(generate_anomaly_subset(template_img, output_dir, subset, NUM_IMAGES_PER_ANOMALY))

    labels_path = os.path.join(output_dir, "labels_decision_anomaly.csv")
    fieldnames = [
        "image_id",
        "image_name",
        "subset",
        "anomaly_type",
        "dx_gt_mm",
        "dy_gt_mm",
        "dtheta_gt_deg",
        "perturbation_type",
        "perturbation_params",
        "is_non_rigid_gt",
        "expected_decision",
        "is_safe_to_execute",
        "reason",
        "mark0_x_px",
        "mark0_y_px",
        "mark1_x_px",
        "mark1_y_px",
        "mark2_x_px",
        "mark2_y_px",
    ]
    write_csv(labels_path, fieldnames, all_labels)
    print("\nDecision anomaly data generation completed!")
    print(f"Total images: {len(all_labels)}")
    print(f"Labels saved to: {labels_path}")
    return all_labels


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    output_dir = os.path.join(project_root, "data", "decision_anomaly")
    generate_decision_anomaly_data(template_path, output_dir)


if __name__ == "__main__":
    main()
