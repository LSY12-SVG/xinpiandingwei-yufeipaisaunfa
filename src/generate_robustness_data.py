"""
TS-FlyAlign - Robustness dataset generator with explicit mark GT.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from alignment_common import (
    MM_TO_PX,
    TEMPLATE_MARKS,
    apply_rigid_transform_to_image,
    build_perspective_matrix,
    get_rng,
    imread_chinese,
    imwrite_chinese,
    json_dumps_compact,
    marks_to_flat_columns,
    perspective_transform_points,
    rigid_transform_points,
    write_csv,
)

NUM_IMAGES_PER_SUBSET = 200
TRANSLATION_RANGE_MM = 3.0
ROTATION_RANGE_DEG = 3.0


def load_template(template_path: str):
    image = imread_chinese(template_path)
    if image is None:
        raise FileNotFoundError(f"Template not found: {template_path}")
    return image


def apply_illumination(image, brightness_factor=1.0, contrast_factor=1.0):
    image_float = image.astype(np.float32)
    bright = image_float * brightness_factor
    mean = float(bright.mean())
    contrast = mean + contrast_factor * (bright - mean)
    return np.clip(contrast, 0, 255).astype(np.uint8)


def apply_gaussian_noise(image, rng: np.random.Generator, std=10.0):
    noise = rng.normal(0.0, std, size=image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def apply_salt_pepper_noise(image, rng: np.random.Generator, prob=0.01):
    output = image.copy()
    random_matrix = rng.random(image.shape[:2])
    output[random_matrix < prob / 2] = 0
    output[random_matrix > 1 - prob / 2] = 255
    return output


def apply_motion_blur(image, kernel_size=5):
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def apply_occlusion(image, mark_positions, rng: np.random.Generator, occlusion_ratio=0.2):
    output = image.copy()
    for mx, my in mark_positions:
        if rng.random() < occlusion_ratio:
            size = max(3, int(10 * rng.random()))
            x = int(round(mx - size // 2 + rng.integers(-size, size + 1)))
            y = int(round(my - size // 2 + rng.integers(-size, size + 1)))
            color = 0 if rng.random() < 0.5 else 255
            cv2.rectangle(output, (x, y), (x + size, y + size), color, -1)
    return output


def generate_subset_data(template_img, output_dir: str, subset_name: str, num_images: int):
    rng = get_rng(subset_name)
    images_dir = os.path.join(output_dir, subset_name, "images")
    os.makedirs(images_dir, exist_ok=True)
    labels = []

    for index in range(num_images):
        dx_mm = float(rng.uniform(-TRANSLATION_RANGE_MM, TRANSLATION_RANGE_MM))
        dy_mm = float(rng.uniform(-TRANSLATION_RANGE_MM, TRANSLATION_RANGE_MM))
        dtheta_deg = float(rng.uniform(-ROTATION_RANGE_DEG, ROTATION_RANGE_DEG))
        dx_px = dx_mm * MM_TO_PX
        dy_px = dy_mm * MM_TO_PX

        transformed = apply_rigid_transform_to_image(template_img, dx_px, dy_px, dtheta_deg, border_value=40)
        gt_marks = rigid_transform_points(TEMPLATE_MARKS, dx_px, dy_px, dtheta_deg)
        perturbation_params = {}
        is_non_rigid_gt = 0

        if subset_name == "illumination":
            brightness = float(rng.uniform(0.6, 1.4))
            contrast = float(rng.uniform(0.7, 1.3))
            transformed = apply_illumination(transformed, brightness, contrast)
            perturbation_params = {"brightness": round(brightness, 4), "contrast": round(contrast, 4)}
        elif subset_name == "noise":
            std = float(rng.uniform(5.0, 15.0))
            transformed = apply_gaussian_noise(transformed, rng, std)
            if rng.random() < 0.5:
                prob = float(rng.uniform(0.01, 0.03))
                transformed = apply_salt_pepper_noise(transformed, rng, prob)
                perturbation_params = {"gaussian_std": round(std, 4), "salt_pepper_prob": round(prob, 4)}
            else:
                perturbation_params = {"gaussian_std": round(std, 4)}
        elif subset_name == "blur":
            kernel_size = int(rng.integers(3, 11) * 2 + 1)
            transformed = apply_motion_blur(transformed, kernel_size)
            perturbation_params = {"kernel_size": kernel_size}
        elif subset_name == "occlusion":
            occlusion_ratio = float(rng.uniform(0.1, 0.25))
            transformed = apply_occlusion(transformed, gt_marks, rng, occlusion_ratio)
            perturbation_params = {"occlusion_ratio": round(occlusion_ratio, 4)}
        elif subset_name == "perspective":
            corner_noise = int(rng.integers(5, 20))
            perspective_matrix, dst_corners = build_perspective_matrix(transformed.shape[1], transformed.shape[0], corner_noise, rng)
            transformed = cv2.warpPerspective(transformed, perspective_matrix, (transformed.shape[1], transformed.shape[0]), borderValue=40)
            gt_marks = perspective_transform_points(gt_marks, perspective_matrix)
            perturbation_params = {
                "corner_noise": corner_noise,
                "dst_corners": np.round(dst_corners, 4).tolist(),
            }
            is_non_rigid_gt = 1

        image_name = f"{subset_name}_{index:04d}.png"
        image_path = os.path.join(images_dir, image_name)
        imwrite_chinese(image_path, transformed)
        labels.append(
            {
                "image_id": index,
                "image_name": image_name,
                "subset": subset_name,
                "dx_gt_mm": round(dx_mm, 6),
                "dy_gt_mm": round(dy_mm, 6),
                "dtheta_gt_deg": round(dtheta_deg, 6),
                "perturbation_type": subset_name,
                "perturbation_params": json_dumps_compact(perturbation_params),
                "is_non_rigid_gt": is_non_rigid_gt,
                **marks_to_flat_columns(gt_marks),
            }
        )

        if (index + 1) % 50 == 0:
            print(f"  [{subset_name}] Generated {index + 1}/{num_images} images...")

    return labels


def generate_robustness_data(template_path: str, output_dir: str):
    template_img = load_template(template_path)
    os.makedirs(output_dir, exist_ok=True)

    all_labels = []
    subsets = ["clean", "illumination", "noise", "blur", "occlusion", "perspective"]
    for subset in subsets:
        print(f"Generating {subset} subset...")
        all_labels.extend(generate_subset_data(template_img, output_dir, subset, NUM_IMAGES_PER_SUBSET))

    labels_path = os.path.join(output_dir, "labels_robustness.csv")
    fieldnames = [
        "image_id",
        "image_name",
        "subset",
        "dx_gt_mm",
        "dy_gt_mm",
        "dtheta_gt_deg",
        "perturbation_type",
        "perturbation_params",
        "is_non_rigid_gt",
        "mark0_x_px",
        "mark0_y_px",
        "mark1_x_px",
        "mark1_y_px",
        "mark2_x_px",
        "mark2_y_px",
    ]
    write_csv(labels_path, fieldnames, all_labels)
    print(f"\nRobustness data generation completed!")
    print(f"Total images: {len(all_labels)}")
    print(f"Labels saved to: {labels_path}")
    return all_labels


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    output_dir = os.path.join(project_root, "data", "robustness")
    print(f"Template path: {template_path}")
    print(f"Output dir: {output_dir}")
    labels = generate_robustness_data(template_path, output_dir)
    for subset in ["clean", "illumination", "noise", "blur", "occlusion", "perspective"]:
        count = sum(1 for label in labels if label["subset"] == subset)
        print(f"  {subset}: {count} images")


if __name__ == "__main__":
    main()
