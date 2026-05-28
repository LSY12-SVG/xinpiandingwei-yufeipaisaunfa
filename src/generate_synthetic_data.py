"""
TS-FlyAlign - Synthetic rigid dataset generator.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from alignment_common import (
    IMG_SIZE,
    MM_TO_PX,
    TEMPLATE_MARKS,
    apply_rigid_transform_to_image,
    get_rng,
    imread_chinese,
    imwrite_chinese,
    marks_to_flat_columns,
    rigid_transform_points,
    write_csv,
)

NUM_IMAGES = 100
TRANSLATION_RANGE_MM = 3.0
ROTATION_RANGE_DEG = 3.0
NOISE_STD = 3.0
BRIGHTNESS_VAR = 15
BLUR_KERNEL = 3


def load_template(template_path: str):
    image = imread_chinese(template_path)
    if image is None:
        raise FileNotFoundError(f"Template not found: {template_path}")
    return image


def apply_random_augmentation(image, rng: np.random.Generator):
    augmented = image.copy()
    brightness = int(rng.integers(-BRIGHTNESS_VAR, BRIGHTNESS_VAR + 1))
    augmented = np.clip(augmented.astype(np.int16) + brightness, 0, 255).astype(np.uint8)

    noise = rng.normal(0.0, NOISE_STD, size=augmented.shape).astype(np.int16)
    augmented = np.clip(augmented.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return augmented


def generate_synthetic_data(template_path: str, output_dir: str, num_images: int = NUM_IMAGES):
    template_img = load_template(template_path)
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    rng = get_rng("synthetic")
    labels = []

    for index in range(num_images):
        dx_mm = float(rng.uniform(-TRANSLATION_RANGE_MM, TRANSLATION_RANGE_MM))
        dy_mm = float(rng.uniform(-TRANSLATION_RANGE_MM, TRANSLATION_RANGE_MM))
        dtheta_deg = float(rng.uniform(-ROTATION_RANGE_DEG, ROTATION_RANGE_DEG))
        dx_px = dx_mm * MM_TO_PX
        dy_px = dy_mm * MM_TO_PX

        augmented = apply_random_augmentation(template_img, rng)
        transformed = apply_rigid_transform_to_image(augmented, dx_px, dy_px, dtheta_deg, border_value=40)
        gt_marks = rigid_transform_points(TEMPLATE_MARKS, dx_px, dy_px, dtheta_deg)

        if BLUR_KERNEL > 1:
            kernel = np.zeros((BLUR_KERNEL, BLUR_KERNEL), dtype=np.float32)
            kernel[BLUR_KERNEL // 2, :] = 1.0 / BLUR_KERNEL
            transformed = cv2.filter2D(transformed, -1, kernel)

        image_name = f"synthetic_{index:04d}.png"
        image_path = os.path.join(images_dir, image_name)
        imwrite_chinese(image_path, transformed)

        labels.append(
            {
                "image_id": index,
                "image_name": image_name,
                "subset": "synthetic",
                "dx_gt_mm": round(dx_mm, 6),
                "dy_gt_mm": round(dy_mm, 6),
                "dtheta_gt_deg": round(dtheta_deg, 6),
                "perturbation_type": "rigid+noise+brightness+motion_blur",
                "perturbation_params": '{"noise_std":3.0,"brightness_var":15,"blur_kernel":3}',
                "is_non_rigid_gt": 0,
                **marks_to_flat_columns(gt_marks),
            }
        )

        if (index + 1) % 20 == 0:
            print(f"Generated {index + 1}/{num_images} images...")

    labels_path = os.path.join(output_dir, "labels_gt.csv")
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
    write_csv(labels_path, fieldnames, labels)
    print(f"\nSynthetic data generation completed!")
    print(f"Generated {num_images} images in: {images_dir}")
    print(f"Labels saved to: {labels_path}")
    return labels
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    output_dir = os.path.join(project_root, "data", "synthetic")

    print(f"Template path: {template_path}")
    print(f"Output dir: {output_dir}")
    generate_synthetic_data(template_path, output_dir, NUM_IMAGES)


if __name__ == "__main__":
    main()
