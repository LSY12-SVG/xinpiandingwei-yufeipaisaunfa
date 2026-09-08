"""
Interactive center annotation tool for real chip photos.

Usage:
    python src/annotate_real_chip_centers.py

Controls:
    left click  : set GT center
    a / left    : previous image
    d / right   : next image
    c           : clear current annotation
    s           : save CSV
    q / esc     : save and quit
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from alignment_common import ensure_parent, imread_chinese


WINDOW_NAME = "TS-FlyAlign Real Center Annotation"
DISPLAY_MAX_W = 1400
DISPLAY_MAX_H = 900


def load_prediction_map(prediction_csv: Path) -> Dict[str, Dict[str, float]]:
    if not prediction_csv.exists():
        return {}
    rows: Dict[str, Dict[str, float]] = {}
    with open(prediction_csv, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows[row["image_name"]] = {
                "pred_center_x_px": float(row["center_x_px"]),
                "pred_center_y_px": float(row["center_y_px"]),
            }
    return rows


def load_annotations(annotation_csv: Path) -> Dict[str, Dict[str, str]]:
    if not annotation_csv.exists():
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    with open(annotation_csv, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows[row["image_name"]] = row
    return rows


def save_annotations(annotation_csv: Path, rows: List[Dict[str, object]]) -> None:
    ensure_parent(str(annotation_csv))
    with open(annotation_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_name",
                "gt_center_x_px",
                "gt_center_y_px",
                "pred_center_x_px",
                "pred_center_y_px",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def build_rows(
    image_paths: List[Path],
    predictions: Dict[str, Dict[str, float]],
    existing: Dict[str, Dict[str, str]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in image_paths:
        pred = predictions.get(path.name, {})
        old = existing.get(path.name, {})
        rows.append(
            {
                "image_name": path.name,
                "gt_center_x_px": old.get("gt_center_x_px", ""),
                "gt_center_y_px": old.get("gt_center_y_px", ""),
                "pred_center_x_px": old.get("pred_center_x_px", pred.get("pred_center_x_px", "")),
                "pred_center_y_px": old.get("pred_center_y_px", pred.get("pred_center_y_px", "")),
                "note": old.get("note", ""),
            }
        )
    return rows


def fit_scale(image_shape: tuple[int, int, int]) -> float:
    height, width = image_shape[:2]
    return min(DISPLAY_MAX_W / width, DISPLAY_MAX_H / height, 1.0)


def draw_row(image: np.ndarray, row: Dict[str, object], index: int, total: int, scale: float) -> np.ndarray:
    if scale != 1.0:
        display = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        display = image.copy()

    def to_disp(x: float, y: float) -> tuple[int, int]:
        return int(round(x * scale)), int(round(y * scale))

    pred_x = row.get("pred_center_x_px")
    pred_y = row.get("pred_center_y_px")
    gt_x = row.get("gt_center_x_px")
    gt_y = row.get("gt_center_y_px")

    if pred_x not in ("", None) and pred_y not in ("", None):
        px, py = to_disp(float(pred_x), float(pred_y))
        cv2.drawMarker(display, (px, py), (0, 255, 255), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)

    if gt_x not in ("", None) and gt_y not in ("", None):
        gx, gy = to_disp(float(gt_x), float(gt_y))
        cv2.drawMarker(display, (gx, gy), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 30, 2, cv2.LINE_AA)
        cv2.circle(display, (gx, gy), 10, (0, 255, 0), 2, cv2.LINE_AA)

    if pred_x not in ("", None) and pred_y not in ("", None) and gt_x not in ("", None) and gt_y not in ("", None):
        px, py = to_disp(float(pred_x), float(pred_y))
        gx, gy = to_disp(float(gt_x), float(gt_y))
        cv2.line(display, (px, py), (gx, gy), (0, 128, 255), 2, cv2.LINE_AA)
        err = float(np.hypot(float(pred_x) - float(gt_x), float(pred_y) - float(gt_y)))
        cv2.putText(display, f"err={err:.2f}px", (24, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, f"err={err:.2f}px", (24, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

    texts = [
        f"{index + 1}/{total}  {row['image_name']}",
        "yellow=prediction  green=manual GT",
        "left click=set GT, A/D=switch, C=clear, S=save, Q=quit",
    ]
    for idx, text in enumerate(texts):
        y = 34 + idx * 28
        cv2.putText(display, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

    return display


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--image-dir",
        default=str(project_root.parents[0] / "实拍照片"),
    )
    parser.add_argument(
        "--prediction-csv",
        default=str(project_root / "data" / "results" / "real_chip_validation" / "real_chip_detection_results.csv"),
    )
    parser.add_argument(
        "--annotation-csv",
        default=str(project_root / "data" / "results" / "real_chip_validation" / "manual_center_annotations.csv"),
    )
    parser.add_argument(
        "--start-image",
        default="",
        help="Image filename to open first, for example 9.jpg.",
    )
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    prediction_csv = Path(args.prediction_csv)
    annotation_csv = Path(args.annotation_csv)

    image_paths = sorted(
        [*image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg"), *image_dir.glob("*.png"), *image_dir.glob("*.bmp")]
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    predictions = load_prediction_map(prediction_csv)
    existing = load_annotations(annotation_csv)
    rows = build_rows(image_paths, predictions, existing)

    first_missing_index = 0
    for idx, row in enumerate(rows):
        if row["gt_center_x_px"] == "" or row["gt_center_y_px"] == "":
            first_missing_index = idx
            break
    if args.start_image:
        matching_indices = [
            idx for idx, row in enumerate(rows) if row["image_name"] == args.start_image
        ]
        if not matching_indices:
            raise ValueError(f"Start image not found: {args.start_image}")
        first_missing_index = matching_indices[0]

    state = {"index": first_missing_index, "scale": 1.0}

    def persist() -> None:
        save_annotations(annotation_csv, rows)
        print(f"[saved] {annotation_csv}")

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        idx = state["index"]
        scale = state["scale"]
        rows[idx]["gt_center_x_px"] = round(float(x / scale), 3)
        rows[idx]["gt_center_y_px"] = round(float(y / scale), 3)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while True:
        idx = state["index"]
        image = imread_chinese(str(image_paths[idx]))
        scale = fit_scale(image.shape)
        state["scale"] = scale
        frame = draw_row(image, rows[idx], idx, len(rows), scale)
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKeyEx(30)

        if key in (ord("q"), ord("Q"), 27):
            persist()
            break
        if key in (ord("s"), ord("S")):
            persist()
        elif key in (ord("d"), ord("D"), 2555904):
            state["index"] = min(len(rows) - 1, idx + 1)
        elif key in (ord("a"), ord("A"), 2424832):
            state["index"] = max(0, idx - 1)
        elif key in (ord("c"), ord("C")):
            rows[idx]["gt_center_x_px"] = ""
            rows[idx]["gt_center_y_px"] = ""

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
