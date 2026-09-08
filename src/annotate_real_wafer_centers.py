"""
Interactive annotation tool for real wafer/die photos.

Controls:
    1           : annotate die center
    2           : annotate stage/wafer center
    left click  : set selected GT center
    a / left    : previous image
    d / right   : next image
    c           : clear selected center
    x           : clear both centers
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


WINDOW_NAME = "TS-FlyAlign Real Wafer Annotation"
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
                "pred_die_center_x_px": float(row["die_center_x_px"]),
                "pred_die_center_y_px": float(row["die_center_y_px"]),
                "pred_stage_center_x_px": float(row["stage_center_x_px"]),
                "pred_stage_center_y_px": float(row["stage_center_y_px"]),
            }
    return rows


def load_annotations(annotation_csv: Path) -> Dict[str, Dict[str, str]]:
    if not annotation_csv.exists():
        return {}
    with open(annotation_csv, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {row["image_name"]: row for row in reader}


def save_annotations(annotation_csv: Path, rows: List[Dict[str, object]]) -> None:
    ensure_parent(str(annotation_csv))
    fieldnames = [
        "image_name",
        "gt_die_center_x_px",
        "gt_die_center_y_px",
        "gt_stage_center_x_px",
        "gt_stage_center_y_px",
        "pred_die_center_x_px",
        "pred_die_center_y_px",
        "pred_stage_center_x_px",
        "pred_stage_center_y_px",
        "quality_label",
        "expected_decision",
        "note",
    ]
    with open(annotation_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_rows(
    image_paths: List[Path],
    predictions: Dict[str, Dict[str, float]],
    existing: Dict[str, Dict[str, str]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in image_paths:
        old = existing.get(path.name, {})
        pred = predictions.get(path.name, {})
        rows.append(
            {
                "image_name": path.name,
                "gt_die_center_x_px": old.get("gt_die_center_x_px", ""),
                "gt_die_center_y_px": old.get("gt_die_center_y_px", ""),
                "gt_stage_center_x_px": old.get("gt_stage_center_x_px", ""),
                "gt_stage_center_y_px": old.get("gt_stage_center_y_px", ""),
                "pred_die_center_x_px": old.get("pred_die_center_x_px", pred.get("pred_die_center_x_px", "")),
                "pred_die_center_y_px": old.get("pred_die_center_y_px", pred.get("pred_die_center_y_px", "")),
                "pred_stage_center_x_px": old.get("pred_stage_center_x_px", pred.get("pred_stage_center_x_px", "")),
                "pred_stage_center_y_px": old.get("pred_stage_center_y_px", pred.get("pred_stage_center_y_px", "")),
                "quality_label": old.get("quality_label", "normal"),
                "expected_decision": old.get("expected_decision", "execute_compensation"),
                "note": old.get("note", ""),
            }
        )
    return rows


def fit_scale(image_shape: tuple[int, int, int]) -> float:
    height, width = image_shape[:2]
    return min(DISPLAY_MAX_W / width, DISPLAY_MAX_H / height, 1.0)


def _draw_marker(display: np.ndarray, x: object, y: object, scale: float, color: tuple[int, int, int], marker: int) -> None:
    if x in ("", None) or y in ("", None):
        return
    point = (int(round(float(x) * scale)), int(round(float(y) * scale)))
    cv2.drawMarker(display, point, color, marker, 32, 2, cv2.LINE_AA)
    cv2.circle(display, point, 10, color, 2, cv2.LINE_AA)


def draw_row(image: np.ndarray, row: Dict[str, object], index: int, total: int, scale: float, target: str) -> np.ndarray:
    display = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else image.copy()

    _draw_marker(display, row.get("pred_die_center_x_px"), row.get("pred_die_center_y_px"), scale, (0, 255, 255), cv2.MARKER_CROSS)
    _draw_marker(display, row.get("pred_stage_center_x_px"), row.get("pred_stage_center_y_px"), scale, (255, 180, 0), cv2.MARKER_CROSS)
    _draw_marker(display, row.get("gt_die_center_x_px"), row.get("gt_die_center_y_px"), scale, (0, 255, 0), cv2.MARKER_TILTED_CROSS)
    _draw_marker(display, row.get("gt_stage_center_x_px"), row.get("gt_stage_center_y_px"), scale, (255, 0, 255), cv2.MARKER_TILTED_CROSS)

    if all(row.get(k) not in ("", None) for k in ("gt_die_center_x_px", "gt_die_center_y_px", "pred_die_center_x_px", "pred_die_center_y_px")):
        err = float(np.hypot(float(row["pred_die_center_x_px"]) - float(row["gt_die_center_x_px"]), float(row["pred_die_center_y_px"]) - float(row["gt_die_center_y_px"])))
        cv2.putText(display, f"die err={err:.2f}px", (24, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, f"die err={err:.2f}px", (24, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

    texts = [
        f"{index + 1}/{total}  {row['image_name']}",
        f"active GT target: {target}    1=die, 2=stage",
        "yellow=pred die, cyan=pred stage, green=GT die, magenta=GT stage",
        "click=set, A/D=switch, C=clear target, X=clear both, S=save, Q=quit",
    ]
    for idx, text in enumerate(texts):
        y = 34 + idx * 28
        cv2.putText(display, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 1, cv2.LINE_AA)
    return display


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--image-dir", default=str(project_root.parents[0] / "实拍晶元照片"))
    parser.add_argument("--prediction-csv", default=str(project_root / "data" / "results" / "real_wafer_validation" / "real_wafer_detection_results.csv"))
    parser.add_argument("--annotation-csv", default=str(project_root / "data" / "results" / "real_wafer_validation" / "manual_wafer_center_annotations.csv"))
    parser.add_argument("--start-image", default="")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    image_paths = sorted([*image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg"), *image_dir.glob("*.png"), *image_dir.glob("*.bmp")])
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    rows = build_rows(image_paths, load_prediction_map(Path(args.prediction_csv)), load_annotations(Path(args.annotation_csv)))
    first_missing = 0
    for idx, row in enumerate(rows):
        if row["gt_die_center_x_px"] == "" or row["gt_die_center_y_px"] == "":
            first_missing = idx
            break
    if args.start_image:
        matches = [idx for idx, row in enumerate(rows) if row["image_name"] == args.start_image]
        if not matches:
            raise ValueError(f"Start image not found: {args.start_image}")
        first_missing = matches[0]

    state = {"index": first_missing, "scale": 1.0, "target": "die"}

    def persist() -> None:
        save_annotations(Path(args.annotation_csv), rows)
        print(f"[saved] {args.annotation_csv}")

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        idx = int(state["index"])
        scale = float(state["scale"])
        prefix = "gt_die" if state["target"] == "die" else "gt_stage"
        rows[idx][f"{prefix}_center_x_px"] = round(float(x / scale), 3)
        rows[idx][f"{prefix}_center_y_px"] = round(float(y / scale), 3)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    while True:
        idx = int(state["index"])
        image = imread_chinese(str(image_paths[idx]))
        scale = fit_scale(image.shape)
        state["scale"] = scale
        frame = draw_row(image, rows[idx], idx, len(rows), scale, str(state["target"]))
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKeyEx(30)
        if key in (ord("q"), ord("Q"), 27):
            persist()
            break
        if key in (ord("s"), ord("S")):
            persist()
        elif key in (ord("1"),):
            state["target"] = "die"
        elif key in (ord("2"),):
            state["target"] = "stage"
        elif key in (ord("d"), ord("D"), 2555904):
            state["index"] = min(len(rows) - 1, idx + 1)
        elif key in (ord("a"), ord("A"), 2424832):
            state["index"] = max(0, idx - 1)
        elif key in (ord("c"), ord("C")):
            prefix = "gt_die" if state["target"] == "die" else "gt_stage"
            rows[idx][f"{prefix}_center_x_px"] = ""
            rows[idx][f"{prefix}_center_y_px"] = ""
        elif key in (ord("x"), ord("X")):
            for name in ("gt_die_center_x_px", "gt_die_center_y_px", "gt_stage_center_x_px", "gt_stage_center_y_px"):
                rows[idx][name] = ""
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
