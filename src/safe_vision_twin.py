"""
SafeVisionTwin - workstation-level digital twin for TS-FlyAlign.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Sequence

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alignment_common import (
    IMAGE_CENTER,
    TEMPLATE_MARKS,
    flat_columns_to_marks,
    imread_chinese,
    imwrite_chinese,
    read_csv_rows,
    write_csv,
)
from decision_policy import QUALITY_FORMULA, default_policy, final_decision, load_policy
from demo_control_loop import (
    apply_virtual_plant,
    build_virtual_command,
    calculate_position_error,
)
from detect_mark import detect_marks_in_image
from estimate_pose import estimate_pose

STATION_ID = "VisionAlignmentStation"
SYSTEM_NAME = "SafeVisionTwin"
DEFAULT_MARK_POSITION = (180, 180)
MODE_SEQUENCE = [
    ("normal_compensation", "clean"),
    ("low_quality_recapture", "illumination"),
    ("loading_anomaly_alarm", "loading_shift_anomaly"),
    ("rotation_anomaly_alarm", "rotation_anomaly"),
    ("mark_damage_alarm", "mark_damage_anomaly"),
]
FRAME_LOG_FIELDS = [
    "frame_id",
    "mode",
    "subset",
    "station_id",
    "timestamp",
    "image_name",
    "image_path",
    "mark_detected",
    "mark_points",
    "template_score",
    "geometry_score",
    "clarity_score",
    "area_score",
    "Q",
    "dx_mm",
    "dy_mm",
    "dtheta_deg",
    "decision",
    "decision_reason",
    "residual_before_mm",
    "residual_after_mm",
    "compensation_executed",
    "anomaly_type",
    "latency_ms",
]

DECISION_TEXT = {
    "execute_compensation": "执行补偿",
    "slowdown_recapture": "减速重拍",
    "alarm_no_compensation": "禁止补偿",
    "alarm_loading_anomaly": "上料异常报警",
    "alarm_rotation_anomaly": "旋转异常报警",
}

MODE_TEXT = {
    "normal_compensation": "正常补偿",
    "low_quality_recapture": "低质量重拍",
    "loading_anomaly_alarm": "上料异常报警",
    "rotation_anomaly_alarm": "旋转异常报警",
    "mark_damage_alarm": "Mark 损伤报警",
    "real_image": "真实图像",
}

FSM_REASON_TEXT = {
    "stable_execute_normal": "稳定执行，保持正常状态",
    "single_recapture_recovering": "单次重拍，进入恢复中",
    "recovery_confirmation_pending": "等待恢复确认",
    "hard_anomaly_latched": "硬异常已锁定",
}

STATUS_LIGHT_TEXT = {
    "green": "绿色",
    "yellow": "黄色",
    "red": "红色",
    "blue": "蓝色",
    "gray": "灰色",
}

ANOMALY_TEXT = {
    "none": "无",
    "unknown": "未知",
    "loading_shift_anomaly": "上料偏移异常",
    "rotation_anomaly": "旋转异常",
    "mark_damage_anomaly": "Mark 损伤异常",
}


@dataclass
class CandidateRecord:
    mode: str
    subset: str
    image_name: str
    image_path: str
    source_dataset: str
    anomaly_type: str
    dx_gt_mm: float
    dy_gt_mm: float
    dtheta_gt_deg: float
    gt_marks: np.ndarray


def _project_root_from_script(script_dir: str | None = None) -> str:
    if script_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir)


def _digital_twin_dir(project_root: str) -> str:
    return os.path.join(project_root, "data", "results", "digital_twin")


def _baseline_vs_calibrated_summary(project_root: str) -> Dict[str, object]:
    comparison_path = os.path.join(
        project_root, "data", "results", "control_loop_demo", "control_loop_policy_comparison.json"
    )
    if os.path.exists(comparison_path):
        with open(comparison_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return {
        "purpose": "baseline proves compensation; calibrated proves safety blocking",
        "baseline": {},
        "calibrated": {},
    }


def _decision_quality_summary(project_root: str) -> List[Dict[str, str]]:
    path = os.path.join(project_root, "data", "results", "decision_quality_summary.csv")
    return read_csv_rows(path) if os.path.exists(path) else []


def _decision_reason_message(decision: str, reason_code: str, policy: Dict[str, object]) -> str:
    execute_threshold = float(policy["execute_threshold"])
    recapture_threshold = float(policy["recapture_threshold"])
    if reason_code == "detection_failed":
        return "Mark detection failed, compensation blocked."
    if reason_code == "non_rigid_pose":
        return "Non-rigid pose residual is too high, request slowdown and recapture."
    if reason_code == "translation_limit_exceeded":
        return "Translation exceeds ±3.0 mm loading safety boundary."
    if reason_code == "rotation_limit_exceeded":
        return "Rotation exceeds ±3.0 deg placement safety boundary."
    if decision == "execute_compensation":
        return f"Q passed execute threshold ({execute_threshold:.3f}), pose is within safety limits."
    if decision == "slowdown_recapture":
        return (
            f"Q is below execute threshold ({execute_threshold:.3f}) "
            f"but above recapture threshold ({recapture_threshold:.3f})."
        )
    return f"Q is below recapture threshold ({recapture_threshold:.3f}), compensation blocked."


def _status_light(decision: str) -> str:
    if decision == "execute_compensation":
        return "green"
    if decision == "slowdown_recapture":
        return "yellow"
    return "red"


def _status_color(decision: str) -> tuple[int, int, int]:
    if decision == "execute_compensation":
        return (70, 170, 70)
    if decision == "slowdown_recapture":
        return (20, 195, 235)
    return (70, 70, 220)


def _status_color_from_light(status_light: str | None, decision: str) -> tuple[int, int, int]:
    if status_light == "blue":
        return (210, 125, 40)
    if status_light == "green":
        return (70, 170, 70)
    if status_light == "yellow":
        return (20, 195, 235)
    if status_light == "red":
        return (70, 70, 220)
    return _status_color(decision)


def _blank_pose() -> Dict[str, object]:
    return {
        "success": False,
        "dx_mm": 0.0,
        "dy_mm": 0.0,
        "dtheta_deg": 0.0,
        "rigid_residual_px": 0.0,
        "mark_reprojection_error_px": 0.0,
        "is_non_rigid": False,
    }


def _cn_decision(value: object) -> str:
    return DECISION_TEXT.get(str(value), str(value))


def _cn_mode(value: object) -> str:
    return MODE_TEXT.get(str(value), str(value))


def _cn_status_light(value: object) -> str:
    return STATUS_LIGHT_TEXT.get(str(value), str(value))


def _cn_anomaly(value: object) -> str:
    return ANOMALY_TEXT.get(str(value), str(value))


def _cn_reason(text: object) -> str:
    value = str(text)
    replacements = [
        ("Mark detection failed, compensation blocked.", "Mark 检测失败，禁止补偿。"),
        ("Non-rigid pose residual is too high, request slowdown and recapture.", "非刚体残差过大，进入减速重拍。"),
        ("Translation exceeds ±3.0 mm loading safety boundary.", "平移偏差超过 ±3.0 mm 上料安全边界。"),
        ("Rotation exceeds ±3.0 deg placement safety boundary.", "旋转偏差超过 ±3.0° 放置安全边界。"),
        ("Q passed execute threshold", "Q 已达到执行阈值"),
        ("pose is within safety limits.", "位姿处于安全范围内。"),
        ("Q is below execute threshold", "Q 低于执行阈值"),
        ("but above recapture threshold", "但仍高于重拍阈值"),
        ("Q is below recapture threshold", "Q 低于重拍阈值"),
        ("compensation blocked.", "禁止补偿。"),
        ("FSM:", "状态机:"),
    ]
    for source, target in replacements:
        value = value.replace(source, target)
    for source, target in FSM_REASON_TEXT.items():
        value = value.replace(source, target)
    return value


def _font_path() -> str:
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("No Chinese font found in C:\\Windows\\Fonts")


def _draw_text(
    canvas: np.ndarray,
    text: str,
    xy: tuple[int, int],
    font_size: int = 28,
    color: tuple[int, int, int] = (35, 35, 35),
) -> np.ndarray:
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(_font_path(), font_size)
    draw.text(xy, text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _wrap_text(text: str, limit: int) -> List[str]:
    if len(text) <= limit:
        return [text]
    lines: List[str] = []
    current = ""
    for char in text:
        trial = current + char
        if len(trial) > limit and current:
            lines.append(current)
            current = char
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def _load_robustness_records(project_root: str, subsets: Iterable[str]) -> List[CandidateRecord]:
    labels_path = os.path.join(project_root, "data", "robustness", "labels_robustness.csv")
    rows = [row for row in read_csv_rows(labels_path) if row["subset"] in set(subsets)]
    records: List[CandidateRecord] = []
    for row in rows:
        records.append(
            CandidateRecord(
                mode="",
                subset=row["subset"],
                image_name=row["image_name"],
                image_path=os.path.join(project_root, "data", "robustness", row["subset"], "images", row["image_name"]),
                source_dataset="robustness",
                anomaly_type="none",
                dx_gt_mm=float(row["dx_gt_mm"]),
                dy_gt_mm=float(row["dy_gt_mm"]),
                dtheta_gt_deg=float(row["dtheta_gt_deg"]),
                gt_marks=flat_columns_to_marks(row),
            )
        )
    return records


def _load_anomaly_records(project_root: str, subset: str) -> List[CandidateRecord]:
    labels_path = os.path.join(project_root, "data", "decision_anomaly", "labels_decision_anomaly.csv")
    rows = [row for row in read_csv_rows(labels_path) if row["subset"] == subset]
    records: List[CandidateRecord] = []
    for row in rows:
        records.append(
            CandidateRecord(
                mode="",
                subset=row["subset"],
                image_name=row["image_name"],
                image_path=os.path.join(project_root, "data", "decision_anomaly", row["subset"], "images", row["image_name"]),
                source_dataset="decision_anomaly",
                anomaly_type=row["anomaly_type"],
                dx_gt_mm=float(row["dx_gt_mm"]),
                dy_gt_mm=float(row["dy_gt_mm"]),
                dtheta_gt_deg=float(row["dtheta_gt_deg"]),
                gt_marks=flat_columns_to_marks(row),
            )
        )
    return records


def _candidate_sets(project_root: str) -> Dict[str, List[CandidateRecord]]:
    return {
        "normal_compensation": _load_robustness_records(project_root, ["clean"]),
        "low_quality_recapture": _load_robustness_records(project_root, ["illumination", "blur", "occlusion"]),
        "loading_anomaly_alarm": _load_anomaly_records(project_root, "loading_shift_anomaly"),
        "rotation_anomaly_alarm": _load_anomaly_records(project_root, "rotation_anomaly"),
        "mark_damage_alarm": _load_anomaly_records(project_root, "mark_damage_anomaly"),
    }


def _detect_and_pose(record: CandidateRecord, template_path: str) -> tuple[Dict[str, object], Dict[str, object]]:
    detection = detect_marks_in_image(record.image_path, template_path, DEFAULT_MARK_POSITION, return_details=True)
    pose = _blank_pose()
    if detection.get("success"):
        try:
            pose = estimate_pose(detection["marks"])
        except ValueError:
            pose = _blank_pose()
    return detection, pose


def _mode_matches(mode: str, decision: str, reason_code: str, quality_score: float, policy: Dict[str, object]) -> bool:
    if mode == "normal_compensation":
        return decision == "execute_compensation" and quality_score >= float(policy["execute_threshold"])
    if mode == "low_quality_recapture":
        return decision == "slowdown_recapture" and reason_code == "quality_threshold"
    if mode == "loading_anomaly_alarm":
        return decision == "alarm_loading_anomaly"
    if mode == "rotation_anomaly_alarm":
        return decision == "alarm_rotation_anomaly"
    if mode == "mark_damage_alarm":
        return decision == "alarm_no_compensation"
    return False


def _select_demo_records(project_root: str, policy: Dict[str, object], template_path: str) -> List[CandidateRecord]:
    selected: List[CandidateRecord] = []
    candidate_sets = _candidate_sets(project_root)
    for mode, _subset in MODE_SEQUENCE:
        picked = None
        for record in candidate_sets[mode]:
            detection, pose = _detect_and_pose(record, template_path)
            decision, _status, reason_code = final_decision(
                bool(detection.get("success", False)),
                float(detection.get("quality_score", 0.0)),
                pose,
                policy,
            )
            if _mode_matches(mode, decision, reason_code, float(detection.get("quality_score", 0.0)), policy):
                picked = deepcopy(record)
                picked.mode = mode
                break
        if picked is None:
            raise RuntimeError(f"Failed to find demo sample for mode: {mode}")
        selected.append(picked)
    return selected


def _draw_detection_overlay(image, detection: Dict[str, object], pose: Dict[str, object], frame_state: Dict[str, object]):
    canvas = image.copy()
    marks = detection.get("marks", [])
    if marks:
        points = []
        for idx, mark in enumerate(marks):
            x_px = int(round(float(mark["x_px"])))
            y_px = int(round(float(mark["y_px"])))
            points.append((x_px, y_px))
            cv2.circle(canvas, (x_px, y_px), 15, (40, 220, 40), 3)
            cv2.putText(
                canvas,
                f"M{idx}",
                (x_px + 10, y_px - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (35, 35, 35),
                2,
                cv2.LINE_AA,
            )
        if len(points) == 3:
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], True, (30, 170, 255), 2, cv2.LINE_AA)

    panel_color = _status_color_from_light(frame_state.get("status_light"), frame_state["decision"])
    cv2.rectangle(canvas, (30, 30), (540, 300), (250, 250, 250), -1)
    cv2.rectangle(canvas, (30, 30), (540, 300), panel_color, 3)
    lines = [
        f"演示模式: {_cn_mode(frame_state['mode'])}",
        f"质量评分 Q: {frame_state['Q']:.3f}",
        f"当前决策: {_cn_decision(frame_state['decision'])}",
        f"dX / dY: {frame_state['dx_mm']:.3f} / {frame_state['dy_mm']:.3f} mm",
        f"dTheta: {frame_state['dtheta_deg']:.3f} deg",
        f"处理时延: {frame_state['latency_ms']:.2f} ms",
    ]
    y_pos = 76
    for line in lines:
        canvas = _draw_text(canvas, line, (55, y_pos - 24), font_size=28)
        y_pos += 36

    canvas = _draw_text(canvas, "决策原因:", (55, y_pos - 16), font_size=28)
    y_pos += 42
    reason = _cn_reason(frame_state["decision_reason"])
    wrapped = _wrap_text(reason, 26)
    for line in wrapped[:3]:
        canvas = _draw_text(canvas, line, (55, y_pos - 20), font_size=24, color=(55, 55, 55))
        y_pos += 30
    return canvas


def _draw_station_schematic(frame_state: Dict[str, object], size: tuple[int, int] = (920, 680)):
    width, height = size
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.rectangle(canvas, (35, 35), (width - 35, height - 35), (215, 215, 215), 2)
    canvas = _draw_text(canvas, "芯片封装产线 / 视觉对位工位", (55, 40), font_size=30)

    lane_y = height // 2 + 80
    cv2.line(canvas, (60, lane_y), (width - 60, lane_y), (155, 155, 155), 6)
    for x_pos in range(80, width - 80, 90):
        cv2.line(canvas, (x_pos, lane_y - 15), (x_pos + 35, lane_y - 15), (110, 110, 110), 4)

    modules = [
        ("上料", (70, 150), (160, 250)),
        ("传输", (190, 150), (300, 250)),
        ("视觉", (330, 100), (610, 340)),
        ("贴装", (640, 150), (760, 250)),
        ("AOI", (785, 150), (865, 250)),
    ]
    for name, pt1, pt2 in modules:
        cv2.rectangle(canvas, pt1, pt2, (255, 255, 255), -1)
        cv2.rectangle(canvas, pt1, pt2, (180, 180, 180), 2)
        canvas = _draw_text(canvas, name, (pt1[0] + 12, pt1[1] + 6), font_size=24)

    station_left, station_top = 350, 125
    substrate_w, substrate_h = 220, 140
    substrate_center = np.array([station_left + substrate_w / 2, station_top + substrate_h / 2], dtype=np.float32)
    cv2.rectangle(canvas, (station_left, station_top), (station_left + substrate_w, station_top + substrate_h), (235, 240, 252), -1)
    cv2.rectangle(canvas, (station_left, station_top), (station_left + substrate_w, station_top + substrate_h), (80, 90, 120), 2)
    cv2.rectangle(canvas, (station_left + 35, station_top + 22), (station_left + substrate_w - 35, station_top + substrate_h - 22), (215, 225, 245), 2)

    mark_scale = np.array([substrate_w / 1024.0, substrate_h / 1024.0], dtype=np.float32)
    for point in TEMPLATE_MARKS:
        px = int(round(station_left + point[0] * mark_scale[0]))
        py = int(round(station_top + point[1] * mark_scale[1]))
        cv2.circle(canvas, (px, py), 7, (40, 40, 40), -1)

    cv2.rectangle(canvas, (410, 40), (550, 92), (254, 248, 220), -1)
    cv2.rectangle(canvas, (410, 40), (550, 92), (170, 150, 90), 2)
    canvas = _draw_text(canvas, "相机 + 光源", (420, 48), font_size=22, color=(55, 55, 55))
    cv2.line(canvas, (480, 92), (460, 124), (120, 120, 120), 2)
    cv2.line(canvas, (480, 92), (500, 124), (120, 120, 120), 2)
    cv2.polylines(
        canvas,
        [np.asarray([[410, 125], [550, 125], [520, 185], [440, 185]], dtype=np.int32)],
        True,
        (70, 140, 210),
        2,
    )

    before_vector = np.array([float(frame_state["dx_mm"]), float(frame_state["dy_mm"])], dtype=np.float32)
    before_scale = 26.0
    before_end = (
        int(round(substrate_center[0] + before_vector[0] * before_scale)),
        int(round(substrate_center[1] + before_vector[1] * before_scale)),
    )
    cv2.arrowedLine(
        canvas,
        (int(round(substrate_center[0])), int(round(substrate_center[1]))),
        before_end,
        (55, 75, 220),
        3,
        cv2.LINE_AA,
        0,
        0.18,
    )
    canvas = _draw_text(canvas, "补偿前", (before_end[0] + 8, before_end[1] - 28), font_size=20, color=(55, 75, 220))

    if frame_state["compensation_executed"]:
        compensation_vector = np.array(
            [
                float(frame_state["target_correction"]["dx_command_mm"]),
                float(frame_state["target_correction"]["dy_command_mm"]),
            ],
            dtype=np.float32,
        )
        compensation_end = (
            int(round(before_end[0] + compensation_vector[0] * before_scale)),
            int(round(before_end[1] + compensation_vector[1] * before_scale)),
        )
        cv2.arrowedLine(canvas, before_end, compensation_end, (220, 140, 40), 3, cv2.LINE_AA, 0, 0.18)
        canvas = _draw_text(canvas, "补偿指令", (compensation_end[0] + 8, compensation_end[1] + 2), font_size=20, color=(220, 140, 40))

    residual_after = frame_state.get("residual_after_mm")
    if residual_after is not None:
        residual_vector = np.array(
            [
                float(frame_state["virtual_plant_after_pose"]["dx_mm"]),
                float(frame_state["virtual_plant_after_pose"]["dy_mm"]),
            ],
            dtype=np.float32,
        )
        residual_end = (
            int(round(substrate_center[0] + residual_vector[0] * before_scale)),
            int(round(substrate_center[1] + residual_vector[1] * before_scale)),
        )
        cv2.arrowedLine(
            canvas,
            (int(round(substrate_center[0])), int(round(substrate_center[1]))),
            residual_end,
            (55, 160, 75),
            3,
            cv2.LINE_AA,
            0,
            0.18,
        )
        canvas = _draw_text(canvas, "补偿后残差", (residual_end[0] + 8, residual_end[1] - 2), font_size=20, color=(55, 160, 75))

    cv2.rectangle(canvas, (350, 370), (610, 600), (255, 255, 255), -1)
    cv2.rectangle(canvas, (350, 370), (610, 600), (205, 205, 205), 2)
    canvas = _draw_text(canvas, "安全决策面板", (372, 380), font_size=26)
    lines = [
        f"当前决策: {_cn_decision(frame_state['decision'])}",
        f"状态灯: {_cn_status_light(frame_state['status_light'])}",
        f"补偿前残差: {frame_state['residual_before_mm']:.3f} mm",
        f"补偿后残差: {'未执行' if frame_state['residual_after_mm'] is None else frame_state['residual_after_mm']}",
        f"是否执行补偿: {'是' if frame_state['compensation_executed'] else '否'}",
        f"异常类型: {_cn_anomaly(frame_state['anomaly_type'])}",
    ]
    y_pos = 442
    for line in lines:
        canvas = _draw_text(canvas, line, (370, y_pos - 18), font_size=21, color=(55, 55, 55))
        y_pos += 28

    lamp_color = _status_color_from_light(frame_state.get("status_light"), frame_state["decision"])
    cv2.circle(canvas, (565, 405), 18, lamp_color, -1)
    cv2.circle(canvas, (565, 405), 18, (60, 60, 60), 2)

    cv2.rectangle(canvas, (650, 355), (855, 590), (255, 255, 255), -1)
    cv2.rectangle(canvas, (650, 355), (855, 590), (205, 205, 205), 2)
    canvas = _draw_text(canvas, "贴装执行端", (678, 366), font_size=26)
    cv2.rectangle(canvas, (705, 425), (805, 475), (245, 245, 245), -1)
    cv2.rectangle(canvas, (705, 425), (805, 475), (140, 140, 140), 2)
    canvas = _draw_text(canvas, "吸嘴", (725, 437), font_size=22, color=(55, 55, 55))
    cv2.line(canvas, (755, 475), (755, 520), (90, 90, 90), 4)
    nozzle_color = (130, 130, 130) if frame_state["compensation_executed"] else (90, 90, 170)
    cv2.circle(canvas, (755, 545), 16, nozzle_color, -1)
    nozzle_text = "吸嘴已就绪" if frame_state["compensation_executed"] else "吸嘴已锁定"
    canvas = _draw_text(canvas, nozzle_text, (678, 556), font_size=20, color=(55, 55, 55))
    return canvas


def _build_frame_card(station_img, overlay_img, frame_state: Dict[str, object], size: tuple[int, int] = (1600, 900)):
    width, height = size
    canvas = np.full((height, width, 3), 247, dtype=np.uint8)
    cv2.rectangle(canvas, (24, 24), (width - 24, height - 24), (222, 222, 222), 2)
    title = f"{SYSTEM_NAME} / {_cn_mode(frame_state['mode'])}"
    canvas = _draw_text(canvas, title, (40, 28), font_size=34)
    canvas = _draw_text(canvas, _cn_decision(frame_state["decision"]), (40, 72), font_size=26, color=_status_color(frame_state["decision"]))

    station_resized = cv2.resize(station_img, (700, 520), interpolation=cv2.INTER_AREA)
    overlay_resized = cv2.resize(overlay_img, (760, 520), interpolation=cv2.INTER_AREA)
    canvas[130:650, 40:740] = station_resized
    canvas[130:650, 800:1560] = overlay_resized

    cv2.rectangle(canvas, (40, 680), (1560, 860), (255, 255, 255), -1)
    cv2.rectangle(canvas, (40, 680), (1560, 860), (210, 210, 210), 2)

    residual_after_text = "未执行补偿" if frame_state["residual_after_mm"] is None else f"{frame_state['residual_after_mm']:.4f} mm"
    summary_lines = [
        f"位姿偏差: dX={frame_state['dx_mm']:.4f} mm, dY={frame_state['dy_mm']:.4f} mm, dTheta={frame_state['dtheta_deg']:.4f} deg",
        f"质量评分: Q={frame_state['Q']:.3f}  模板={frame_state['template_score']:.3f}  几何={frame_state['geometry_score']:.3f}  清晰度={frame_state['clarity_score']:.3f}",
        f"补偿结果: 补偿前={frame_state['residual_before_mm']:.4f} mm, 补偿后={residual_after_text}",
        f"系统结论: {_cn_decision(frame_state['decision'])}；{_cn_reason(frame_state['decision_reason'])}",
    ]
    y_pos = 716
    for line in summary_lines:
        for wrapped in _wrap_text(line, 50):
            canvas = _draw_text(canvas, wrapped, (68, y_pos - 20), font_size=26, color=(50, 50, 50))
            y_pos += 34
    return canvas


def _format_optional(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


def _render_report(project_root: str, frame_states: Sequence[Dict[str, object]], report_path: str) -> None:
    example_frames = frame_states[:3]
    demo_frames_dir = os.path.join(_digital_twin_dir(project_root), "demo_frames")
    baseline_summary = _baseline_vs_calibrated_summary(project_root)
    decision_summary = _decision_quality_summary(project_root)

    fig = plt.figure(figsize=(18, 12), dpi=160)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.0, 0.9])
    fig.suptitle("SafeVisionTwin / Packaging Vision Alignment Workstation", fontsize=20, fontweight="bold")

    for idx, frame in enumerate(example_frames):
        ax = fig.add_subplot(gs[0, idx])
        card_path = frame["frame_card_path"]
        image = cv2.cvtColor(imread_chinese(card_path), cv2.COLOR_BGR2RGB)
        ax.imshow(image)
        ax.set_title(frame["mode"], fontsize=12)
        ax.axis("off")

    ax_q = fig.add_subplot(gs[1, 0])
    bar_labels = [state["mode"].replace("_", "\n") for state in frame_states]
    template_scores = [state["template_score"] for state in frame_states]
    geometry_scores = [state["geometry_score"] for state in frame_states]
    clarity_scores = [state["clarity_score"] for state in frame_states]
    area_scores = [state["area_score"] for state in frame_states]
    x_pos = np.arange(len(frame_states))
    bar_w = 0.18
    ax_q.bar(x_pos - 1.5 * bar_w, template_scores, width=bar_w, label="template")
    ax_q.bar(x_pos - 0.5 * bar_w, geometry_scores, width=bar_w, label="geometry")
    ax_q.bar(x_pos + 0.5 * bar_w, clarity_scores, width=bar_w, label="clarity")
    ax_q.bar(x_pos + 1.5 * bar_w, area_scores, width=bar_w, label="area")
    ax_q.plot(x_pos, [state["Q"] for state in frame_states], color="black", marker="o", linewidth=2, label="Q")
    ax_q.axhline(0.955, color="#cc5500", linestyle="--", linewidth=1.5, label="execute >= 0.955")
    ax_q.axhline(0.650, color="#777777", linestyle=":", linewidth=1.5, label="recapture >= 0.650")
    ax_q.set_ylim(0.0, 1.05)
    ax_q.set_title("Q Quality Components", fontsize=12)
    ax_q.set_xticks(x_pos)
    ax_q.set_xticklabels(bar_labels, fontsize=9)
    ax_q.legend(fontsize=8, loc="lower left")

    ax_res = fig.add_subplot(gs[1, 1])
    before_vals = [state["residual_before_mm"] for state in frame_states]
    after_vals = [state["residual_after_mm"] if state["residual_after_mm"] is not None else np.nan for state in frame_states]
    ax_res.plot(x_pos, before_vals, color="#d62728", marker="o", linewidth=2, label="before")
    ax_res.plot(x_pos, after_vals, color="#2ca02c", marker="o", linewidth=2, label="after (execute only)")
    ax_res.set_title("Residual Before / After", fontsize=12)
    ax_res.set_xticks(x_pos)
    ax_res.set_xticklabels(bar_labels, fontsize=9)
    ax_res.set_ylabel("mm")
    ax_res.grid(alpha=0.3)
    ax_res.legend(fontsize=8)

    ax_decision = fig.add_subplot(gs[1, 2])
    ax_decision.axis("off")
    decision_lines = [
        "Decision Engine",
        "",
        f"Quality formula: {QUALITY_FORMULA}",
        "Modes:",
    ]
    for state in frame_states:
        decision_lines.append(
            f"- {state['mode']}: {state['decision']} ({state['anomaly_type']})"
        )
    decision_lines.extend(["", "Baseline vs Calibrated:"])
    baseline = baseline_summary.get("baseline", {})
    calibrated = baseline_summary.get("calibrated", {})
    if baseline:
        decision_lines.append(
            f"- baseline executed residual: {baseline.get('executed_error_before_mean_mm', 'N/A')} -> "
            f"{baseline.get('executed_error_after_mean_mm', 'N/A')} mm"
        )
    if calibrated:
        decision_lines.append(
            f"- calibrated executed count: {calibrated.get('executed_count', 'N/A')}, "
            f"improvement: {calibrated.get('improvement_percent', 'N/A')}%"
        )
    if decision_summary:
        decision_lines.extend(["", "Decision calibration summary:"])
        for row in decision_summary:
            decision_lines.append(
                f"- {row['policy']}: unsafe={row['unsafe_execute_count']}, "
                f"normal execute={row['normal_execute_rate']}%, "
                f"anomaly block={row['anomaly_block_rate']}%"
            )
    ax_decision.text(0.0, 1.0, "\n".join(decision_lines), va="top", fontsize=10)

    ax_timeline = fig.add_subplot(gs[2, :2])
    decision_codes = []
    color_map = {
        "execute_compensation": "#2ca02c",
        "slowdown_recapture": "#ffbf00",
        "alarm_no_compensation": "#d62728",
        "alarm_loading_anomaly": "#d62728",
        "alarm_rotation_anomaly": "#d62728",
    }
    for idx, state in enumerate(frame_states):
        decision_codes.append(idx)
        ax_timeline.scatter(idx, 1, s=180, color=color_map[state["decision"]], zorder=3)
        ax_timeline.text(idx, 1.08, state["decision"], ha="center", fontsize=8, rotation=15)
        ax_timeline.text(idx, 0.89, state["mode"], ha="center", fontsize=8)
    ax_timeline.plot(range(len(frame_states)), [1] * len(frame_states), color="#999999", linewidth=1.5)
    ax_timeline.set_ylim(0.82, 1.2)
    ax_timeline.set_yticks([])
    ax_timeline.set_title("Digital Twin Timeline", fontsize=12)
    ax_timeline.set_xticks(range(len(frame_states)))
    ax_timeline.set_xticklabels([f"F{state['frame_id']}" for state in frame_states])
    ax_timeline.grid(axis="x", alpha=0.25)

    ax_info = fig.add_subplot(gs[2, 2])
    ax_info.axis("off")
    info_lines = [
        "Workstation scope",
        "",
        "- Loader / Conveyor / VisionAlignmentStation",
        "- Camera / Light / Substrate / Fiducials",
        "- XYTheta Stage / Decision Panel / Nozzle",
        "",
        "Acceptance points",
        "",
        "- execute: virtual compensation closes residual",
        "- recapture: no improvement metric is counted",
        "- alarm: safe blocking, not compensation failure",
        "",
        "Artifacts: data/results/digital_twin",
    ]
    ax_info.text(0.0, 1.0, "\n".join(info_lines), va="top", fontsize=10)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    fig.savefig(report_path, bbox_inches="tight")
    plt.close(fig)


def _frame_state_to_csv_row(frame_state: Dict[str, object]) -> Dict[str, object]:
    return {
        "frame_id": frame_state["frame_id"],
        "mode": frame_state["mode"],
        "subset": frame_state["subset"],
        "station_id": frame_state["station_id"],
        "timestamp": frame_state["timestamp"],
        "image_name": frame_state["image_name"],
        "image_path": frame_state["image_path"],
        "mark_detected": int(bool(frame_state["mark_detected"])),
        "mark_points": json.dumps(frame_state["mark_points"], ensure_ascii=False),
        "template_score": round(float(frame_state["template_score"]), 6),
        "geometry_score": round(float(frame_state["geometry_score"]), 6),
        "clarity_score": round(float(frame_state["clarity_score"]), 6),
        "area_score": round(float(frame_state["area_score"]), 6),
        "Q": round(float(frame_state["Q"]), 6),
        "dx_mm": round(float(frame_state["dx_mm"]), 6),
        "dy_mm": round(float(frame_state["dy_mm"]), 6),
        "dtheta_deg": round(float(frame_state["dtheta_deg"]), 6),
        "decision": frame_state["decision"],
        "decision_reason": frame_state["decision_reason"],
        "residual_before_mm": round(float(frame_state["residual_before_mm"]), 6),
        "residual_after_mm": "" if frame_state["residual_after_mm"] is None else round(float(frame_state["residual_after_mm"]), 6),
        "compensation_executed": int(bool(frame_state["compensation_executed"])),
        "anomaly_type": frame_state["anomaly_type"],
        "latency_ms": round(float(frame_state["latency_ms"]), 6),
    }


def _schema() -> Dict[str, object]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "SafeVisionTwinFrameState",
        "type": "object",
        "required": [
            "frame_id",
            "station_id",
            "timestamp",
            "image_path",
            "mark_points",
            "template_score",
            "geometry_score",
            "clarity_score",
            "area_score",
            "Q",
            "dx_mm",
            "dy_mm",
            "dtheta_deg",
            "decision",
            "decision_reason",
            "residual_before_mm",
            "compensation_executed",
            "anomaly_type",
            "latency_ms",
        ],
        "properties": {
            "frame_id": {"type": "integer"},
            "station_id": {"type": "string"},
            "timestamp": {"type": "string"},
            "image_path": {"type": "string"},
            "mark_points": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            },
            "template_score": {"type": "number"},
            "geometry_score": {"type": "number"},
            "clarity_score": {"type": "number"},
            "area_score": {"type": "number"},
            "Q": {"type": "number"},
            "dx_mm": {"type": "number"},
            "dy_mm": {"type": "number"},
            "dtheta_deg": {"type": "number"},
            "decision": {"type": "string"},
            "decision_reason": {"type": "string"},
            "residual_before_mm": {"type": "number"},
            "residual_after_mm": {"type": ["number", "null"]},
            "compensation_executed": {"type": "boolean"},
            "anomaly_type": {"type": "string"},
            "latency_ms": {"type": "number"},
        },
    }


def _process_record(
    record: CandidateRecord,
    frame_id: int,
    policy: Dict[str, object],
    template_path: str,
    digital_twin_dir: str,
    timestamp: datetime,
) -> Dict[str, object]:
    start = time.perf_counter()
    detection, pose = _detect_and_pose(record, template_path)
    decision, status, reason_code = final_decision(
        bool(detection.get("success", False)),
        float(detection.get("quality_score", 0.0)),
        pose,
        policy,
    )
    decision_reason = _decision_reason_message(decision, reason_code, policy)
    gt = {
        "dx_gt_mm": record.dx_gt_mm,
        "dy_gt_mm": record.dy_gt_mm,
        "dtheta_gt_deg": record.dtheta_gt_deg,
    }
    residual_before = float(calculate_position_error(record.dx_gt_mm, record.dy_gt_mm))
    command = build_virtual_command(pose, decision)
    after_state = None
    residual_after = None
    if command["execute"]:
        after_state = apply_virtual_plant(gt, command)
        residual_after = float(after_state["position_error_mm"])

    latency_ms = (time.perf_counter() - start) * 1000.0
    scores = detection.get("scores", {})
    image = imread_chinese(record.image_path)
    frame_state = {
        "frame_id": frame_id,
        "mode": record.mode,
        "subset": record.subset,
        "station_id": STATION_ID,
        "system_name": SYSTEM_NAME,
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "image_name": record.image_name,
        "image_path": record.image_path.replace("\\", "/"),
        "mark_detected": bool(detection.get("success", False)),
        "mark_points": [
            [round(float(mark["x_px"]), 4), round(float(mark["y_px"]), 4)] for mark in detection.get("marks", [])
        ],
        "template_score": float(scores.get("template_match", 0.0)),
        "geometry_score": float(scores.get("geometry", 0.0)),
        "clarity_score": float(scores.get("clarity", 0.0)),
        "area_score": float(scores.get("area_consistency", 0.0)),
        "Q": float(detection.get("quality_score", 0.0)),
        "dx_mm": float(pose.get("dx_mm", 0.0)),
        "dy_mm": float(pose.get("dy_mm", 0.0)),
        "dtheta_deg": float(pose.get("dtheta_deg", 0.0)),
        "decision": decision,
        "status": status,
        "decision_reason": decision_reason,
        "decision_reason_code": reason_code,
        "residual_before_mm": residual_before,
        "residual_after_mm": residual_after,
        "compensation_executed": bool(command["execute"]),
        "anomaly_type": record.anomaly_type,
        "latency_ms": latency_ms,
        "quality_formula": QUALITY_FORMULA,
        "policy_source": str(policy.get("source", "baseline_policy")),
        "execute_threshold": float(policy["execute_threshold"]),
        "recapture_threshold": float(policy["recapture_threshold"]),
        "status_light": _status_light(decision),
        "ground_truth_pose": gt,
        "virtual_plant_after_pose": after_state,
        "target_correction": {
            "dx_command_mm": float(command["dx_command_mm"]),
            "dy_command_mm": float(command["dy_command_mm"]),
            "dtheta_command_deg": float(command["dtheta_command_deg"]),
        },
        "rigid_residual_px": float(pose.get("rigid_residual_px", 0.0)),
        "mark_reprojection_error_px": float(pose.get("mark_reprojection_error_px", 0.0)),
    }

    station_img = _draw_station_schematic(frame_state)
    overlay_img = _draw_detection_overlay(image, detection, pose, frame_state)
    demo_frames_dir = os.path.join(digital_twin_dir, "demo_frames")
    os.makedirs(demo_frames_dir, exist_ok=True)
    station_path = os.path.join(demo_frames_dir, f"frame_{frame_id:02d}_{record.mode}_station.png")
    overlay_path = os.path.join(demo_frames_dir, f"frame_{frame_id:02d}_{record.mode}_overlay.png")
    frame_card_path = os.path.join(demo_frames_dir, f"frame_{frame_id:02d}_{record.mode}.png")
    states_dir = os.path.join(digital_twin_dir, "states")
    os.makedirs(states_dir, exist_ok=True)
    frame_json_path = os.path.join(states_dir, f"frame_{frame_id:02d}_{record.mode}.json")
    imwrite_chinese(station_path, station_img)
    imwrite_chinese(overlay_path, overlay_img)
    frame_card = _build_frame_card(station_img, overlay_img, frame_state)
    imwrite_chinese(frame_card_path, frame_card)
    frame_state["station_schematic_path"] = station_path.replace("\\", "/")
    frame_state["overlay_image_path"] = overlay_path.replace("\\", "/")
    frame_state["frame_card_path"] = frame_card_path.replace("\\", "/")
    frame_state["state_json_path"] = frame_json_path.replace("\\", "/")
    with open(frame_json_path, "w", encoding="utf-8") as handle:
        json.dump(frame_state, handle, ensure_ascii=False, indent=2)
    return frame_state


def build_digital_twin_assets(project_root: str | None = None, regenerate: bool = False) -> Dict[str, object]:
    if project_root is None:
        project_root = _project_root_from_script()

    digital_twin_dir = _digital_twin_dir(project_root)
    bundle_path = os.path.join(digital_twin_dir, "frame_state.json")
    if os.path.exists(bundle_path) and not regenerate:
        with open(bundle_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    os.makedirs(digital_twin_dir, exist_ok=True)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    policy = load_policy(os.path.join(project_root, "data", "results"))
    selected_records = _select_demo_records(project_root, policy, template_path)

    start_time = datetime(2026, 5, 28, 14, 32, 1, 123000)
    frame_states = []
    for frame_id, record in enumerate(selected_records, start=1):
        frame_states.append(
            _process_record(
                record,
                frame_id,
                policy,
                template_path,
                digital_twin_dir,
                start_time + timedelta(milliseconds=175 * (frame_id - 1)),
            )
        )

    examples = {
        "normal_compensation": next(state for state in frame_states if state["mode"] == "normal_compensation"),
        "low_quality_recapture": next(state for state in frame_states if state["mode"] == "low_quality_recapture"),
        "anomaly_alarm": next(state for state in frame_states if state["mode"] == "loading_anomaly_alarm"),
        "all_demo_modes": frame_states,
    }

    bundle = {
        "system_name": SYSTEM_NAME,
        "station_id": STATION_ID,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "policy": policy,
        "frames": frame_states,
        "current_frame": frame_states[0],
        "baseline_vs_calibrated": _baseline_vs_calibrated_summary(project_root),
        "decision_quality_summary": _decision_quality_summary(project_root),
    }

    with open(bundle_path, "w", encoding="utf-8") as handle:
        json.dump(bundle, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(digital_twin_dir, "frame_state_examples.json"), "w", encoding="utf-8") as handle:
        json.dump(examples, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(digital_twin_dir, "twin_state_schema.json"), "w", encoding="utf-8") as handle:
        json.dump(_schema(), handle, ensure_ascii=False, indent=2)

    csv_rows = [_frame_state_to_csv_row(state) for state in frame_states]
    write_csv(os.path.join(digital_twin_dir, "frame_log.csv"), FRAME_LOG_FIELDS, csv_rows)

    report_path = os.path.join(digital_twin_dir, "visual_twin_report.png")
    _render_report(project_root, frame_states, report_path)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SafeVisionTwin digital-twin assets.")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate all digital twin assets.")
    args = parser.parse_args()

    project_root = _project_root_from_script()
    bundle = build_digital_twin_assets(project_root=project_root, regenerate=args.regenerate)
    digital_twin_dir = _digital_twin_dir(project_root)
    print("SafeVisionTwin assets ready.")
    print(f"Frames: {len(bundle['frames'])}")
    print(f"Output directory: {digital_twin_dir}")


if __name__ == "__main__":
    main()
