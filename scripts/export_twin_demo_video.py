"""
Export SafeVisionTwin demo video from replay frames or latest live session.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from alignment_common import imread_chinese


OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "results", "digital_twin")

DECISION_TEXT = {
    "execute_compensation": "执行补偿",
    "slowdown_recapture": "减速重拍",
    "alarm_no_compensation": "禁止补偿",
    "alarm_loading_anomaly": "上料异常报警",
    "alarm_rotation_anomaly": "旋转异常报警",
}

FSM_TEXT = {
    "NORMAL": "正常",
    "RECOVERING": "恢复中",
    "RECATURE_REQUIRED": "需要重拍",
    "ALARM_LOCKED": "报警锁定",
    "MANUAL_CHECK_REQUIRED": "人工复核",
}

MODE_TEXT = {
    "normal_compensation": "正常补偿",
    "low_quality_recapture": "低质量重拍",
    "loading_anomaly_alarm": "上料异常报警",
    "rotation_anomaly_alarm": "旋转异常报警",
    "mark_damage_alarm": "Mark 损伤报警",
}

MODE_EXPLAIN = {
    "normal_compensation": [
        "模式一：正常补偿",
        "",
        "观察重点：",
        "1. Q 高于执行阈值",
        "2. 决策为执行补偿",
        "3. 虚拟执行器补偿后残差明显下降",
        "",
        "答辩结论：",
        "系统具备正常视觉定位与补偿能力。",
    ],
    "low_quality_recapture": [
        "模式二：低质量重拍",
        "",
        "观察重点：",
        "1. 图像可识别，但 Q 不足以直接执行",
        "2. 决策进入减速重拍",
        "3. 不执行补偿，不把它计为补偿失败",
        "",
        "答辩结论：",
        "系统会在证据不足时主动重拍，而不是盲目补偿。",
    ],
    "loading_anomaly_alarm": [
        "模式三：上料异常报警",
        "",
        "观察重点：",
        "1. 平移偏差超过安全边界",
        "2. 状态机进入报警锁定",
        "3. 平台锁定，不执行补偿",
        "",
        "答辩结论：",
        "系统能够阻断危险上料样本，避免错误贴装。",
    ],
    "rotation_anomaly_alarm": [
        "模式四：旋转异常报警",
        "",
        "观察重点：",
        "1. 角度偏差超过安全边界",
        "2. 决策进入旋转异常报警",
        "3. 不允许继续执行贴装动作",
        "",
        "答辩结论：",
        "系统可识别姿态异常，并触发安全阻断。",
    ],
    "mark_damage_alarm": [
        "模式五：Mark 损伤报警",
        "",
        "观察重点：",
        "1. Mark 损伤导致质量评分下降",
        "2. 系统不给出危险补偿指令",
        "3. 进入禁止补偿或报警路径",
        "",
        "答辩结论：",
        "系统不仅会补偿，也会拒绝不可信视觉结果。",
    ],
}


def _cn_reason(text: object) -> str:
    value = str(text)
    replacements = [
        ("Q passed execute threshold", "Q 已达到执行阈值"),
        ("pose is within safety limits", "位姿处于安全范围内"),
        ("Q is below execute threshold", "Q 低于执行阈值"),
        ("but above recapture threshold", "但仍高于重拍阈值"),
        ("FSM: recovery_confirmation_pending", "状态机: 等待恢复确认"),
        ("stable_execute_normal", "稳定执行，保持正常状态"),
        ("single_recapture_recovering", "单次重拍，进入恢复中"),
        ("recovery_confirmation_pending", "等待恢复确认"),
        ("hard anomaly latched", "硬异常已锁定"),
        ("loading offset exceeds safety limit", "上料偏移超过安全边界"),
        ("rotation exceeds safety limit", "旋转偏差超过安全边界"),
        ("Q below recapture threshold", "Q 低于重拍阈值"),
    ]
    for source, target in replacements:
        value = value.replace(source, target)
    return value


def _load_replay_states() -> List[Dict[str, object]]:
    examples_path = os.path.join(OUTPUT_DIR, "frame_state_examples.json")
    with open(examples_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return list(payload.get("all_demo_modes", []))


def _load_session_states(session_id: str) -> List[Dict[str, object]]:
    log_path = os.path.join(OUTPUT_DIR, "frame_log.csv")
    states = []
    with open(log_path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("stream_session_id") != session_id:
                continue
            state_path = row.get("state_json_path", "")
            if state_path and os.path.exists(state_path):
                with open(state_path, "r", encoding="utf-8") as state_handle:
                    states.append(json.load(state_handle))
    states.sort(key=lambda item: int(item["frame_id"]))
    return states


def _latest_session_id() -> str | None:
    log_path = os.path.join(OUTPUT_DIR, "frame_log.csv")
    if not os.path.exists(log_path):
        return None
    last_session = None
    with open(log_path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            last_session = row.get("stream_session_id") or last_session
    return last_session


def _fit_image(image, width: int, height: int):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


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


def _draw_text_block(canvas, lines, origin, line_height=44, scale=0.95, color=(35, 35, 35), thickness=2):
    del thickness
    x, y = origin
    font = ImageFont.truetype(_font_path(), max(16, int(round(30 * scale))))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for line in lines:
        draw.text((x, y), line, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
        y += line_height
    canvas[:, :, :] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _title_slide(width: int, height: int):
    canvas = np.full((height, width, 3), 246, dtype=np.uint8)
    cv2.rectangle(canvas, (70, 90), (width - 70, height - 90), (255, 255, 255), -1)
    cv2.rectangle(canvas, (70, 90), (width - 70, height - 90), (210, 210, 210), 2)
    _draw_text_block(
        canvas,
        [
            "SafeVisionTwin",
            "芯片封装视觉对位工位数字孪生系统",
            "",
            "视觉检测 -> Q质量评分 -> 安全决策 -> 虚拟执行器",
            "",
            "演示模式: 执行补偿 / 重拍恢复 / 异常报警",
        ],
        (120, 190),
        line_height=58,
        scale=1.1,
    )
    return canvas


def _mode_title_slide(state: Dict[str, object], width: int, height: int):
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.rectangle(canvas, (85, 85), (width - 85, height - 85), (255, 255, 255), -1)
    cv2.rectangle(canvas, (85, 85), (width - 85, height - 85), (210, 210, 210), 2)
    header_color = (
        (50, 160, 70)
        if state["decision"] == "execute_compensation"
        else (30, 180, 230)
        if state["decision"] == "slowdown_recapture"
        else (60, 60, 220)
    )
    cv2.rectangle(canvas, (85, 85), (width - 85, 185), header_color, -1)
    _draw_text_block(
        canvas,
        [
            f"{MODE_TEXT.get(str(state['mode']), str(state['mode']))}",
            f"当前决策：{DECISION_TEXT.get(str(state['decision']), str(state['decision']))}",
        ],
        (135, 112),
        line_height=48,
        scale=1.08,
        color=(255, 255, 255),
    )
    lines = MODE_EXPLAIN.get(str(state["mode"]), [MODE_TEXT.get(str(state["mode"]), str(state["mode"]))])
    _draw_text_block(
        canvas,
        lines,
        (145, 245),
        line_height=54,
        scale=1.02,
        color=(35, 35, 35),
    )
    return canvas


def _state_summary_slide(state: Dict[str, object], width: int, height: int):
    canvas = np.full((height, width, 3), 247, dtype=np.uint8)
    cv2.rectangle(canvas, (70, 70), (width - 70, height - 70), (255, 255, 255), -1)
    cv2.rectangle(canvas, (70, 70), (width - 70, height - 70), (215, 215, 215), 2)
    color = (50, 160, 70) if state["decision"] == "execute_compensation" else (30, 180, 230) if state["decision"] == "slowdown_recapture" else (60, 60, 220)
    _draw_text_block(
        canvas,
        [
            f"演示模式: {MODE_TEXT.get(str(state['mode']), str(state['mode']))}",
            f"当前决策: {DECISION_TEXT.get(str(state['decision']), str(state['decision']))}",
            f"状态机: {FSM_TEXT.get(str(state.get('fsm_state', 'N/A')), str(state.get('fsm_state', 'N/A')))}",
            f"质量评分 Q: {float(state['Q']):.3f}",
            f"残差变化: {float(state['residual_before_mm']):.3f} -> "
            f"{'未执行补偿' if state['residual_after_mm'] is None else f'{float(state['residual_after_mm']):.3f} mm'}",
            "",
            _cn_reason(state["decision_reason"]),
        ],
        (120, 180),
        line_height=54,
        scale=1.0,
        color=color,
    )
    return canvas


def _report_slide(width: int, height: int):
    report_path = os.path.join(OUTPUT_DIR, "visual_twin_report.png")
    image = imread_chinese(report_path)
    if image is None:
        return np.full((height, width, 3), 245, dtype=np.uint8)
    return _fit_image(image, width, height)


def _collect_video_frames(states: List[Dict[str, object]], width: int, height: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    frames.append(_title_slide(width, height))
    for state in states:
        frames.append(_mode_title_slide(state, width, height))
        frame_card = imread_chinese(state["frame_card_path"])
        if frame_card is not None:
            frames.append(_fit_image(frame_card, width, height))
    frames.append(_report_slide(width, height))
    return frames


def export_video(
    states: List[Dict[str, object]],
    output_path: str,
    fps: int = 12,
    seconds_per_panel: float = 4.0,
    resolution: tuple[int, int] = (1920, 1080),
):
    width, height = resolution
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")

    frames = _collect_video_frames(states, width, height)
    repeat_count = max(1, int(round(seconds_per_panel * fps)))
    for index, frame in enumerate(frames):
        panel_repeat = repeat_count
        if index == 0 or index == len(frames) - 1:
            panel_repeat = int(round(repeat_count * 1.25))
        elif index % 2 == 1:
            panel_repeat = int(round(repeat_count * 0.9))
        elif index % 2 == 0:
            panel_repeat = int(round(repeat_count * 1.2))
        for _ in range(panel_repeat):
            writer.write(frame)
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 SafeVisionTwin 中文演示视频。")
    parser.add_argument("--source", choices=["replay", "latest_session", "session"], default="replay")
    parser.add_argument("--session-id", type=str, default="", help="Specific stream session id.")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--seconds-per-panel", type=float, default=4.0)
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(OUTPUT_DIR, "safevision_twin_demo.mp4"),
    )
    args = parser.parse_args()

    if args.source == "replay":
        states = _load_replay_states()
    elif args.source == "latest_session":
        latest = _latest_session_id()
        if latest is None:
            raise RuntimeError("No session found in frame_log.csv")
        states = _load_session_states(latest)
    else:
        if not args.session_id:
            raise ValueError("--session-id is required when --source session")
        states = _load_session_states(args.session_id)

    if not states:
        raise RuntimeError("No states found for video export")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    export_video(
        states=states,
        output_path=args.output,
        fps=args.fps,
        seconds_per_panel=args.seconds_per_panel,
    )
    print(f"演示视频已导出: {args.output}")
    print(f"状态帧数量: {len(states)}")


if __name__ == "__main__":
    main()
