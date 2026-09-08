"""
Industrial TwinState adapter for the SafeVisionTwin web dashboard.

This module keeps the algorithm frame state stable and exposes a compact
front-end protocol for the workstation-level digital twin.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Dict, Iterable, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESS_STAGES = [
    "LOADING",
    "FLY_CAPTURE",
    "MARK_DETECTION",
    "POSE_SOLVING",
    "STAGE_COMPENSATING",
    "COMPENSATION_DONE",
    "DECISION",
    "MATERIAL_PASSED",
    "RECAPTURE_REQUIRED",
    "ALARM_LOCKED",
]


def twin_topology() -> Dict[str, object]:
    return {
        "station": {
            "id": "vision_alignment_station",
            "name": "Vision Alignment Station",
            "description": "Flying-shot Mark detection and XYTheta compensation workstation",
        },
        "devices": [
            {"id": "camera_top", "type": "camera", "name": "Top Camera"},
            {"id": "xytheta_stage", "type": "stage", "name": "XYTheta Stage"},
            {"id": "io_panel", "type": "io", "name": "IO Panel"},
            {"id": "material_carrier", "type": "carrier", "name": "Substrate Carrier"},
        ],
        "thresholds": {
            "q_pass": 0.955,
            "q_retry": 0.65,
            "max_dx_mm": 3.0,
            "max_dtheta_deg": 3.0,
        },
        "stages": PROCESS_STAGES,
    }


def twin_state_schema() -> Dict[str, object]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "SafeVisionTwinState",
        "type": "object",
        "required": [
            "frame_id",
            "timestamp",
            "process_stage",
            "pose",
            "quality",
            "decision",
            "device",
            "fsm",
            "events",
        ],
        "properties": {
            "frame_id": {"type": ["integer", "string"]},
            "timestamp": {"type": "string"},
            "process_stage": {"type": "string", "enum": PROCESS_STAGES},
            "pose": {"type": "object"},
            "quality": {"type": "object"},
            "decision": {"type": "object"},
            "device": {"type": "object"},
            "fsm": {"type": "object"},
            "events": {"type": "array"},
            "telemetry": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "enum": ["controller_feedback", "janus_readonly", "simulation", "unavailable"]},
                    "commanded": {"type": "object"},
                    "actual": {"type": "object"},
                    "velocity": {"type": "object"},
                    "following_error": {"type": "object"},
                    "in_position": {"type": "object"},
                    "axis_alarms": {"type": "object"},
                    "connected": {"type": "boolean"},
                    "fresh": {"type": "boolean"},
                    "complete": {"type": "boolean"},
                    "read_only": {"type": "boolean"},
                    "device_id": {"type": "string"},
                    "data_age_ms": {"type": ["number", "null"]},
                    "missing_fields": {"type": "array", "items": {"type": "string"}},
                },
            },
            "spatial": {"type": "object"},
            "trace": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["VERIFIED", "DEGRADED", "HISTORICAL"]},
                    "capture_id": {"type": ["string", "null"]},
                    "trigger_id": {"type": ["string", "null"]},
                    "material_id": {"type": ["string", "null"]},
                    "association_status": {"type": "string", "enum": ["VERIFIED", "ORDERED_UNVERIFIED", "UNASSIGNED"]},
                    "controller_position_at_capture": {"type": "object"},
                    "warnings": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    }


def _float(value: object, default: float = 0.0) -> float:
    if value in {"", None}:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: object, default: int = 0) -> int:
    if value in {"", None}:
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes"}


def _json_obj(value: object) -> Dict[str, object]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        payload = json.loads(str(value))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _decision_level(action: str, fsm_state: str) -> str:
    if action == "execute_compensation":
        return "OK"
    if action == "slowdown_recapture" or fsm_state in {"RECOVERING", "RECATURE_REQUIRED"}:
        return "RETRY"
    if action.startswith("alarm") or fsm_state in {"ALARM_LOCKED", "MANUAL_CHECK_REQUIRED"}:
        return "ALARM"
    return "UNKNOWN"


def _process_stage(frame_state: Dict[str, object], level: str) -> str:
    override = str(frame_state.get("scenario_process_stage", "")).strip()
    if override in PROCESS_STAGES:
        return override
    if override == "COMPENSATION":
        return "STAGE_COMPENSATING"
    if override == "PASS_OR_ALARM":
        if level == "OK":
            return "MATERIAL_PASSED"
        if level == "RETRY":
            return "RECAPTURE_REQUIRED"
        if level == "ALARM":
            return "ALARM_LOCKED"
    if not _bool(frame_state.get("mark_detected", True)):
        return "ALARM_LOCKED"
    if level == "OK":
        return "MATERIAL_PASSED" if _bool(frame_state.get("compensation_executed")) else "DECISION"
    if level == "RETRY":
        return "RECAPTURE_REQUIRED"
    if level == "ALARM":
        return "ALARM_LOCKED"
    return "DECISION"


def _device_status(frame_state: Dict[str, object], process_stage: str, level: str) -> Dict[str, str]:
    if level == "ALARM":
        camera = "READY"
        stage = "LOCKED"
        io = "ALARM"
        material = "NG_LOCKED"
    elif level == "RETRY":
        camera = "RECAPTURE_REQUESTED"
        stage = "HOLDING"
        io = "RETRY"
        material = "ON_STAGE"
    elif process_stage == "STAGE_COMPENSATING":
        camera = "READY"
        stage = "MOVING"
        io = "OK"
        material = "ON_STAGE"
    elif process_stage == "COMPENSATION_DONE":
        camera = "READY"
        stage = "READY"
        io = "OK"
        material = "ON_STAGE"
    elif process_stage in {"FLY_CAPTURE", "MARK_DETECTION"}:
        camera = "TRIGGERING"
        stage = "HOLDING"
        io = "OK"
        material = "ON_STAGE"
    else:
        camera = "READY"
        stage = "READY"
        io = "OK"
        material = "PASSED" if level == "OK" else "ON_STAGE"
    return {
        "camera_status": camera,
        "stage_status": stage,
        "io_status": io,
        "material_status": material,
    }


def _event(event_type: str, stage: str, message: str, level: str = "INFO") -> Dict[str, str]:
    return {"type": event_type, "stage": stage, "level": level, "message": message}


def _cn_reason(frame_state: Dict[str, object], level: str) -> str:
    q_score = _float(frame_state.get("Q"))
    residual_before = _float(frame_state.get("residual_before_mm"))
    residual_after_raw = frame_state.get("residual_after_mm")
    residual_after = None if residual_after_raw in {"", None} else _float(residual_after_raw)
    if level == "OK" and residual_after is not None:
        return f"Q={q_score:.3f} 已通过阈值，补偿残差 {residual_before:.4f} mm -> {residual_after:.4f} mm，允许放行。"
    if level == "RETRY":
        return f"Q={q_score:.3f} 未达到执行阈值，系统进入减速重拍。"
    if level == "ALARM":
        return "检测到上料、旋转或 Mark 异常，平台锁定并禁止补偿。"
    return str(frame_state.get("decision_reason", "等待状态确认。"))


def _events(frame_state: Dict[str, object], level: str) -> List[Dict[str, str]]:
    events = [
        _event("MATERIAL_ARRIVED", "LOADING", "载具进入视觉对位工位"),
        _event("CAMERA_TRIGGER", "FLY_CAPTURE", "飞拍图像采集完成"),
    ]
    if _bool(frame_state.get("mark_detected", False)):
        events.append(_event("MARK_DETECTED", "MARK_DETECTION", "三点 Mark 检测成功"))
        events.append(_event("POSE_SOLVED", "POSE_SOLVING", "XYTheta 偏差解算完成"))
    else:
        events.append(_event("MARK_MISSING", "MARK_DETECTION", "Mark 检测失败", "ERROR"))

    action = str(frame_state.get("decision", ""))
    if action == "execute_compensation":
        events.append(_event("STAGE_COMPENSATING", "STAGE_COMPENSATING", "XYTheta 平台执行补偿"))
        events.append(_event("COMPENSATION_DONE", "COMPENSATION_DONE", "补偿完成，残差下降", "SUCCESS"))
        events.append(_event("MATERIAL_PASSED", "MATERIAL_PASSED", "载具放行进入下一工序", "SUCCESS"))
    elif level == "RETRY":
        events.append(_event("RECAPTURE_REQUESTED", "RECAPTURE_REQUIRED", "图像质量不足，触发重拍", "WARN"))
    else:
        events.append(_event("ALARM_LOCKED", "ALARM_LOCKED", "异常锁定，禁止补偿", "ERROR"))
    return events


def frame_to_twin_state(frame_state: Dict[str, object]) -> Dict[str, object]:
    action = str(frame_state.get("decision", "unknown"))
    fsm_state = str(frame_state.get("fsm_state", "UNKNOWN"))
    level = _decision_level(action, fsm_state)
    process_stage = _process_stage(frame_state, level)
    residual_after = frame_state.get("residual_after_mm")
    residual_after_value = None if residual_after in {"", None} else _float(residual_after)
    residual_before_value = _float(frame_state.get("residual_before_mm"))
    improvement_percent = None
    if residual_after_value is not None and residual_before_value > 1e-9:
        improvement_percent = max(0.0, (residual_before_value - residual_after_value) / residual_before_value * 100.0)
    command = _json_obj(frame_state.get("command_applied"))
    if not command:
        command = frame_state.get("command_applied", {}) if isinstance(frame_state.get("command_applied"), dict) else {}

    return {
        "frame_id": _int(frame_state.get("frame_id")),
        "timestamp": str(frame_state.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])),
        "station_id": str(frame_state.get("station_id", "VisionAlignmentStation")),
        "source": {
            "type": str(frame_state.get("source_type", "")),
            "mode": str(frame_state.get("mode", "")),
            "subset": str(frame_state.get("subset", "")),
            "image_name": str(frame_state.get("image_name", "")),
            "image_path": str(frame_state.get("image_path", "")),
        },
        "process_stage": process_stage,
        "pose": {
            "dx_mm": _float(frame_state.get("dx_mm")),
            "dy_mm": _float(frame_state.get("dy_mm")),
            "dtheta_deg": _float(frame_state.get("dtheta_deg")),
            "residual_before_mm": residual_before_value,
            "residual_after_mm": residual_after_value,
            "residual_improvement_percent": improvement_percent,
            "mark_reprojection_error_px": _float(frame_state.get("mark_reprojection_error_px")),
        },
        "quality": {
            "q_score": _float(frame_state.get("Q")),
            "template_score": _float(frame_state.get("template_score")),
            "geometry_score": _float(frame_state.get("geometry_score")),
            "clarity_score": _float(frame_state.get("clarity_score")),
            "area_score": _float(frame_state.get("area_score")),
        },
        "decision": {
            "action": action,
            "level": level,
            "reason": _cn_reason(frame_state, level),
            "reason_code": str(frame_state.get("decision_reason_code", "")),
            "status_light": str(frame_state.get("status_light", "gray")),
            "anomaly_type": str(frame_state.get("anomaly_type", "none")),
        },
        "device": _device_status(frame_state, process_stage, level),
        "fsm": {
            "state": fsm_state,
            "reason": str(frame_state.get("fsm_reason", "")),
            "recapture_count": _int(frame_state.get("recapture_count")),
            "anomaly_count": _int(frame_state.get("anomaly_count")),
        },
        "actuator": {
            "plant_mode": str(frame_state.get("plant_mode", "ideal")),
            "command_applied": command,
            "actuator_delay": _int(frame_state.get("actuator_delay")),
            "saturation_triggered": _bool(frame_state.get("saturation_triggered")),
            "compensation_executed": _bool(frame_state.get("compensation_executed")),
        },
        "execution": {
            "state": "VIRTUAL_COMPLETE" if _bool(frame_state.get("compensation_executed")) else "NOT_EXECUTED",
            "source": "virtual_plant",
            "command_planned": command or None,
            "command_sent": False,
            "command_accepted": False,
            "actual_position": frame_state.get("virtual_plant_after_pose"),
            "in_position": False,
            "verification_status": "SIMULATED_ONLY",
        },
        "performance": {"latency_ms": _float(frame_state.get("latency_ms"))},
        "events": _events(frame_state, level),
        "raw_frame_state": frame_state,
    }


def _digital_twin_dir(project_root: str) -> str:
    return os.path.join(project_root, "data", "results", "digital_twin")


def load_latest_twin_state(project_root: str | None = None) -> Dict[str, object] | None:
    root = project_root or PROJECT_ROOT
    path = os.path.join(_digital_twin_dir(root), "frame_state.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return frame_to_twin_state(json.load(handle))


def load_twin_history(project_root: str | None = None, limit: int | None = None) -> List[Dict[str, object]]:
    root = project_root or PROJECT_ROOT
    path = os.path.join(_digital_twin_dir(root), "frame_log.csv")
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[-limit:]
    return [frame_to_twin_state(row) for row in rows]


def write_twin_state_schema(project_root: str | None = None) -> str:
    root = project_root or PROJECT_ROOT
    path = os.path.join(_digital_twin_dir(root), "twin_state_schema_v2.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(twin_state_schema(), handle, ensure_ascii=False, indent=2)
    return path
