"""
Shared realtime runtime for SafeVisionTwin.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import cv2
import numpy as np

from alignment_common import flat_columns_to_marks, imread_chinese, imwrite_chinese, read_csv_rows, write_csv
from decision_policy import QUALITY_FORMULA, final_decision, load_policy
from demo_control_loop import build_virtual_command, calculate_position_error
from detect_mark import detect_marks_in_image
from estimate_pose import estimate_pose
from safe_vision_twin import (
    CandidateRecord,
    _baseline_vs_calibrated_summary,
    _build_frame_card,
    _decision_quality_summary,
    _decision_reason_message,
    _digital_twin_dir,
    _draw_detection_overlay,
    _draw_station_schematic,
    _project_root_from_script,
    _render_report,
    _select_demo_records,
)

from .plant_models import PlantConfig, VirtualPlantModel
from .safety_fsm import (
    ALARM_LOCKED,
    MANUAL_CHECK_REQUIRED,
    NORMAL,
    RECATURE_REQUIRED,
    RECOVERING,
    TwinSafetyFSM,
)

FRAME_LOG_FIELDS = [
    "frame_id",
    "stream_session_id",
    "source_type",
    "mode",
    "subset",
    "station_id",
    "timestamp",
    "image_name",
    "image_path",
    "state_json_path",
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
    "decision_base",
    "decision",
    "decision_reason",
    "fsm_state",
    "fsm_reason",
    "recapture_count",
    "anomaly_count",
    "residual_before_mm",
    "residual_after_mm",
    "compensation_executed",
    "anomaly_type",
    "plant_mode",
    "command_raw",
    "command_applied",
    "actuator_delay",
    "saturation_triggered",
    "latency_ms",
]

STATION_ID = "VisionAlignmentStation"


@dataclass
class TwinRecord:
    mode: str
    subset: str
    image_name: str
    image_path: str
    source_dataset: str
    anomaly_type: str
    dx_gt_mm: float | None = None
    dy_gt_mm: float | None = None
    dtheta_gt_deg: float | None = None
    gt_marks: np.ndarray | None = None
    source_type: str = "synthetic_demo"


def _light_name(frame_state: Dict[str, object]) -> str:
    if str(frame_state.get("fsm_state")) == RECOVERING:
        return "blue"
    if str(frame_state.get("fsm_state")) == RECATURE_REQUIRED:
        return "yellow"
    if str(frame_state.get("decision")) == "execute_compensation":
        return "green"
    if str(frame_state.get("decision")).startswith("alarm"):
        return "red"
    return "yellow"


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


def _ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _write_json(path: str, payload: object) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _append_csv(path: str, fieldnames: Sequence[str], row: Dict[str, object]) -> None:
    _ensure_parent(path)
    file_exists = os.path.exists(path)
    if file_exists:
        with open(path, "r", newline="", encoding="utf-8") as handle:
            header_line = handle.readline().strip()
        current_header = header_line.split(",") if header_line else []
        if list(fieldnames) != current_header:
            file_exists = False
    mode = "a" if file_exists else "w"
    with open(path, mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _list_image_files(image_dir: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return [
        str(path)
        for path in sorted(Path(image_dir).iterdir())
        if path.is_file() and path.suffix.lower() in exts
    ]


def load_real_image_records(image_dir: str) -> List[TwinRecord]:
    records = []
    for path in _list_image_files(image_dir):
        records.append(
            TwinRecord(
                mode="real_image",
                subset="real_images",
                image_name=os.path.basename(path),
                image_path=path,
                source_dataset="real_images",
                anomaly_type="unknown",
                gt_marks=None,
                source_type="real_images",
            )
        )
    return records


def select_demo_records(project_root: str, policy: Dict[str, object], template_path: str) -> List[TwinRecord]:
    selected = _select_demo_records(project_root, policy, template_path)
    records = []
    for item in selected:
        records.append(
            TwinRecord(
                mode=item.mode,
                subset=item.subset,
                image_name=item.image_name,
                image_path=item.image_path,
                source_dataset=item.source_dataset,
                anomaly_type=item.anomaly_type,
                dx_gt_mm=item.dx_gt_mm,
                dy_gt_mm=item.dy_gt_mm,
                dtheta_gt_deg=item.dtheta_gt_deg,
                gt_marks=item.gt_marks,
                source_type="synthetic_demo",
            )
        )
    return records


def _state_schema() -> Dict[str, object]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "SafeVisionTwinRealtimeFrameState",
        "type": "object",
        "required": [
            "frame_id",
            "source_type",
            "timestamp",
            "image_path",
            "mark_points",
            "Q",
            "decision",
            "decision_reason",
            "fsm_state",
            "fsm_reason",
            "residual_before_mm",
            "compensation_executed",
            "plant_mode",
            "command_raw",
            "command_applied",
            "latency_ms",
        ],
        "properties": {
            "frame_id": {"type": "integer"},
            "source_type": {"type": "string"},
            "timestamp": {"type": "string"},
            "image_path": {"type": "string"},
            "state_json_path": {"type": "string"},
            "mark_points": {"type": "array"},
            "Q": {"type": "number"},
            "decision": {"type": "string"},
            "decision_reason": {"type": "string"},
            "fsm_state": {"type": "string"},
            "fsm_reason": {"type": "string"},
            "recapture_count": {"type": "integer"},
            "anomaly_count": {"type": "integer"},
            "residual_before_mm": {"type": "number"},
            "residual_after_mm": {"type": ["number", "null"]},
            "compensation_executed": {"type": "boolean"},
            "plant_mode": {"type": "string"},
            "command_raw": {"type": "object"},
            "command_applied": {"type": "object"},
            "actuator_delay": {"type": "integer"},
            "saturation_triggered": {"type": "boolean"},
            "latency_ms": {"type": "number"},
        },
    }


class TwinRuntimeEngine:
    def __init__(
        self,
        project_root: str | None = None,
        plant_mode: str = "ideal",
        source_type: str = "synthetic_demo",
        policy: Dict[str, object] | None = None,
    ) -> None:
        self.project_root = project_root or _project_root_from_script()
        self.output_dir = _digital_twin_dir(self.project_root)
        self.template_path = os.path.join(self.project_root, "data", "template", "carrier_template.png")
        self.policy = policy or load_policy(os.path.join(self.project_root, "data", "results"))
        config = PlantConfig(mode=plant_mode)
        self.plant = VirtualPlantModel(config=config)
        self.fsm = TwinSafetyFSM()
        self.source_type = source_type
        self.session_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    def reset(self) -> None:
        self.plant.reset()
        self.fsm.reset()

    def _detect_and_pose(self, record: TwinRecord) -> tuple[Dict[str, object], Dict[str, object]]:
        detection = detect_marks_in_image(record.image_path, self.template_path, (180, 180), return_details=True)
        pose = _blank_pose()
        if detection.get("success"):
            try:
                pose = estimate_pose(detection["marks"])
            except ValueError:
                pose = _blank_pose()
        return detection, pose

    def _pose_reference(self, record: TwinRecord, pose: Dict[str, object]) -> Dict[str, float]:
        if record.dx_gt_mm is not None and record.dy_gt_mm is not None and record.dtheta_gt_deg is not None:
            return {
                "dx_mm": float(record.dx_gt_mm),
                "dy_mm": float(record.dy_gt_mm),
                "dtheta_deg": float(record.dtheta_gt_deg),
            }
        return {
            "dx_mm": float(pose.get("dx_mm", 0.0)),
            "dy_mm": float(pose.get("dy_mm", 0.0)),
            "dtheta_deg": float(pose.get("dtheta_deg", 0.0)),
        }

    def _render_live_visuals(self, frame_state: Dict[str, object], detection: Dict[str, object], pose: Dict[str, object], frame_id: int) -> Dict[str, str]:
        live_dir = os.path.join(self.output_dir, "live_frames")
        os.makedirs(live_dir, exist_ok=True)
        image = imread_chinese(frame_state["image_path"])
        station_img = _draw_station_schematic(frame_state)
        overlay_img = _draw_detection_overlay(image, detection, pose, frame_state)
        station_path = os.path.join(live_dir, f"frame_{frame_id:06d}_station.png")
        overlay_path = os.path.join(live_dir, f"frame_{frame_id:06d}_overlay.png")
        card_path = os.path.join(live_dir, f"frame_{frame_id:06d}_card.png")
        imwrite_chinese(station_path, station_img)
        imwrite_chinese(overlay_path, overlay_img)
        card_img = _build_frame_card(station_img, overlay_img, frame_state)
        imwrite_chinese(card_path, card_img)
        return {
            "station_schematic_path": station_path.replace("\\", "/"),
            "overlay_image_path": overlay_path.replace("\\", "/"),
            "frame_card_path": card_path.replace("\\", "/"),
        }

    def process_record(
        self,
        record: TwinRecord,
        frame_id: int,
        timestamp: datetime | None = None,
        reset_fsm: bool = False,
        replay_manual_release: bool = False,
        write_visuals: bool = True,
    ) -> Dict[str, object]:
        start = time.perf_counter()
        detection, pose = self._detect_and_pose(record)
        quality_score = float(detection.get("quality_score", 0.0))
        base_decision, status, reason_code = final_decision(
            bool(detection.get("success", False)),
            quality_score,
            pose,
            self.policy,
        )
        fsm_result = self.fsm.step(
            base_decision,
            quality_score,
            float(self.policy["execute_threshold"]),
            reset=reset_fsm,
            replay_manual_release=replay_manual_release,
        )
        decision = str(fsm_result["effective_decision"])
        decision_reason = _decision_reason_message(base_decision, reason_code, self.policy)
        if decision != base_decision:
            decision_reason = f"{decision_reason} | FSM: {fsm_result['fsm_reason']}"

        pose_reference = self._pose_reference(record, pose)
        residual_before = float(calculate_position_error(pose_reference["dx_mm"], pose_reference["dy_mm"]))
        raw_command = build_virtual_command(pose, decision)
        plant_result = self.plant.apply(pose_reference, raw_command, execute=decision == "execute_compensation")
        residual_after = plant_result["residual_after_mm"]
        anomaly_type = record.anomaly_type if record.anomaly_type != "unknown" else ("none" if decision == "execute_compensation" else "unknown")

        if timestamp is None:
            timestamp = datetime.now()
        scores = detection.get("scores", {})
        frame_state = {
            "frame_id": frame_id,
            "stream_session_id": self.session_id,
            "source_type": record.source_type,
            "mode": record.mode,
            "subset": record.subset,
            "station_id": STATION_ID,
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
            "Q": quality_score,
            "dx_mm": float(pose.get("dx_mm", 0.0)),
            "dy_mm": float(pose.get("dy_mm", 0.0)),
            "dtheta_deg": float(pose.get("dtheta_deg", 0.0)),
            "decision_base": base_decision,
            "decision": decision,
            "status": status,
            "decision_reason": decision_reason,
            "decision_reason_code": reason_code,
            "fsm_state": fsm_result["fsm_state"],
            "fsm_reason": fsm_result["fsm_reason"],
            "recapture_count": int(fsm_result["recapture_count"]),
            "anomaly_count": int(fsm_result["anomaly_count"]),
            "residual_before_mm": residual_before,
            "residual_after_mm": residual_after,
            "compensation_executed": bool(decision == "execute_compensation"),
            "anomaly_type": anomaly_type,
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "quality_formula": QUALITY_FORMULA,
            "policy_source": str(self.policy.get("source", "baseline_policy")),
            "execute_threshold": float(self.policy["execute_threshold"]),
            "recapture_threshold": float(self.policy["recapture_threshold"]),
            "plant_mode": plant_result["plant_mode"],
            "command_raw": plant_result["command_raw"],
            "command_applied": plant_result["command_applied"],
            "actuator_delay": int(plant_result["actuator_delay"]),
            "saturation_triggered": bool(plant_result["saturation_triggered"]),
            "ground_truth_available": bool(record.dx_gt_mm is not None),
            "ground_truth_pose": pose_reference if record.dx_gt_mm is not None else None,
            "virtual_plant_after_pose": plant_result["after_pose"],
            "target_correction": plant_result["command_applied"],
            "rigid_residual_px": float(pose.get("rigid_residual_px", 0.0)),
            "mark_reprojection_error_px": float(pose.get("mark_reprojection_error_px", 0.0)),
        }
        frame_state["status_light"] = _light_name(frame_state)
        if write_visuals:
            frame_state.update(self._render_live_visuals(frame_state, detection, pose, frame_id))
        return frame_state


def _to_csv_row(frame_state: Dict[str, object]) -> Dict[str, object]:
    return {
        "frame_id": frame_state["frame_id"],
        "stream_session_id": frame_state["stream_session_id"],
        "source_type": frame_state["source_type"],
        "mode": frame_state["mode"],
        "subset": frame_state["subset"],
        "station_id": frame_state["station_id"],
        "timestamp": frame_state["timestamp"],
        "image_name": frame_state["image_name"],
        "image_path": frame_state["image_path"],
        "state_json_path": frame_state.get("state_json_path", ""),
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
        "decision_base": frame_state["decision_base"],
        "decision": frame_state["decision"],
        "decision_reason": frame_state["decision_reason"],
        "fsm_state": frame_state["fsm_state"],
        "fsm_reason": frame_state["fsm_reason"],
        "recapture_count": int(frame_state["recapture_count"]),
        "anomaly_count": int(frame_state["anomaly_count"]),
        "residual_before_mm": round(float(frame_state["residual_before_mm"]), 6),
        "residual_after_mm": "" if frame_state["residual_after_mm"] is None else round(float(frame_state["residual_after_mm"]), 6),
        "compensation_executed": int(bool(frame_state["compensation_executed"])),
        "anomaly_type": frame_state["anomaly_type"],
        "plant_mode": frame_state["plant_mode"],
        "command_raw": json.dumps(frame_state["command_raw"], ensure_ascii=False),
        "command_applied": json.dumps(frame_state["command_applied"], ensure_ascii=False),
        "actuator_delay": int(frame_state["actuator_delay"]),
        "saturation_triggered": int(bool(frame_state["saturation_triggered"])),
        "latency_ms": round(float(frame_state["latency_ms"]), 6),
    }


def write_frame_state_bundle(
    frame_state: Dict[str, object],
    output_dir: str,
    append_history: bool = True,
    write_state_file: bool = True,
) -> None:
    latest_path = os.path.join(output_dir, "frame_state.json")
    log_path = os.path.join(output_dir, "frame_log.csv")
    states_dir = os.path.join(output_dir, "states")
    os.makedirs(states_dir, exist_ok=True)
    state_json_path = os.path.join(
        states_dir,
        f"{frame_state['stream_session_id']}_frame_{int(frame_state['frame_id']):06d}.json",
    )
    frame_state["state_json_path"] = state_json_path.replace("\\", "/")

    if write_state_file:
        _write_json(latest_path, frame_state)
    _write_json(state_json_path, frame_state)
    if append_history:
        _append_csv(log_path, FRAME_LOG_FIELDS, _to_csv_row(frame_state))


def load_latest_frame_state(project_root: str | None = None) -> Dict[str, object] | None:
    root = project_root or PROJECT_ROOT
    latest_path = os.path.join(_digital_twin_dir(root), "frame_state.json")
    if not os.path.exists(latest_path):
        return None
    with open(latest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_frame_history(project_root: str | None = None, limit: int | None = None) -> List[Dict[str, str]]:
    root = project_root or PROJECT_ROOT
    log_path = os.path.join(_digital_twin_dir(root), "frame_log.csv")
    if not os.path.exists(log_path):
        return []
    rows = read_csv_rows(log_path)
    if limit is not None:
        rows = rows[-limit:]
    return rows


def build_offline_bundle(
    project_root: str | None = None,
    plant_mode: str = "ideal",
    regenerate: bool = False,
) -> Dict[str, object]:
    root = project_root or PROJECT_ROOT
    output_dir = _digital_twin_dir(root)
    bundle_path = os.path.join(output_dir, "frame_state_examples.json")
    if os.path.exists(bundle_path) and not regenerate:
        with open(os.path.join(output_dir, "frame_state.json"), "r", encoding="utf-8") as handle:
            latest = json.load(handle)
        with open(bundle_path, "r", encoding="utf-8") as handle:
            examples = json.load(handle)
        return {
            "current_frame": latest,
            "frames": examples.get("all_demo_modes", []),
            "baseline_vs_calibrated": _baseline_vs_calibrated_summary(root),
            "decision_quality_summary": _decision_quality_summary(root),
        }

    os.makedirs(output_dir, exist_ok=True)
    policy = load_policy(os.path.join(root, "data", "results"))
    engine = TwinRuntimeEngine(project_root=root, plant_mode=plant_mode, source_type="synthetic_demo", policy=policy)
    records = select_demo_records(root, policy, engine.template_path)
    start_time = datetime(2026, 5, 28, 14, 32, 1, 123000)
    frame_states = []
    log_path = os.path.join(output_dir, "frame_log.csv")
    if os.path.exists(log_path):
        os.remove(log_path)

    for idx, record in enumerate(records, start=1):
        frame_state = engine.process_record(
            record,
            frame_id=idx,
            timestamp=start_time + timedelta(milliseconds=175 * (idx - 1)),
            replay_manual_release=False,
            write_visuals=True,
        )
        write_frame_state_bundle(frame_state, output_dir=output_dir, append_history=True, write_state_file=True)
        frame_states.append(frame_state)

    examples = {
        "normal_compensation": next(item for item in frame_states if item["mode"] == "normal_compensation"),
        "low_quality_recapture": next(item for item in frame_states if item["mode"] == "low_quality_recapture"),
        "anomaly_alarm": next(item for item in frame_states if item["decision"].startswith("alarm")),
        "all_demo_modes": frame_states,
    }

    bundle = {
        "system_name": "SafeVisionTwin",
        "station_id": STATION_ID,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "policy": policy,
        "frames": frame_states,
        "current_frame": frame_states[0],
        "baseline_vs_calibrated": _baseline_vs_calibrated_summary(root),
        "decision_quality_summary": _decision_quality_summary(root),
    }

    _write_json(os.path.join(output_dir, "frame_state.json"), frame_states[0])
    _write_json(os.path.join(output_dir, "frame_state_examples.json"), examples)
    _write_json(os.path.join(output_dir, "twin_state_schema.json"), _state_schema())
    _render_report(root, frame_states, os.path.join(output_dir, "visual_twin_report.png"))
    return bundle
