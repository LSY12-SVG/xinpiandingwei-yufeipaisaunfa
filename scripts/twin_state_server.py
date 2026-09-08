"""
FastAPI state server for SafeVisionTwin.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import csv
import hmac
import json
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
ASSET_DIR = os.path.join(PROJECT_ROOT, "data", "assets")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "data", "results")
TWIN_WEB_DIST = os.path.join(PROJECT_ROOT, "twin_web", "dist")
ANALYSIS_SESSION_DIR = os.path.join(RESULTS_DIR, "analysis_sessions")
CALIBRATION_PATH = os.path.join(PROJECT_ROOT, "data", "config", "camera_calibration.json")
DEMO_CALIBRATION_PATH = os.path.join(PROJECT_ROOT, "data", "config", "camera_calibration.demo.json")
TWIN_COORDINATE_PATH = os.path.join(PROJECT_ROOT, "data", "config", "twin_coordinate_map.json")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from safevision_twin.runtime import load_frame_history, load_latest_frame_state
from safevision_twin.camera_stream import CameraStreamService
from safevision_twin.calibration import calibration_is_valid, fit_affine_calibration, pixel_delta_to_stage, validate_twin_coordinate_map
from safevision_twin.devices.camera import HikrobotGigECameraAdapter
from safevision_twin.devices import MotionCommand
from safevision_twin.devices.runtime import build_runtime
from safevision_twin.position_trigger import PositionTriggerCoordinator
from safevision_twin.twin_state import (
    load_latest_twin_state,
    load_twin_history,
    twin_topology,
    write_twin_state_schema,
)
from safevision_twin.vision_quality import evaluate_image_quality, quality_failure_message
from evaluate_real_wafer_photos import (
    clarity_metrics,
    compute_quality_and_decision,
    die_metrics,
    draw_overlay,
    find_die_contour,
    find_stage_ellipse,
    stage_metrics,
)


@asynccontextmanager
async def app_lifespan(_app: FastAPI):
    start_camera_stream()
    start_position_trigger()
    try:
        yield
    finally:
        stop_position_trigger()
        stop_camera_stream()


app = FastAPI(title="SafeVisionTwin State Server", version="1.0", lifespan=app_lifespan)
DEVICE_RUNTIME = build_runtime(PROJECT_ROOT)
CAMERA_STREAM: CameraStreamService | None = None
CAMERA_STREAM_ERROR = ""
POSITION_TRIGGER: PositionTriggerCoordinator | None = None
POSITION_TRIGGER_CONFIG_PATH = os.path.join(PROJECT_ROOT, "data", "config", "local_position_trigger.json")
os.makedirs(ANALYSIS_SESSION_DIR, exist_ok=True)
app.mount("/twin-src", StaticFiles(directory=SRC_DIR), name="twin-src")
app.mount("/twin-assets", StaticFiles(directory=ASSET_DIR), name="twin-assets")
app.mount("/twin-results", StaticFiles(directory=RESULTS_DIR), name="twin-results")
app.mount("/analysis-sessions", StaticFiles(directory=ANALYSIS_SESSION_DIR), name="analysis-sessions")
if os.path.exists(os.path.join(TWIN_WEB_DIST, "assets")):
    app.mount("/twin-web/assets", StaticFiles(directory=os.path.join(TWIN_WEB_DIST, "assets")), name="twin-web-assets")
    app.mount("/assets", StaticFiles(directory=os.path.join(TWIN_WEB_DIST, "assets")), name="twin-web-root-assets")


@app.get("/health")
def health():
    pose_dir = os.path.join(ASSET_DIR, "twin_models", "die_bonding", "poses")
    expected_models = [
        "step_01_pick_wafer.glb",
        "step_02_lift.glb",
        "step_03_photo_inspect.glb",
        "step_04_place_good.glb",
        "step_05_place_bad.glb",
    ]
    models_ready = all(os.path.exists(os.path.join(pose_dir, name)) for name in expected_models)
    frontend_ready = os.path.exists(os.path.join(TWIN_WEB_DIST, "index.html"))
    calibration_record = _read_calibration()
    calibration = _load_calibration()
    device = DEVICE_RUNTIME.snapshot()
    camera_stream = _camera_stream_status()
    return {
        "status": "ok" if models_ready and frontend_ready else "degraded",
        "algorithm": {"status": "READY", "version": "real-wafer-v4-stable-stage"},
        "models": {"status": "READY" if models_ready else "MISSING", "count": len(expected_models)},
        "frontend": {"status": "READY" if frontend_ready else "NOT_BUILT"},
        "calibration": {
            "status": (
                "DEMO_ASSUMED"
                if _is_assumed_calibration(calibration)
                else "VALID"
                if calibration
                else str(calibration_record.get("status", "MISSING"))
            ),
            "version": calibration.get("version") if calibration else calibration_record.get("version"),
            "execution_allowed": bool(calibration) and not _is_assumed_calibration(calibration),
            "path": (
                DEMO_CALIBRATION_PATH
                if _is_assumed_calibration(calibration)
                else CALIBRATION_PATH
            ).replace("\\", "/"),
        },
        "device": {
            "mode": device["mode"],
            "connected": device["connected"],
            "motion_status": device["motion_status"],
            "alarm_code": device["alarm_code"],
        },
        "camera_stream": camera_stream,
        "position_trigger": _position_trigger_status(),
    }


@app.get("/api/twin/health")
def api_twin_health():
    return health()


@app.get("/api/twin/calibration")
def api_get_calibration():
    calibration_record = _read_calibration()
    calibration = _load_calibration()
    status = (
        "DEMO_ASSUMED"
        if _is_assumed_calibration(calibration)
        else "VALID"
        if calibration
        else str(calibration_record.get("status", "MISSING"))
    )
    return {
        "status": status,
        "calibration": calibration or calibration_record or None,
        "execution_allowed": bool(calibration) and not _is_assumed_calibration(calibration),
    }


@app.post("/api/twin/calibration/pixel-scale")
async def api_save_pixel_scale(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        payload = await request.json()
        known_distance_mm = float(payload["known_distance_mm"])
        pixel_distance = float(payload["pixel_distance"])
        image_width = int(payload["image_width"])
        image_height = int(payload["image_height"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail=f"invalid_calibration_payload: {error}") from error
    if not 0.001 <= known_distance_mm <= 10000:
        raise HTTPException(status_code=400, detail="known_distance_out_of_range")
    if not 1 <= pixel_distance <= 100000:
        raise HTTPException(status_code=400, detail="pixel_distance_out_of_range")
    if not 64 <= image_width <= 20000 or not 64 <= image_height <= 20000:
        raise HTTPException(status_code=400, detail="calibration_resolution_out_of_range")
    calibration = {
        "status": "REFERENCE_ONLY",
        "version": f"pixel-scale-{time.strftime('%Y%m%d-%H%M%S')}",
        "camera_id": str(payload.get("camera_id", "camera_top"))[:80],
        "method": "known_distance_pixel_scale",
        "known_distance_mm": known_distance_mm,
        "pixel_distance": pixel_distance,
        "mm_per_px": known_distance_mm / pixel_distance,
        "image_width": image_width,
        "image_height": image_height,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_by": actor,
        "created_by_role": role,
    }
    _save_calibration(calibration)
    return {"status": "REFERENCE_ONLY", "calibration": calibration}


@app.post("/api/twin/calibration/affine")
async def api_save_affine_calibration(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        payload = await request.json()
        if len(payload["pixel_points"]) < 9:
            raise ValueError("production_affine_calibration_requires_at_least_nine_points")
        working_height_mm = float(payload["working_height_mm"])
        if not 0.1 <= working_height_mm <= 1000.0:
            raise ValueError("working_height_out_of_range")
        calibration = fit_affine_calibration(
            payload["pixel_points"],
            payload["stage_points_mm"],
            int(payload["image_width"]),
            int(payload["image_height"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail=f"invalid_affine_calibration_payload: {error}") from error
    if calibration["rms_error_mm"] > float(payload.get("max_rms_error_mm", 0.1)):
        raise HTTPException(status_code=400, detail="affine_calibration_rms_error_exceeded")
    if calibration["p95_error_mm"] > float(payload.get("max_p95_error_mm", 0.15)):
        raise HTTPException(status_code=400, detail="affine_calibration_p95_error_exceeded")
    if calibration["pixel_coverage_ratio"] < float(payload.get("min_pixel_coverage_ratio", 0.02)):
        raise HTTPException(status_code=400, detail="affine_calibration_view_coverage_insufficient")
    camera_config = DEVICE_RUNTIME.configuration.get("camera", {})
    camera_config = camera_config if isinstance(camera_config, dict) else {}
    camera_identity = camera_config.get("identity", {})
    camera_identity = camera_identity if isinstance(camera_identity, dict) else {}
    calibration["camera_id"] = str(payload.get("camera_id", "camera_top"))[:80]
    calibration["camera_model"] = str(payload.get("camera_model") or camera_config.get("model") or "")[:80]
    calibration["camera_serial"] = str(payload.get("camera_serial") or camera_identity.get("serial_number") or "")[:80]
    calibration["working_height_mm"] = working_height_mm
    calibration["rotation_sign"] = float(payload.get("rotation_sign", 1.0))
    if calibration["rotation_sign"] not in {-1.0, 1.0}:
        raise HTTPException(status_code=400, detail="rotation_sign_must_be_plus_or_minus_one")
    calibration["created_by"] = actor
    calibration["created_by_role"] = role
    _save_calibration(calibration)
    return {"status": "VALID", "calibration": calibration}


@app.post("/api/twin/calibration/model-map")
async def api_save_model_coordinate_map(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        payload = await request.json()
        mapping = validate_twin_coordinate_map(payload)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail=f"invalid_model_coordinate_map: {error}") from error
    mapping["version"] = str(payload.get("version") or f"model-map-{time.strftime('%Y%m%d-%H%M%S')}")[:80]
    mapping["validated_by"] = actor
    mapping["validated_by_role"] = role
    temporary = f"{TWIN_COORDINATE_PATH}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(mapping, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, TWIN_COORDINATE_PATH)
    DEVICE_RUNTIME.configuration["twin_coordinates"] = mapping
    return {"status": "VALID", "coordinate_map": mapping}


def _device_identity(request: Request, allowed_roles: set[str]) -> tuple[str, str]:
    configured = {
        "operator": os.getenv("SAFEVISION_OPERATOR_TOKEN", ""),
        "engineer": os.getenv("SAFEVISION_ENGINEER_TOKEN", ""),
        "admin": os.getenv("SAFEVISION_ADMIN_TOKEN", ""),
    }
    if not any(configured.values()):
        raise HTTPException(status_code=503, detail="device_write_tokens_not_configured")
    supplied = request.headers.get("X-Device-Token", "")
    actor = request.headers.get("X-Operator-Id", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{2,64}", actor):
        raise HTTPException(status_code=401, detail="valid_operator_id_required")
    role = next((name for name, token in configured.items() if token and hmac.compare_digest(token, supplied)), "")
    if not role:
        raise HTTPException(status_code=401, detail="invalid_device_token")
    if role not in allowed_roles:
        raise HTTPException(status_code=403, detail="role_not_permitted")
    return actor, role


@app.get("/")
def root_dashboard():
    index_path = os.path.join(TWIN_WEB_DIST, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"error": "twin_web_not_built"}, status_code=404)


@app.get("/state/latest")
def state_latest():
    payload = load_latest_frame_state(PROJECT_ROOT)
    if payload is None:
        return JSONResponse({"error": "state_not_found"}, status_code=404)
    return payload


@app.get("/state/history")
def state_history(limit: int = 200):
    return {"items": load_frame_history(PROJECT_ROOT, limit=limit)}


@app.get("/api/twin/latest")
def api_twin_latest():
    payload = CAMERA_STREAM.latest_twin_state() if CAMERA_STREAM is not None else None
    if payload is None:
        payload = load_latest_twin_state(PROJECT_ROOT)
    if payload is None:
        return JSONResponse({"error": "state_not_found"}, status_code=404)
    return _enrich_twin_state(copy.deepcopy(payload))


@app.get("/api/twin/history")
def api_twin_history(limit: int = 100):
    return {"items": load_twin_history(PROJECT_ROOT, limit=limit)}


@app.get("/api/twin/topology")
def api_twin_topology():
    return twin_topology()


@app.post("/api/twin/control/reset")
def api_twin_reset():
    output_dir = os.path.join(PROJECT_ROOT, "data", "results", "digital_twin")
    os.makedirs(output_dir, exist_ok=True)
    reset_flag = os.path.join(output_dir, "reset.flag")
    with open(reset_flag, "w", encoding="utf-8") as handle:
        handle.write("reset")
    return {"status": "reset_requested", "reset_flag": reset_flag.replace("\\", "/")}


@app.post("/api/twin/control/scenario/{scenario}")
def api_twin_scenario(scenario: str):
    allowed = {"normal_compensation", "low_quality_recapture", "loading_anomaly_alarm", "rotation_anomaly_alarm", "mark_damage_alarm"}
    if scenario not in allowed:
        return JSONResponse({"error": "unsupported_scenario", "allowed": sorted(allowed)}, status_code=400)
    output_dir = os.path.join(PROJECT_ROOT, "data", "results", "digital_twin")
    os.makedirs(output_dir, exist_ok=True)
    scenario_flag = os.path.join(output_dir, "scenario.flag")
    with open(scenario_flag, "w", encoding="utf-8") as handle:
        handle.write(scenario)
    return {"status": "scenario_requested", "scenario": scenario}


def _encode_analysis_preview(preview: np.ndarray) -> str:
    """Encode a compact real-image overlay without writing uploads to disk."""
    height, width = preview.shape[:2]
    scale = min(720.0 / max(width, 1), 420.0 / max(height, 1), 1.0)
    if scale < 1.0:
        preview = cv2.resize(preview, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        return ""
    return f"data:image/jpeg;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"


def _read_calibration() -> dict[str, object]:
    if not os.path.exists(CALIBRATION_PATH):
        return {}
    try:
        with open(CALIBRATION_PATH, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}


def _read_demo_calibration() -> dict[str, object]:
    if not os.path.exists(DEMO_CALIBRATION_PATH):
        return {}
    try:
        with open(DEMO_CALIBRATION_PATH, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}


def _is_assumed_calibration(calibration: dict[str, object]) -> bool:
    return bool(calibration.get("assumed")) or str(calibration.get("mode", "")).upper() == "DEMO_ASSUMED"


def _load_calibration() -> dict[str, object]:
    calibration = _read_calibration()
    if calibration_is_valid(calibration):
        return calibration
    allow_demo = os.getenv("SAFEVISION_ALLOW_ASSUMED_CALIBRATION", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not allow_demo:
        return {}
    demo_calibration = _read_demo_calibration()
    return demo_calibration if calibration_is_valid(demo_calibration) else {}


def _save_calibration(calibration: dict[str, object]) -> None:
    os.makedirs(os.path.dirname(CALIBRATION_PATH), exist_ok=True)
    temporary = f"{CALIBRATION_PATH}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(calibration, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, CALIBRATION_PATH)


def _measurement_scale(calibration: dict[str, object], image_width: int, image_height: int) -> tuple[float, str]:
    if not calibration:
        return 1.0, "px"
    reference_width = int(calibration["image_width"])
    reference_height = int(calibration["image_height"])
    current_ratio = image_width / max(image_height, 1)
    reference_ratio = reference_width / max(reference_height, 1)
    if abs(current_ratio - reference_ratio) > 0.02:
        return 1.0, "px"
    scale = float(calibration["mm_per_px"]) * reference_width / max(image_width, 1)
    return scale, "mm"


def _physical_to_model(position: dict[str, object], coordinate_map: dict[str, object]) -> dict[str, float] | None:
    if not position or not coordinate_map:
        return None
    physical_origin = coordinate_map.get("physical_origin", {})
    model_origin = coordinate_map.get("model_origin", {})
    vectors = coordinate_map.get("axis_vectors", {})
    scales = coordinate_map.get("model_units_per_physical_unit", {})
    result = np.array(
        [float(model_origin.get(axis, 0.0)) for axis in ("x", "y", "z")],
        dtype=np.float64,
    )
    for axis in ("x", "y", "z"):
        vector = np.asarray(vectors.get(axis, [0.0, 0.0, 0.0]), dtype=np.float64)
        delta = float(position.get(axis, physical_origin.get(axis, 0.0))) - float(physical_origin.get(axis, 0.0))
        result += vector * delta * float(scales.get(axis, 1.0))
    return {"x": float(result[0]), "y": float(result[1]), "z": float(result[2])}


def _enrich_twin_state(
    twin_state: dict[str, object],
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    """Attach fresh controller/IO feedback and frame-correlation evidence."""
    metadata = dict(metadata or {})
    try:
        snapshot = DEVICE_RUNTIME.snapshot()
    except Exception as error:
        snapshot = {
            "mode": "UNAVAILABLE",
            "connected": False,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "telemetry": {"source": "unavailable", "error": str(error)},
            "twin": {},
        }
    telemetry = copy.deepcopy(snapshot.get("telemetry", {}))
    captured_position = metadata.get("controller_position")
    if not isinstance(captured_position, dict) or not captured_position:
        captured_position = telemetry.get("actual", {}) if isinstance(telemetry, dict) else {}
    if isinstance(telemetry, dict):
        telemetry["position_at_capture"] = dict(captured_position or {})
        telemetry["process_stage"] = snapshot.get("twin", {}).get("process_stage")
        telemetry["motion_status"] = snapshot.get("motion_status", "UNKNOWN")
        telemetry["connected"] = bool(telemetry.get("connected", snapshot.get("connected")))
        telemetry["safety_ready"] = bool(snapshot.get("connected"))
        telemetry["mode"] = snapshot.get("mode", "DISABLED")
    twin_state["telemetry"] = telemetry

    coordinate_map = snapshot.get("twin", {}).get("coordinate_map", {})
    spatial = twin_state.setdefault("spatial", {})
    if isinstance(spatial, dict):
        spatial["coordinate_map"] = {
            "version": coordinate_map.get("version"),
            "status": coordinate_map.get("status", "MISSING"),
            "validated": bool(coordinate_map.get("validated", False)),
        }
        spatial["controller_model_position"] = _physical_to_model(dict(captured_position or {}), coordinate_map)

    capture_id = str(metadata.get("capture_id") or twin_state.get("source", {}).get("capture_id") or "")
    trigger_id = str(metadata.get("trigger_id") or twin_state.get("source", {}).get("trigger_id") or "")
    material_id = str(metadata.get("material_id") or twin_state.get("source", {}).get("material_id") or "")
    captured_at = metadata.get("captured_at") or twin_state.get("source", {}).get("captured_at")
    warnings: list[str] = []
    if not capture_id:
        warnings.append("CAPTURE_ID_MISSING")
    if not trigger_id or trigger_id.startswith("continuous:"):
        warnings.append("HARDWARE_TRIGGER_NOT_VERIFIED")
    existing_trace = twin_state.get("trace", {})
    existing_trace = existing_trace if isinstance(existing_trace, dict) else {}
    association_status = str(metadata.get("association_status") or existing_trace.get("association_status") or "UNASSIGNED")
    if association_status not in {"VERIFIED", "VERIFIED_SOFTWARE_TRIGGER"}:
        warnings.append("TRIGGER_FRAME_ASSOCIATION_UNVERIFIED")
    if not material_id or material_id == "UNASSIGNED":
        warnings.append("MATERIAL_ID_UNASSIGNED")
    if not captured_position:
        warnings.append("CAPTURE_POSITION_MISSING")
    age_ms = None
    try:
        age_ms = max(0.0, (time.time() - float(captured_at)) * 1000.0)
    except (TypeError, ValueError):
        warnings.append("CAPTURE_TIMESTAMP_INVALID")
    twin_state["trace"] = {
        "status": "VERIFIED" if not warnings else "DEGRADED",
        "frame_id": twin_state.get("frame_id"),
        "camera_frame_id": metadata.get("frame_id") or twin_state.get("source", {}).get("camera_frame_id"),
        "capture_id": capture_id or None,
        "trigger_id": trigger_id or None,
        "material_id": material_id or None,
        "captured_at": captured_at,
        "analyzed_at": time.time(),
        "age_ms": age_ms,
        "controller_position_at_capture": dict(captured_position or {}),
        "association_status": association_status,
        "context_armed_at": metadata.get("context_armed_at"),
        "context_age_ms": metadata.get("context_age_ms"),
        "expected_sequence": metadata.get("expected_sequence"),
        "association_source": metadata.get("association_source"),
        "telemetry_sample_at": metadata.get("telemetry_sample_at"),
        "trigger_observed_at": metadata.get("trigger_observed_at"),
        "trigger_axis": metadata.get("trigger_axis"),
        "trigger_target_position": metadata.get("trigger_target_position"),
        "trigger_position_error": metadata.get("trigger_position_error"),
        "warnings": warnings,
    }
    twin_state["flyshot"] = _position_trigger_status()
    return twin_state


def _session_path(session_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", session_id):
        raise ValueError("invalid_session_id")
    return os.path.join(ANALYSIS_SESSION_DIR, session_id)


def _load_analysis_session(session_id: str) -> dict[str, object]:
    session_file = os.path.join(_session_path(session_id), "result.json")
    if not os.path.exists(session_file):
        raise FileNotFoundError("analysis_session_not_found")
    with open(session_file, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_analysis_session(session: dict[str, object]) -> None:
    session_dir = _session_path(str(session["session_id"]))
    os.makedirs(session_dir, exist_ok=True)
    target = os.path.join(session_dir, "result.json")
    temporary = f"{target}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(session, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, target)


def _persist_analysis_artifacts(session_id: str, phase: str, image: np.ndarray, result: dict[str, object]) -> dict[str, str]:
    session_dir = _session_path(session_id)
    os.makedirs(session_dir, exist_ok=True)
    input_name = f"{phase}_input.jpg"
    overlay_name = f"{phase}_overlay.jpg"
    ok, encoded_input = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if ok:
        with open(os.path.join(session_dir, input_name), "wb") as handle:
            handle.write(encoded_input.tobytes())
    preview = str(result.get("preview", ""))
    if preview:
        with open(os.path.join(session_dir, overlay_name), "wb") as handle:
            handle.write(base64.b64decode(preview.split(",", 1)[-1]))
    return {
        "input": os.path.join(session_dir, input_name).replace("\\", "/"),
        "overlay": os.path.join(session_dir, overlay_name).replace("\\", "/"),
    }


def _result_for_storage(result: dict[str, object], artifacts: dict[str, str]) -> dict[str, object]:
    stored = dict(result)
    stored.pop("preview", None)
    stored["artifacts"] = artifacts
    return stored


def _scale_analysis_measurements(row: dict[str, object], scale: float) -> dict[str, object]:
    """Map measurements from the reduced analysis image back to source pixels."""
    if abs(scale - 1.0) < 1e-9:
        return row
    mapped = dict(row)
    linear_fields = (
        "die_center_x_px", "die_center_y_px", "die_center_offset_x_px", "die_center_offset_y_px",
        "die_center_offset_radius_px", "die_rect_long_px", "die_rect_short_px", "die_bbox_x_px",
        "die_bbox_y_px", "die_bbox_w_px", "die_bbox_h_px", "stage_center_x_px", "stage_center_y_px",
        "stage_center_offset_x_px", "stage_center_offset_y_px", "stage_center_offset_radius_px",
        "stage_major_px", "stage_minor_px", "die_to_stage_offset_x_px", "die_to_stage_offset_y_px",
        "die_to_stage_offset_radius_px",
    )
    area_fields = ("die_area_px", "stage_area_px")
    for field in linear_fields:
        if field in mapped:
            mapped[field] = float(mapped[field]) * scale
    for field in area_fields:
        if field in mapped:
            mapped[field] = float(mapped[field]) * scale * scale
    if "die_quad_points" in mapped:
        mapped["die_quad_points"] = [float(value) * scale for value in mapped["die_quad_points"]]
    return mapped


def _analyze_real_image(
    image: np.ndarray,
    image_name: str,
    calibration: dict[str, object],
    quality_settings: dict[str, object] | None = None,
) -> dict[str, object]:
    """CPU-bound real-photo analysis executed outside the ASGI event loop."""
    input_height, input_width = image.shape[:2]
    # Run all pixel-wide operations on one shared working image. Measurements
    # are scaled back to source coordinates below, so camera calibration keeps
    # using the original capture resolution.
    analysis_max_dimension = max(
        640,
        min(1536, int(os.getenv("SAFEVISION_ANALYSIS_MAX_DIMENSION", "1024"))),
    )
    reduction = min(1.0, analysis_max_dimension / max(input_width, input_height, 1))
    if reduction < 1.0:
        analysis_image = cv2.resize(
            image,
            (max(1, round(input_width * reduction)), max(1, round(input_height * reduction))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        analysis_image = image
    source_scale = 1.0 / reduction
    quality_max_dimension = max(
        512,
        min(1024, int(os.getenv("SAFEVISION_QUALITY_MAX_DIMENSION", "1024"))),
    )
    quality_reduction = min(1.0, quality_max_dimension / max(input_width, input_height, 1))
    if quality_reduction < reduction:
        quality_image = cv2.resize(
            image,
            (
                max(1, round(input_width * quality_reduction)),
                max(1, round(input_height * quality_reduction)),
            ),
            interpolation=cv2.INTER_AREA,
        )
    else:
        quality_image = analysis_image
    image_quality = evaluate_image_quality(quality_image, quality_settings)
    hard_quality_failures = [
        failure for failure in image_quality["failures"] if failure != "IMAGE_BLURRED"
    ]
    if not hard_quality_failures:
        die_contour, _die_mask = find_die_contour(analysis_image)
        stage_ellipse, stage_mask = find_stage_ellipse(analysis_image, die_contour)
    else:
        die_contour, stage_ellipse = None, None
        stage_mask = np.zeros(analysis_image.shape[:2], dtype=np.uint8)
    row: dict[str, object] = {"image_name": image_name}
    if die_contour is not None:
        row.update(die_metrics(die_contour, analysis_image.shape))
        row.update(clarity_metrics(analysis_image, die_contour))
        if (
            image_quality["failures"] == ["IMAGE_BLURRED"]
            and float(row.get("clarity_score", 0.0)) >= 0.45
        ):
            image_quality = dict(image_quality)
            image_quality["global_failures"] = list(image_quality["failures"])
            image_quality["failures"] = []
            image_quality["passed"] = True
            image_quality["target_clarity_score"] = float(row["clarity_score"])
            image_quality["sharpness_method"] = "target_boundary"
    if stage_ellipse is not None:
        row.update(stage_metrics(stage_ellipse, stage_mask, analysis_image.shape))

    detection_success = die_contour is not None and stage_ellipse is not None
    if detection_success:
        offset_x = float(row["die_center_x_px"]) - float(row["stage_center_x_px"])
        offset_y = float(row["die_center_y_px"]) - float(row["stage_center_y_px"])
        row["die_to_stage_offset_x_px"] = offset_x
        row["die_to_stage_offset_y_px"] = offset_y
        row["die_to_stage_offset_radius_px"] = float(np.hypot(offset_x, offset_y))
        row.update(compute_quality_and_decision(row))
    else:
        row.update(
            {
                "quality_score": 0.0,
                "geometry_score": 0.0,
                "area_score": 0.0,
                "stage_score": 0.0,
                "clarity_score": float(row.get("clarity_score", 0.0)),
                "decision": "alarm_no_compensation",
                "decision_reason": "image_quality_gate_failed" if not image_quality["passed"] else "real_target_detection_failed",
                "die_to_stage_offset_x_px": 0.0,
                "die_to_stage_offset_y_px": 0.0,
                "die_to_stage_offset_radius_px": 0.0,
                "die_angle_deg": 0.0,
            }
        )

    overlay = draw_overlay(analysis_image, die_contour, stage_ellipse, row, image_name)
    row = _scale_analysis_measurements(row, source_scale)
    action = str(row["decision"])
    dx_value, dy_value, linear_unit = pixel_delta_to_stage(
        float(row["die_to_stage_offset_x_px"]),
        float(row["die_to_stage_offset_y_px"]),
        calibration,
        input_width,
        input_height,
    )
    residual_before = float(np.hypot(dx_value, dy_value))
    if not image_quality["passed"]:
        action = "alarm_no_compensation"
        row["decision_reason"] = "image_quality_gate_failed"
    elif action == "execute_compensation" and linear_unit != "mm":
        action = "alarm_no_compensation"
        row["decision_reason"] = "calibration_required"
    level = "OK" if action == "execute_compensation" else "RETRY" if action == "slowdown_recapture" else "ALARM"
    reason_cn = {
        "quality passed": "真实图像质量与中心偏差满足阈值，允许补偿。",
        "quality below execute threshold": "真实图像质量未达到执行阈值，触发降速重拍。",
        "quality below recapture threshold": "真实图像质量过低，禁止补偿。",
        "die-to-stage offset exceeds safety boundary": "晶粒相对平台中心偏差超出安全边界。",
        "real_target_detection_failed": "未同时识别到晶粒轮廓与绿色平台，禁止补偿。",
        "image_quality_gate_failed": quality_failure_message(image_quality["failures"]),
        "calibration_required": "相机到平台坐标标定缺失或无效，禁止输出毫米补偿命令。",
    }.get(str(row["decision_reason"]), str(row["decision_reason"]))
    assumed_calibration = _is_assumed_calibration(calibration)
    if assumed_calibration and level == "OK":
        reason_cn = "检测通过；毫米结果使用演示标定，仅用于展示，禁止真实设备下发。"
    raw_angle = float(row.get("die_angle_deg", 0.0))
    angle_error = ((raw_angle + 45.0) % 90.0 - 45.0) * float(calibration.get("rotation_sign", 1.0))
    planned_command = {
        "dx": -dx_value,
        "dy": -dy_value,
        "dtheta_deg": -angle_error,
        "linear_unit": linear_unit,
    } if level == "OK" and linear_unit == "mm" else None
    twin_state = {
        "frame_id": f"upload:{image_name}",
        "timestamp": "手动上传分析",
        "process_stage": "POSE_SOLVING",
        "source": {
            "mode": "real_wafer",
            "type": "uploaded_real_photo",
            "image_name": image_name,
            "calibration": calibration if linear_unit == "mm" else None,
            "calibration_version": calibration.get("version") if linear_unit == "mm" else None,
            "calibration_mode": "DEMO_ASSUMED" if assumed_calibration else "MEASURED" if linear_unit == "mm" else "MISSING",
            "calibration_assumed": assumed_calibration,
        },
        "pose": {
            "dx": dx_value,
            "dy": dy_value,
            "dtheta_deg": angle_error,
            "residual_before": residual_before,
            "residual_after": None,
            "residual_improvement_percent": None,
            "linear_unit": linear_unit,
            "pixel_measurement": {
                "dx_px": float(row["die_to_stage_offset_x_px"]),
                "dy_px": float(row["die_to_stage_offset_y_px"]),
                "residual_px": float(row["die_to_stage_offset_radius_px"]),
            },
            "verification_status": "PENDING_SECOND_CAPTURE" if level == "OK" else "NOT_EXECUTED",
            "compensation_command": planned_command,
        },
        "spatial": {
            "image": {
                "actual": {"x": row.get("die_center_x_px"), "y": row.get("die_center_y_px"), "unit": "px"},
                "target": {"x": row.get("stage_center_x_px"), "y": row.get("stage_center_y_px"), "unit": "px"},
            },
            "platform": {
                "actual": {"x": dx_value, "y": dy_value, "theta": angle_error, "unit": linear_unit},
                "target": {"x": 0.0, "y": 0.0, "theta": 0.0, "unit": linear_unit},
                "compensated": {"x": 0.0, "y": 0.0, "theta": 0.0, "unit": linear_unit} if planned_command else None,
            },
        },
        "quality": {
            "q_score": float(row["quality_score"]),
            "template_score": float(row.get("area_score", 0.0)),
            "geometry_score": float(row.get("geometry_score", 0.0)),
            "clarity_score": float(row.get("clarity_score", 0.0)),
            "stage_score": float(row.get("stage_score", 0.0)),
            "relative_offset_ratio": float(row.get("relative_offset_ratio", 0.0)),
            "offset_ratio_limit": float(row.get("offset_ratio_limit", 0.35)),
            "image_gate": image_quality,
        },
        "decision": {"level": level, "action": action, "reason": reason_cn},
        "device": {
            "camera_status": "ANALYZED",
            "stage_status": "LOCKED" if level == "ALARM" else "AWAITING_AUTHORIZATION",
            "io_status": "VISION_ALARM" if level == "ALARM" else "VISION_READY",
            "material_status": "ON_STAGE",
        },
        "execution": {
            "state": "SIMULATION_ONLY" if planned_command and assumed_calibration else "PLANNED" if planned_command else "NOT_ALLOWED",
            "command_planned": planned_command,
            "command_sent": False,
            "command_accepted": False,
            "execution_allowed": bool(planned_command) and not assumed_calibration,
            "actual_position": None,
            "in_position": False,
            "verification_status": "PENDING" if planned_command else "NOT_EXECUTED",
        },
        "fsm": {"state": "ALARM_LOCKED" if level == "ALARM" else "RECAPTURE_REQUIRED" if level == "RETRY" else "NORMAL"},
        "events": [{"type": "IMAGE_ANALYZED", "timestamp": "上传", "message": f"{image_name}：{reason_cn}"}],
    }
    return {
        "twin_state": twin_state,
        "preview": _encode_analysis_preview(overlay),
        "feature_count": int(die_contour is not None) + int(stage_ellipse is not None),
        "detections": {
            "die_found": die_contour is not None,
            "stage_found": stage_ellipse is not None,
            "detector_version": "real-wafer-v4-stable-stage",
            "die_center_px": [row.get("die_center_x_px"), row.get("die_center_y_px")],
            "stage_center_px": [row.get("stage_center_x_px"), row.get("stage_center_y_px")],
        },
        "input_size": {"width": input_width, "height": input_height},
        "analysis_size": {"width": analysis_image.shape[1], "height": analysis_image.shape[0]},
    }


def _camera_stream_enabled() -> bool:
    value = os.getenv("SAFEVISION_CAMERA_STREAM_ENABLED", "auto").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    mvs_root = os.getenv("SAFEVISION_MVS_ROOT", r"D:\MVS")
    wrapper = os.path.join(mvs_root, "Development", "Samples", "Python", "MvImport", "MvCameraControl_class.py")
    runtime = os.getenv(
        "SAFEVISION_MVS_RUNTIME",
        r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64",
    )
    return os.path.exists(wrapper) and os.path.exists(os.path.join(runtime, "MvCameraControl.dll"))


def _position_trigger_configuration() -> dict[str, object]:
    try:
        with open(POSITION_TRIGGER_CONFIG_PATH, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        config = {}
    config = dict(config) if isinstance(config, dict) else {}
    env_fields = {
        "axis": "SAFEVISION_POSITION_TRIGGER_AXIS",
        "position": "SAFEVISION_POSITION_TRIGGER_POSITION",
        "direction": "SAFEVISION_POSITION_TRIGGER_DIRECTION",
        "hysteresis": "SAFEVISION_POSITION_TRIGGER_HYSTERESIS",
        "activation_window": "SAFEVISION_POSITION_TRIGGER_ACTIVATION_WINDOW",
        "rearm_distance": "SAFEVISION_POSITION_TRIGGER_REARM_DISTANCE",
        "lead_time_ms": "SAFEVISION_POSITION_TRIGGER_LEAD_TIME_MS",
        "minimum_speed": "SAFEVISION_POSITION_TRIGGER_MINIMUM_SPEED",
        "maximum_telemetry_age_ms": "SAFEVISION_POSITION_TRIGGER_MAX_TELEMETRY_AGE_MS",
        "poll_interval_ms": "SAFEVISION_POSITION_TRIGGER_POLL_INTERVAL_MS",
        "cooldown_ms": "SAFEVISION_POSITION_TRIGGER_COOLDOWN_MS",
        "material_prefix": "SAFEVISION_POSITION_TRIGGER_MATERIAL_PREFIX",
    }
    for key, env_name in env_fields.items():
        if os.getenv(env_name, "").strip():
            config[key] = os.getenv(env_name)
    if os.getenv("SAFEVISION_POSITION_TRIGGER_ENABLED", "").strip():
        config["enabled"] = os.getenv("SAFEVISION_POSITION_TRIGGER_ENABLED", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    if os.getenv("SAFEVISION_POSITION_TRIGGER_AUTO_ARM", "").strip():
        config["auto_arm"] = os.getenv("SAFEVISION_POSITION_TRIGGER_AUTO_ARM", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    return config


def _issue_local_software_trigger(
    trigger_id: str,
    material_id: str,
    telemetry_sample: dict[str, object],
) -> dict[str, object]:
    if CAMERA_STREAM is None:
        raise RuntimeError("camera_stream_unavailable")
    return CAMERA_STREAM.issue_software_trigger(
        trigger_id=trigger_id,
        material_id=material_id,
        controller_position=dict(telemetry_sample.get("controller_position", {})),
        trigger_metadata=telemetry_sample,
    )


def _build_position_trigger() -> PositionTriggerCoordinator:
    return PositionTriggerCoordinator(
        telemetry_provider=DEVICE_RUNTIME.snapshot,
        trigger_callback=_issue_local_software_trigger,
        configuration=_position_trigger_configuration(),
    )


def start_position_trigger() -> None:
    global POSITION_TRIGGER
    if POSITION_TRIGGER is None:
        POSITION_TRIGGER = _build_position_trigger()
    POSITION_TRIGGER.start()


def stop_position_trigger() -> None:
    if POSITION_TRIGGER is not None:
        POSITION_TRIGGER.stop()


def _position_trigger_status() -> dict[str, object]:
    if POSITION_TRIGGER is None:
        return {
            "running": False,
            "state": "NOT_STARTED",
            "armed": False,
            "configuration": _position_trigger_configuration(),
            "ready": False,
        }
    status = POSITION_TRIGGER.status()
    camera = _camera_stream_status()
    telemetry = DEVICE_RUNTIME.snapshot().get("telemetry", {})
    telemetry = telemetry if isinstance(telemetry, dict) else {}
    camera_mode = str(camera.get("camera_mode") or "").upper()
    config = status.get("configuration", {})
    config = config if isinstance(config, dict) else {}
    actual = telemetry.get("actual", {})
    actual = actual if isinstance(actual, dict) else {}
    status["interlocks"] = {
        "camera_stream_running": bool(camera.get("running")),
        "camera_connected": bool(camera.get("connected")),
        "camera_software_trigger": camera_mode in {"SOFTWARE", "SOFTWARE_TRIGGER"},
        "telemetry_connected": bool(telemetry.get("connected")),
        "telemetry_fresh": bool(telemetry.get("fresh")),
        "trigger_axis_available": str(config.get("axis", "")).lower() in actual,
    }
    status["ready"] = bool(config.get("enabled")) and all(status["interlocks"].values())
    trigger = status.get("last_trigger")
    trigger = trigger if isinstance(trigger, dict) else {}
    response = trigger.get("response")
    response = response if isinstance(response, dict) else {}
    context = response.get("capture_context")
    context = context if isinstance(context, dict) else {}
    expected_sequence = int(context.get("expected_sequence") or 0)
    frame_sequence = int(camera.get("frame_sequence") or 0)
    result_sequence = int(camera.get("result_sequence") or 0)
    coordinator_state = str(status.get("state") or "")
    if coordinator_state == "TRIGGER_ERROR":
        pipeline_state = "ERROR"
    elif coordinator_state == "WAITING_TELEMETRY":
        pipeline_state = "WAITING_TELEMETRY"
    elif coordinator_state in {"WAITING_POSITION", "COOLDOWN"}:
        pipeline_state = coordinator_state
    elif expected_sequence and result_sequence >= expected_sequence:
        pipeline_state = "ANALYSIS_COMPLETE"
    elif expected_sequence and frame_sequence >= expected_sequence:
        pipeline_state = "ANALYZING"
    elif expected_sequence and coordinator_state in {"TRIGGERED", "POSITION_LATCHED"}:
        pipeline_state = "WAITING_FRAME"
    elif coordinator_state == "POSITION_LATCHED":
        pipeline_state = coordinator_state
    else:
        pipeline_state = "DISABLED" if not config.get("enabled") else "IDLE"
    status["pipeline"] = {
        "state": pipeline_state,
        "expected_sequence": expected_sequence or None,
        "frame_sequence": frame_sequence,
        "result_sequence": result_sequence,
        "trigger_id": trigger.get("trigger_id"),
        "material_id": trigger.get("material_id"),
        "result_ready": bool(expected_sequence and result_sequence >= expected_sequence),
    }
    return status


def _process_camera_frame(image: np.ndarray, metadata: dict[str, object]) -> dict[str, object]:
    sequence = int(metadata.get("sequence", metadata.get("frame_id", 0)))
    camera_config = DEVICE_RUNTIME.configuration.get("camera", {})
    quality_settings = camera_config.get("quality_gate", {}) if isinstance(camera_config, dict) else {}
    result = _analyze_real_image(image, f"mvs_{sequence:08d}.jpg", _load_calibration(), quality_settings)
    preview = str(result.get("preview", ""))
    if not preview:
        raise RuntimeError("camera_analysis_preview_missing")
    twin_state = result["twin_state"]
    twin_state.update(
        {
            "frame_id": f"camera:{sequence}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "process_stage": "DECISION",
        }
    )
    twin_state["source"].update(
        {
            "mode": "hikrobot_live",
            "type": "mvs_camera_stream",
            "camera_frame_id": metadata.get("frame_id"),
            "capture_id": metadata.get("capture_id"),
            "trigger_id": metadata.get("trigger_id"),
            "material_id": metadata.get("material_id"),
            "captured_at": metadata.get("captured_at"),
        }
    )
    twin_state["device"]["camera_status"] = "STREAMING"
    twin_state["events"] = [
        {
            "type": "LIVE_IMAGE_ANALYZED",
            "timestamp": twin_state["timestamp"],
            "message": f"实时帧 {sequence}：{twin_state['decision']['reason']}",
        }
    ]
    _enrich_twin_state(twin_state, metadata)
    return {
        "result_jpeg": base64.b64decode(preview.split(",", 1)[-1]),
        "twin_state": twin_state,
    }


def _build_camera_stream() -> CameraStreamService:
    camera = DEVICE_RUNTIME.camera if isinstance(DEVICE_RUNTIME.camera, HikrobotGigECameraAdapter) else HikrobotGigECameraAdapter()
    settings = DEVICE_RUNTIME.configuration.get("camera", {})
    return CameraStreamService(
        camera=camera,
        processor=_process_camera_frame,
        output_dir=os.path.join(RESULTS_DIR, "camera_live"),
        camera_settings=settings if isinstance(settings, dict) else {},
        capture_fps_limit=float(os.getenv("SAFEVISION_CAMERA_STREAM_FPS", "8")),
        reconnect_seconds=float(os.getenv("SAFEVISION_CAMERA_RECONNECT_SECONDS", "3")),
        archive_ng=os.getenv("SAFEVISION_CAMERA_ARCHIVE_NG", "1").strip().lower() in {"1", "true", "yes", "on"},
        ng_archive_interval_s=float(os.getenv("SAFEVISION_CAMERA_NG_ARCHIVE_INTERVAL_SECONDS", "5")),
        capture_context_ttl_s=float(os.getenv("SAFEVISION_CAPTURE_CONTEXT_TTL_SECONDS", "2")),
    )


def _camera_stream_status() -> dict[str, object]:
    if CAMERA_STREAM is not None:
        return CAMERA_STREAM.status()
    return {
        "enabled": _camera_stream_enabled(),
        "running": False,
        "connected": False,
        "status": "STARTUP_ERROR" if CAMERA_STREAM_ERROR else "DISABLED",
        "last_error": CAMERA_STREAM_ERROR,
        "frame_sequence": 0,
        "result_sequence": 0,
        "capture_fps": 0.0,
        "processing_fps": 0.0,
        "serial_number": None,
    }


def start_camera_stream(force: bool = False) -> None:
    global CAMERA_STREAM, CAMERA_STREAM_ERROR
    if not force and not _camera_stream_enabled():
        return
    try:
        if CAMERA_STREAM is None:
            CAMERA_STREAM = _build_camera_stream()
        CAMERA_STREAM.start()
        CAMERA_STREAM_ERROR = ""
    except Exception as error:
        CAMERA_STREAM = None
        CAMERA_STREAM_ERROR = str(error)


def stop_camera_stream() -> None:
    if CAMERA_STREAM is not None:
        CAMERA_STREAM.stop()


@app.get("/api/camera/status")
def api_camera_status():
    return _camera_stream_status()


@app.post("/api/camera/control/start")
def api_camera_start(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    start_camera_stream(force=True)
    status = _camera_stream_status()
    DEVICE_RUNTIME.audit.append(actor, role, "CAMERA_STREAM_START", "SUCCESS" if status.get("running") else "FAILED", status)
    if not status.get("running"):
        raise HTTPException(status_code=409, detail=status.get("last_error") or "camera_stream_start_failed")
    return status


@app.post("/api/camera/control/stop")
def api_camera_stop(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    stop_camera_stream()
    status = _camera_stream_status()
    DEVICE_RUNTIME.audit.append(actor, role, "CAMERA_STREAM_STOP", "SUCCESS", status)
    return status


def _camera_jpeg_response(kind: str):
    if CAMERA_STREAM is None:
        return JSONResponse({"error": "camera_stream_unavailable", "status": _camera_stream_status()}, status_code=503)
    payload, sequence = CAMERA_STREAM.raw_jpeg() if kind == "latest" else CAMERA_STREAM.result_jpeg()
    if payload is None:
        return JSONResponse({"error": f"camera_{kind}_frame_not_ready", "status": CAMERA_STREAM.status()}, status_code=503)
    return Response(
        content=payload,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Frame-Sequence": str(sequence),
        },
    )


@app.get("/api/camera/latest.jpg")
def api_camera_latest_image():
    return _camera_jpeg_response("latest")


@app.get("/api/camera/result.jpg")
def api_camera_result_image():
    return _camera_jpeg_response("result")


@app.post("/api/camera/capture-context")
async def api_camera_capture_context(request: Request):
    _device_identity(request, {"engineer", "admin"})
    if CAMERA_STREAM is None:
        raise HTTPException(status_code=503, detail="camera_stream_unavailable")
    try:
        payload = await request.json()
        trigger_id = str(payload["trigger_id"]).strip()
        material_id = str(payload["material_id"]).strip()
        controller_position = payload.get("controller_position", {})
        if not trigger_id or not material_id or not isinstance(controller_position, dict):
            raise ValueError("capture_context_fields_invalid")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail=f"invalid_capture_context: {error}") from error
    try:
        context = CAMERA_STREAM.set_capture_context(trigger_id, material_id, controller_position)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"status": "ARMED_FOR_NEXT_FRAME", **context}


@app.get("/api/flyshot/status")
def api_flyshot_status():
    return _position_trigger_status()


@app.post("/api/flyshot/configure")
async def api_flyshot_configure(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    if POSITION_TRIGGER is None:
        start_position_trigger()
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("position_trigger_configuration_must_be_object")
        current = POSITION_TRIGGER.status().get("configuration", {})
        configuration = {**dict(current), **payload}
        status = POSITION_TRIGGER.configure(configuration)
    except (TypeError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    DEVICE_RUNTIME.audit.append(actor, role, "LOCAL_POSITION_TRIGGER_CONFIGURE", "SUCCESS", configuration)
    return _position_trigger_status()


@app.post("/api/flyshot/arm")
async def api_flyshot_arm(request: Request):
    actor, role = _device_identity(request, {"operator", "engineer", "admin"})
    if POSITION_TRIGGER is None:
        start_position_trigger()
    camera = _camera_stream_status()
    if not camera.get("running") or not camera.get("connected"):
        raise HTTPException(status_code=503, detail="camera_stream_not_connected")
    if str(camera.get("camera_mode") or "").upper() not in {"SOFTWARE", "SOFTWARE_TRIGGER"}:
        raise HTTPException(status_code=409, detail="camera_must_use_software_trigger_mode")
    try:
        payload = await request.json()
        material_id = str(payload["material_id"]).strip()
        trigger_id = str(payload.get("trigger_id") or f"local:{time.time_ns()}").strip()
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", material_id):
            raise ValueError("invalid_material_id")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", trigger_id):
            raise ValueError("invalid_trigger_id")
        status = POSITION_TRIGGER.arm(material_id, trigger_id)
    except (KeyError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    DEVICE_RUNTIME.audit.append(
        actor,
        role,
        "LOCAL_POSITION_TRIGGER_ARM",
        "SUCCESS",
        {"material_id": material_id, "trigger_id": trigger_id},
    )
    return status


@app.post("/api/flyshot/disarm")
async def api_flyshot_disarm(request: Request):
    actor, role = _device_identity(request, {"operator", "engineer", "admin"})
    if POSITION_TRIGGER is None:
        start_position_trigger()
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        payload = {}
    reason = str(payload.get("reason", "manual"))[:128]
    status = POSITION_TRIGGER.disarm(reason)
    DEVICE_RUNTIME.audit.append(actor, role, "LOCAL_POSITION_TRIGGER_DISARM", "SUCCESS", {"reason": reason})
    return status


@app.post("/api/twin/analyze-image")
async def api_twin_analyze_image(request: Request):
    """Decode an upload and run real-photo analysis without blocking other API calls."""
    try:
        payload = await request.json()
        image_data = str(payload.get("image_data", ""))
        image_name = str(payload.get("image_name", "uploaded_image"))
        phase = str(payload.get("phase", "initial"))
        session_id = str(payload.get("session_id", ""))
        encoded = image_data.split(",", 1)[-1]
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail=f"invalid_image_payload: {error}") from error
    # Native 2448x2048 MVS colour BMP captures are about 15 MB. Keep a
    # bounded upload size while allowing the camera's lossless source format.
    if not raw or len(raw) > 24 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="image_payload_too_large_or_empty")
    if phase not in {"initial", "verification"}:
        raise HTTPException(status_code=400, detail="unsupported_analysis_phase")

    session = None
    if phase == "verification":
        try:
            session = _load_analysis_session(session_id)
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        if session.get("status") != "AWAITING_VERIFICATION":
            raise HTTPException(status_code=409, detail="session_not_awaiting_verification")
    else:
        session_id = uuid.uuid4().hex[:12]

    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="unsupported_image_format")
    if image.shape[0] * image.shape[1] > 24_000_000:
        raise HTTPException(status_code=400, detail="decoded_image_pixel_limit_exceeded")

    calibration = _load_calibration()
    if phase == "verification":
        pinned_calibration = session.get("initial", {}).get("twin_state", {}).get("source", {}).get("calibration")
        calibration = pinned_calibration if isinstance(pinned_calibration, dict) else {}
    started = time.perf_counter()
    result = await run_in_threadpool(_analyze_real_image, image, image_name, calibration)
    processing_time_ms = (time.perf_counter() - started) * 1000.0
    result["processing_time_ms"] = processing_time_ms
    result["twin_state"]["latency_ms"] = processing_time_ms
    artifacts = _persist_analysis_artifacts(session_id, phase, image, result)

    if phase == "initial":
        ready = result["twin_state"]["decision"]["level"] == "OK"
        session = {
            "session_id": session_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "READY_FOR_COMPENSATION" if ready else "INITIAL_ANALYSIS_COMPLETE",
            "initial": _result_for_storage(result, artifacts),
            "verification": None,
        }
    else:
        initial_state = session["initial"]["twin_state"]
        initial_residual = float(initial_state["pose"]["residual_before"])
        verification_residual = float(result["twin_state"]["pose"]["residual_before"])
        improvement = None
        if initial_residual > 1e-9:
            improvement = (initial_residual - verification_residual) / initial_residual * 100.0
        second_level = result["twin_state"]["decision"]["level"]
        verified = second_level == "OK" and verification_residual <= initial_residual
        final_level = "OK" if verified else "ALARM" if second_level == "ALARM" else "RETRY"
        final_reason = (
            "二次拍照复检通过，补偿后残差已确认。"
            if verified
            else "二次拍照残差未满足复检要求，禁止放行。"
        )
        result["twin_state"]["pose"].update(
            {
                "residual_before": initial_residual,
                "residual_after": verification_residual,
                "residual_improvement_percent": improvement,
                "verification_status": "VERIFIED" if verified else "VERIFICATION_FAILED",
                "compensation_command": None,
            }
        )
        result["twin_state"]["decision"].update(
            {"level": final_level, "action": "verification_passed" if verified else "verification_failed", "reason": final_reason}
        )
        result["twin_state"]["process_stage"] = "MATERIAL_PASSED" if verified else "ALARM_LOCKED" if final_level == "ALARM" else "RECAPTURE_REQUIRED"
        result["twin_state"]["fsm"]["state"] = "NORMAL" if verified else "ALARM_LOCKED" if final_level == "ALARM" else "RECAPTURE_REQUIRED"
        result["twin_state"]["device"].update(
            {
                "stage_status": "READY" if verified else "LOCKED" if final_level == "ALARM" else "HOLDING",
                "io_status": final_level,
                "material_status": "PASSED" if verified else "NG_LOCKED" if final_level == "ALARM" else "ON_STAGE",
            }
        )
        result["twin_state"]["events"] = [{"type": "VERIFICATION_COMPLETE", "timestamp": "复检", "message": final_reason}]
        session["verification"] = _result_for_storage(result, artifacts)
        session["status"] = "VERIFIED_PASS" if verified else "VERIFIED_FAIL"

    _write_analysis_session(session)
    result["session_id"] = session_id
    result["session_status"] = session["status"]
    return result


@app.post("/api/twin/session/{session_id}/confirm-compensation")
def api_confirm_compensation(session_id: str):
    if DEVICE_RUNTIME.mode == "REAL":
        raise HTTPException(status_code=409, detail="real_device_requires_authorized_execute_endpoint")
    try:
        session = _load_analysis_session(session_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if session.get("status") != "READY_FOR_COMPENSATION":
        raise HTTPException(status_code=409, detail="compensation_not_ready")
    session["status"] = "AWAITING_VERIFICATION"
    session["compensation_confirmed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write_analysis_session(session)
    return {"session_id": session_id, "status": session["status"]}


@app.get("/api/twin/sessions")
def api_analysis_sessions(limit: int = 30):
    limit = max(1, min(limit, 100))
    directories = [
        entry for entry in os.scandir(ANALYSIS_SESSION_DIR)
        if entry.is_dir() and re.fullmatch(r"[a-f0-9]{12}", entry.name)
    ]
    directories.sort(key=lambda entry: entry.stat().st_mtime, reverse=True)
    items = []
    for entry in directories[:limit]:
        try:
            session = _load_analysis_session(entry.name)
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            continue
        initial = session.get("initial") or {}
        verification = session.get("verification") or {}
        initial_state = initial.get("twin_state") or {}
        verification_state = verification.get("twin_state") or {}
        final_state = verification_state or initial_state
        final_level = final_state.get("decision", {}).get("level")
        capture_position = final_state.get("trace", {}).get("controller_position_at_capture") or {}
        actual_position = final_state.get("execution", {}).get("actual_position") or final_state.get("telemetry", {}).get("actual") or {}
        trajectory = [point for point in (capture_position, actual_position) if isinstance(point, dict) and point]
        items.append(
            {
                "session_id": entry.name,
                "created_at": session.get("created_at"),
                "status": session.get("status"),
                "initial_level": initial_state.get("decision", {}).get("level"),
                "final_level": verification_state.get("decision", {}).get("level"),
                "initial_image": initial_state.get("source", {}).get("image_name"),
                "initial_preview": f"/analysis-sessions/{entry.name}/initial_overlay.jpg",
                "verification_preview": f"/analysis-sessions/{entry.name}/verification_overlay.jpg" if verification else None,
                "initial_raw": f"/analysis-sessions/{entry.name}/initial_input.jpg",
                "verification_raw": f"/analysis-sessions/{entry.name}/verification_input.jpg" if verification else None,
                "material_id": final_state.get("trace", {}).get("material_id") or entry.name,
                "trigger_id": final_state.get("trace", {}).get("trigger_id"),
                "trace_status": final_state.get("trace", {}).get("status", "HISTORICAL"),
                "final_destination": (
                    "良品区" if verification and final_level == "OK"
                    else "次品区" if final_level in {"RETRY", "ALARM"}
                    else "待复检" if session.get("status") in {"READY_FOR_COMPENSATION", "AWAITING_VERIFICATION"}
                    else "待判定"
                ),
                "trajectory": trajectory,
                "pose": final_state.get("pose", {}),
                "decision_reason": final_state.get("decision", {}).get("reason"),
            }
        )
    return {"items": items}


@app.get("/api/twin/session/{session_id}")
def api_analysis_session(session_id: str):
    try:
        return _load_analysis_session(session_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/api/device/status")
def api_device_status(request: Request):
    actor = request.headers.get("X-Operator-Id", "")
    return DEVICE_RUNTIME.snapshot(actor=actor)


@app.get("/api/device/preflight")
def api_device_preflight():
    snapshot = DEVICE_RUNTIME.snapshot()
    telemetry = snapshot.get("telemetry", {})
    telemetry = telemetry if isinstance(telemetry, dict) else {}
    read_only_janus = telemetry.get("source") == "janus_readonly" and bool(telemetry.get("read_only"))
    if read_only_janus:
        janus_config = DEVICE_RUNTIME.configuration.get("janus_telemetry", {})
        janus_config = janus_config if isinstance(janus_config, dict) else {}
        model_mapping = janus_config.get("model_state_mapping", {})
        model_mapping = model_mapping if isinstance(model_mapping, dict) else {}
        process_node = telemetry.get("metadata", {}).get("process_node", {})
        process_node = process_node if isinstance(process_node, dict) else {}
        missing_fields = list(telemetry.get("missing_fields", []))
        checks = [
            {"id": "device_mode", "status": "PASS" if DEVICE_RUNTIME.mode == "REAL" else "BLOCKED", "detail": DEVICE_RUNTIME.mode},
            {"id": "motion_adapter", "status": "PASS", "detail": os.getenv("SAFEVISION_MOTION_ADAPTER", "adapters.janus_readonly:JanusReadOnlyMotionAdapter")},
            {"id": "read_only_guard", "status": "PASS", "detail": "all_motion_and_io_writes_rejected"},
            {"id": "janus_device_id", "status": "PASS" if telemetry.get("device_id") else "BLOCKED", "detail": telemetry.get("device_id") or "missing"},
            {"id": "janus_topic", "status": "PASS" if telemetry.get("topic") else "BLOCKED", "detail": telemetry.get("topic") or "missing"},
            {"id": "janus_websocket", "status": "PASS" if telemetry.get("connected") else "BLOCKED", "detail": telemetry.get("metadata", {}).get("last_error") or snapshot.get("motion_status")},
            {"id": "telemetry_fresh", "status": "PASS" if telemetry.get("fresh") else "BLOCKED", "detail": telemetry.get("data_age_ms")},
            {"id": "continuous_axis_feedback", "status": "PASS" if telemetry.get("complete") else "BLOCKED", "detail": missing_fields or "complete"},
            {
                "id": "discrete_model_state",
                "status": "PASS" if model_mapping.get("validated") and process_node.get("mapped") else "BLOCKED",
                "detail": process_node if process_node.get("source_field") else model_mapping.get("note", "process_node_field_required"),
            },
        ]
        passed = {item["id"] for item in checks if item["status"] == "PASS"}
        read_only_required = {
            "device_mode",
            "motion_adapter",
            "read_only_guard",
            "janus_device_id",
            "janus_topic",
            "janus_websocket",
            "telemetry_fresh",
            "continuous_axis_feedback",
        }
        stages = {
            "read_only": {"ready": read_only_required.issubset(passed)},
            "motion": {"ready": False},
            "fly_capture": {"ready": False},
            "closed_loop": {"ready": False},
        }
        return {
            "status": "READY_FOR_READ_ONLY_TWIN" if stages["read_only"]["ready"] else "JANUS_TELEMETRY_COMMISSIONING_REQUIRED",
            "checks": checks,
            "stages": stages,
        }
    axes_config = DEVICE_RUNTIME.configuration.get("axes", {})
    axes_config = axes_config if isinstance(axes_config, dict) else {}
    configured_axes = axes_config.get("axes", {})
    configured_axes = configured_axes if isinstance(configured_axes, dict) else {}
    io_config = DEVICE_RUNTIME.configuration.get("io", {})
    io_config = io_config if isinstance(io_config, dict) else {}
    mapped_inputs = {
        str(item.get("name"))
        for item in dict(io_config.get("inputs", {})).values()
        if isinstance(item, dict) and item.get("name")
    }
    mapped_inputs.update({"plc_connected", "servo_ready", "x_limit_ok", "y1_limit_ok", "y2_limit_ok", "z_limit_ok", "theta_limit_ok"})
    required_inputs = set(snapshot.get("safety", {}).get("required_inputs", []))
    missing_input_mappings = sorted(required_inputs - mapped_inputs)
    camera_status = _camera_stream_status()
    calibration = _read_calibration()
    coordinate_map = DEVICE_RUNTIME.configuration.get("twin_coordinates", {})
    coordinate_map = coordinate_map if isinstance(coordinate_map, dict) else {}
    safety_inputs = snapshot.get("io_inputs", {})
    open_interlocks = [name for name in required_inputs if not bool(safety_inputs.get(name, False))]
    expected_axes = {"X", "Y1", "Y2", "Z", "THETA"}
    homed = {str(key).upper(): bool(value) for key, value in dict(snapshot.get("homed", {})).items()}
    all_axes_homed = expected_axes.issubset(homed) and all(homed[axis] for axis in expected_axes)
    axis_parameters_confirmed = os.getenv("SAFEVISION_AXIS_PARAMETERS_CONFIRMED", "").lower() in {"1", "true", "yes", "on"}
    home_sequence_confirmed = os.getenv("SAFEVISION_HOME_SEQUENCE_CONFIRMED", "").lower() in {"1", "true", "yes", "on"}
    checks = [
        {"id": "device_mode", "status": "PASS" if DEVICE_RUNTIME.mode == "REAL" else "BLOCKED", "detail": DEVICE_RUNTIME.mode},
        {"id": "motion_adapter", "status": "PASS" if os.getenv("SAFEVISION_MOTION_ADAPTER") else "BLOCKED", "detail": os.getenv("SAFEVISION_MOTION_ADAPTER", "not_configured")},
        {"id": "plc_adapter", "status": "PASS" if os.getenv("SAFEVISION_PLC_ADAPTER") else "BLOCKED", "detail": os.getenv("SAFEVISION_PLC_ADAPTER", "not_configured")},
        {"id": "gnc_sdk_bridge", "status": "PASS" if os.getenv("SAFEVISION_GNC_BRIDGE") else "BLOCKED", "detail": os.getenv("SAFEVISION_GNC_BRIDGE", "vendor_binding_required")},
        {"id": "axis_mapping", "status": "PASS" if set(configured_axes) == expected_axes else "FAIL", "detail": sorted(configured_axes)},
        {"id": "axis_parameters", "status": "PASS" if axis_parameters_confirmed else "BLOCKED", "detail": "electronic_gear_soft_limits_confirmed" if axis_parameters_confirmed else "electronic_gear_and_soft_limit_confirmation_required"},
        {"id": "home_sequence", "status": "PASS" if home_sequence_confirmed else "BLOCKED", "detail": os.getenv("SAFEVISION_HOME_SEQUENCE", "commissioning_required")},
        {"id": "axes_homed", "status": "PASS" if all_axes_homed else "BLOCKED", "detail": homed or "feedback_unavailable"},
        {"id": "io_mapping", "status": "PASS" if not missing_input_mappings else "FAIL", "detail": missing_input_mappings or "complete"},
        {"id": "motion_feedback", "status": "PASS" if snapshot.get("telemetry", {}).get("source") == "controller_feedback" else "BLOCKED", "detail": snapshot.get("connection_error") or snapshot.get("motion_status")},
        {"id": "plc_safety_inputs", "status": "PASS" if snapshot.get("connected") else "BLOCKED", "detail": open_interlocks or "closed"},
        {"id": "y2_direction", "status": "PASS" if os.getenv("SAFEVISION_Y2_DIRECTION_CONFIRMED", "").lower() in {"1", "true", "yes", "on"} else "BLOCKED", "detail": "low_speed_jog_confirmation_required"},
        {"id": "camera_stream", "status": "PASS" if camera_status.get("connected") else "BLOCKED", "detail": camera_status.get("status")},
        {"id": "camera_calibration", "status": "PASS" if calibration_is_valid(calibration) else "BLOCKED", "detail": calibration.get("version", "missing") if calibration else "missing"},
        {"id": "model_coordinate_map", "status": "PASS" if coordinate_map.get("validated") else "BLOCKED", "detail": coordinate_map.get("status", "missing")},
        {"id": "hardware_trigger", "status": "PASS" if str(camera_status.get("camera_mode", "")).upper() in {"LINE0", "HARDWARE_TRIGGER", "TRIGGER"} else "BLOCKED", "detail": camera_status.get("camera_mode", "not_verified")},
        {"id": "write_authorization", "status": "PASS" if any(os.getenv(name) for name in ("SAFEVISION_OPERATOR_TOKEN", "SAFEVISION_ENGINEER_TOKEN", "SAFEVISION_ADMIN_TOKEN")) else "BLOCKED", "detail": "configured" if any(os.getenv(name) for name in ("SAFEVISION_OPERATOR_TOKEN", "SAFEVISION_ENGINEER_TOKEN", "SAFEVISION_ADMIN_TOKEN")) else "tokens_required"},
    ]
    passed = {item["id"] for item in checks if item["status"] == "PASS"}
    stages = {
        "read_only": {"ready": {"device_mode", "motion_adapter", "plc_adapter", "gnc_sdk_bridge", "axis_mapping", "io_mapping", "motion_feedback"}.issubset(passed)},
        "motion": {"ready": {"motion_feedback", "plc_safety_inputs", "axis_parameters", "home_sequence", "axes_homed", "y2_direction", "write_authorization"}.issubset(passed)},
        "fly_capture": {"ready": {"camera_stream", "hardware_trigger", "camera_calibration", "motion_feedback", "axes_homed"}.issubset(passed)},
        "closed_loop": {"ready": all(item["status"] == "PASS" for item in checks)},
    }
    return {"status": "READY_FOR_CLOSED_LOOP" if stages["closed_loop"]["ready"] else "COMMISSIONING_REQUIRED", "checks": checks, "stages": stages}


@app.get("/api/device/configuration")
def api_device_configuration(request: Request):
    _device_identity(request, {"engineer", "admin"})
    return DEVICE_RUNTIME.configuration


@app.post("/api/device/reconnect")
def api_device_reconnect(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        return DEVICE_RUNTIME.reconnect(actor, role)
    except (PermissionError, RuntimeError, ImportError, OSError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/device/home-all")
def api_device_home_all(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        return DEVICE_RUNTIME.home_all(actor, role)
    except (PermissionError, RuntimeError, NotImplementedError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/device/fly-trigger")
async def api_device_fly_trigger(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        payload = await request.json()
        return DEVICE_RUNTIME.configure_fly_trigger(actor, role, str(payload.get("axis", "Y")), float(payload["position"]))
    except (KeyError, ValueError, TypeError, PermissionError, RuntimeError, NotImplementedError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/device/fly-capture/arm")
async def api_device_arm_fly_capture(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    if POSITION_TRIGGER is None:
        start_position_trigger()
    camera = _camera_stream_status()
    if not camera.get("running") or not camera.get("connected"):
        raise HTTPException(status_code=503, detail="camera_stream_not_connected")
    if str(camera.get("camera_mode") or "").upper() not in {"SOFTWARE", "SOFTWARE_TRIGGER"}:
        raise HTTPException(status_code=409, detail="camera_must_use_software_trigger_mode")
    try:
        payload = await request.json()
        material_id = str(payload["material_id"]).strip()
        axis = str(payload.get("axis", "conveyor")).strip().lower()
        position = float(payload["position"])
        trigger_id = str(payload.get("trigger_id") or f"local:{time.time_ns()}").strip()
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", material_id):
            raise ValueError("invalid_material_id")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", trigger_id):
            raise ValueError("invalid_trigger_id")
        current = POSITION_TRIGGER.status().get("configuration", {})
        configuration = {
            **dict(current),
            "enabled": True,
            "axis": axis,
            "position": position,
            "direction": str(payload.get("direction", current.get("direction", "POSITIVE"))),
        }
        POSITION_TRIGGER.configure(configuration)
        trigger = POSITION_TRIGGER.arm(material_id, trigger_id)
    except (KeyError, TypeError, ValueError, PermissionError, RuntimeError, NotImplementedError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    DEVICE_RUNTIME.audit.append(
        actor,
        role,
        "LOCAL_POSITION_TRIGGER_ARM",
        "SUCCESS",
        {"material_id": material_id, "trigger_id": trigger_id, "axis": axis, "position": position},
    )
    return {"status": "ARMED", "mode": "LOCAL_SOFTWARE_TRIGGER", "trigger": trigger}


@app.post("/api/device/io/{name}")
async def api_device_write_output(name: str, request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        payload = await request.json()
        return DEVICE_RUNTIME.set_output(actor, role, name, bool(payload.get("value", False)))
    except (KeyError, PermissionError, RuntimeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/device/arm")
async def api_device_arm(request: Request):
    actor, role = _device_identity(request, {"operator", "engineer", "admin"})
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        payload = {}
    try:
        return DEVICE_RUNTIME.arm(actor, role, int(payload.get("duration_s", 30)))
    except (PermissionError, RuntimeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/device/disarm")
def api_device_disarm(request: Request):
    actor, role = _device_identity(request, {"operator", "engineer", "admin"})
    DEVICE_RUNTIME.disarm(actor, role)
    return {"armed": False}


@app.post("/api/device/safety/reset")
def api_device_safety_reset(request: Request):
    actor, role = _device_identity(request, {"engineer", "admin"})
    try:
        return DEVICE_RUNTIME.reset_alarm(actor, role)
    except (PermissionError, RuntimeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/device/session/{session_id}/execute-compensation")
def api_device_execute_session(session_id: str, request: Request):
    actor, role = _device_identity(request, {"operator", "engineer", "admin"})
    if DEVICE_RUNTIME.mode == "DISABLED":
        raise HTTPException(status_code=503, detail="device_runtime_disabled")
    try:
        session = _load_analysis_session(session_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if session.get("status") != "READY_FOR_COMPENSATION":
        raise HTTPException(status_code=409, detail="session_not_ready_for_compensation")
    initial_state = session.get("initial", {}).get("twin_state", {})
    source = initial_state.get("source", {}) if isinstance(initial_state, dict) else {}
    if isinstance(source, dict) and bool(source.get("calibration_assumed")):
        raise HTTPException(status_code=409, detail="assumed_calibration_forbids_real_device_execution")
    trace = initial_state.get("trace", {}) if isinstance(initial_state, dict) else {}
    if DEVICE_RUNTIME.mode == "REAL" and (not isinstance(trace, dict) or trace.get("status") != "VERIFIED"):
        raise HTTPException(status_code=409, detail="verified_trigger_frame_material_association_required")
    pose = session.get("initial", {}).get("twin_state", {}).get("pose", {})
    command_data = pose.get("compensation_command")
    if not isinstance(command_data, dict):
        raise HTTPException(status_code=409, detail="session_has_no_compensation_command")
    command = MotionCommand(
        command_id=f"{session_id}:compensation",
        session_id=session_id,
        dx=float(command_data.get("dx", 0.0)),
        dy=float(command_data.get("dy", 0.0)),
        dtheta_deg=float(command_data.get("dtheta_deg", 0.0)),
        linear_unit=str(command_data.get("linear_unit", "px")),
        created_by=actor,
    )
    try:
        response = DEVICE_RUNTIME.execute(command, actor, role)
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    session["status"] = "AWAITING_VERIFICATION"
    session["device_execution"] = {
        "actor": actor,
        "role": role,
        "command": command.to_dict(),
        "response": response,
        "executed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    twin_state = session.get("initial", {}).get("twin_state", {})
    if isinstance(twin_state, dict):
        execution = twin_state.setdefault("execution", {})
        if isinstance(execution, dict):
            execution.update(
                {
                    "state": "IN_POSITION" if response.get("in_position") else "ACCEPTED",
                    "command_sent": bool(response.get("command_sent")),
                    "command_accepted": bool(response.get("command_accepted")),
                    "actual_position": response.get("actual_position"),
                    "in_position": bool(response.get("in_position")),
                    "verification_status": "PENDING_SECOND_CAPTURE",
                }
            )
        device = twin_state.setdefault("device", {})
        if isinstance(device, dict):
            device["stage_status"] = "IN_POSITION" if response.get("in_position") else str(response.get("motion_status", "ACCEPTED"))
    _write_analysis_session(session)
    return {"session_id": session_id, "status": session["status"], "device_response": response}


@app.get("/api/device/audit")
def api_device_audit(request: Request, limit: int = 100):
    _device_identity(request, {"engineer", "admin"})
    return {"items": DEVICE_RUNTIME.audit.recent(limit)}


@app.get("/twin/system")
def twin_system():
    return FileResponse(os.path.join(SRC_DIR, "twin_system_dashboard.html"))


@app.get("/twin/system2")
def twin_system_v2():
    return FileResponse(os.path.join(SRC_DIR, "twin_system_dashboard.html"))


@app.get("/twin/web")
def twin_web():
    index_path = os.path.join(TWIN_WEB_DIST, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse(
        {"error": "twin_web_not_built", "hint": "Run npm install && npm run build in TS-FlyAlign/twin_web."},
        status_code=404,
    )


@app.websocket("/ws")
async def websocket_state(websocket: WebSocket):
    await websocket.accept()
    latest_path = os.path.join(PROJECT_ROOT, "data", "results", "digital_twin", "frame_state.json")
    last_mtime = None
    last_camera_sequence = 0
    try:
        while True:
            camera_sequence = int(_camera_stream_status().get("result_sequence", 0))
            if camera_sequence and camera_sequence != last_camera_sequence and CAMERA_STREAM is not None:
                payload = CAMERA_STREAM.latest_twin_state()
                if payload is not None:
                    await websocket.send_json(_enrich_twin_state(copy.deepcopy(payload)))
                last_camera_sequence = camera_sequence
            elif os.path.exists(latest_path):
                mtime = os.path.getmtime(latest_path)
                if last_mtime is None or mtime != last_mtime:
                    payload = load_latest_twin_state(PROJECT_ROOT)
                    if payload is not None:
                        await websocket.send_json(_enrich_twin_state(copy.deepcopy(payload)))
                    last_mtime = mtime
            await asyncio.sleep(0.4)
    except WebSocketDisconnect:
        return


def main() -> None:
    import uvicorn

    write_twin_state_schema(PROJECT_ROOT)
    uvicorn.run("scripts.twin_state_server:app", host="127.0.0.1", port=8765, reload=False)


if __name__ == "__main__":
    main()
