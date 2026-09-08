# TwinState Protocol

`TwinState` is the front-end protocol for the workstation-level digital twin.
The algorithm runtime still writes the original `frame_state.json` and
`frame_log.csv`; the FastAPI `/api/twin/*` endpoints adapt those records into
this display-oriented state.

## Required Fields

```json
{
  "frame_id": 1,
  "timestamp": "2026-05-29 04:39:02.241",
  "process_stage": "PASS_OR_ALARM",
  "pose": {
    "dx_mm": 0.67957,
    "dy_mm": -2.910308,
    "dtheta_deg": -1.875119,
    "residual_before_mm": 2.983295,
    "residual_after_mm": 0.410654
  },
  "quality": {
    "q_score": 0.992956,
    "template_score": 0.983235,
    "geometry_score": 0.999801,
    "clarity_score": 1.0,
    "area_score": 0.997218
  },
  "decision": {
    "action": "execute_compensation",
    "level": "OK",
    "reason": "Q passed execute threshold, pose is within safety limits.",
    "status_light": "green",
    "anomaly_type": "none"
  },
  "device": {
    "camera_status": "READY",
    "stage_status": "READY",
    "io_status": "OK",
    "material_status": "PASSED"
  },
  "fsm": {
    "state": "NORMAL",
    "reason": "stable_execute_normal",
    "recapture_count": 0,
    "anomaly_count": 0
  },
  "events": [
    {"type": "MATERIAL_ARRIVED", "stage": "LOADING", "level": "INFO", "message": "Carrier positioned on XYTheta stage"},
    {"type": "CAMERA_TRIGGER", "stage": "FLY_CAPTURE", "level": "INFO", "message": "Flying-shot image captured"},
    {"type": "MARK_DETECTED", "stage": "MARK_DETECTION", "level": "INFO", "message": "Three fiducial marks detected"},
    {"type": "POSE_SOLVED", "stage": "POSE_SOLVING", "level": "INFO", "message": "XYTheta offset estimated"},
    {"type": "STAGE_COMPENSATED", "stage": "COMPENSATION", "level": "INFO", "message": "XYTheta compensation command applied"},
    {"type": "MATERIAL_PASSED", "stage": "PASS_OR_ALARM", "level": "SUCCESS", "message": "Carrier released to OK outlet"}
  ]
}
```

## Process Stages

- `LOADING`
- `FLY_CAPTURE`
- `MARK_DETECTION`
- `POSE_SOLVING`
- `COMPENSATION`
- `DECISION`
- `PASS_OR_ALARM`

## API

- `GET /api/twin/latest`: latest `TwinState`.
- `GET /api/twin/history?limit=100`: recent `TwinState` list.
- `GET /api/twin/topology`: station devices, thresholds, and process stages.
- `POST /api/twin/control/reset`: request FSM reset through `reset.flag`.
- `WS /ws`: pushes `TwinState` whenever `frame_state.json` changes.
