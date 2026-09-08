from __future__ import annotations

import json
import os
from typing import Dict


def _load_json(path: str) -> Dict[str, object]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"configuration_must_be_object:{path}")
    return payload


def load_device_configuration(project_root: str) -> Dict[str, object]:
    config_dir = os.path.join(project_root, "data", "config")
    return {
        "axes": _load_json(os.path.join(config_dir, "device_axes.json")),
        "io": _load_json(os.path.join(config_dir, "io_map.json")),
        "safety": _load_json(os.path.join(config_dir, "safety.json")),
        "camera": _load_json(os.path.join(config_dir, "camera_mv_cs050_90gc.json")),
        "twin_coordinates": _load_json(os.path.join(config_dir, "twin_coordinate_map.json")),
        "janus_telemetry": _load_json(os.path.join(config_dir, "janus_telemetry.json")),
    }
