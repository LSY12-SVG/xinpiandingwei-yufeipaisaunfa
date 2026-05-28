"""
Shared quality-threshold and safety decision policy for TS-FlyAlign.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

QUALITY_FORMULA = "Q = 0.4*template + 0.3*geometry + 0.2*clarity + 0.1*area"
BASELINE_EXECUTE_THRESHOLD = 0.85
BASELINE_RECAPTURE_THRESHOLD = 0.65
TRANSLATION_ALARM_MM = 3.0
ROTATION_ALARM_DEG = 3.0
SELECTION_RULE = "zero unsafe execution first, then maximize normal execution"

DECISION_CATEGORIES = [
    "execute_compensation",
    "slowdown_recapture",
    "alarm_no_compensation",
    "alarm_loading_anomaly",
    "alarm_rotation_anomaly",
]


def default_policy() -> Dict[str, object]:
    return {
        "quality_formula": QUALITY_FORMULA,
        "execute_threshold": BASELINE_EXECUTE_THRESHOLD,
        "recapture_threshold": BASELINE_RECAPTURE_THRESHOLD,
        "translation_alarm_mm": TRANSLATION_ALARM_MM,
        "rotation_alarm_deg": ROTATION_ALARM_DEG,
        "selection_rule": SELECTION_RULE,
        "source": "baseline_policy",
    }


def load_policy(results_dir: str) -> Dict[str, object]:
    policy_path = os.path.join(results_dir, "decision_threshold_recommendation.json")
    if not os.path.exists(policy_path):
        return default_policy()
    with open(policy_path, "r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    policy = default_policy()
    policy.update(loaded)
    policy["source"] = loaded.get("source", "calibrated_policy")
    return policy


def quality_decision(quality_score: float, execute_threshold: float, recapture_threshold: float) -> Tuple[str, str]:
    if quality_score >= execute_threshold:
        return "execute_compensation", "ALIGN_OK"
    if quality_score >= recapture_threshold:
        return "slowdown_recapture", "SLOWDOWN_RECAPTURE"
    return "alarm_no_compensation", "ALIGN_ALARM"


def final_decision(detection_success: bool, quality_score: float, pose: Dict[str, object], policy: Dict[str, object]) -> Tuple[str, str, str]:
    if not detection_success:
        return "alarm_no_compensation", "ALIGN_ALARM", "detection_failed"
    if bool(pose.get("is_non_rigid", False)):
        return "slowdown_recapture", "SLOWDOWN_RECAPTURE", "non_rigid_pose"

    dx_mm = float(pose.get("dx_mm", 0.0))
    dy_mm = float(pose.get("dy_mm", 0.0))
    dtheta_deg = float(pose.get("dtheta_deg", 0.0))
    translation_alarm_mm = float(policy.get("translation_alarm_mm", TRANSLATION_ALARM_MM))
    rotation_alarm_deg = float(policy.get("rotation_alarm_deg", ROTATION_ALARM_DEG))

    if abs(dx_mm) > translation_alarm_mm or abs(dy_mm) > translation_alarm_mm:
        return "alarm_loading_anomaly", "LOADING_ANOMALY", "translation_limit_exceeded"
    if abs(dtheta_deg) > rotation_alarm_deg:
        return "alarm_rotation_anomaly", "PLACEMENT_ANOMALY", "rotation_limit_exceeded"

    decision, status = quality_decision(
        quality_score,
        float(policy.get("execute_threshold", BASELINE_EXECUTE_THRESHOLD)),
        float(policy.get("recapture_threshold", BASELINE_RECAPTURE_THRESHOLD)),
    )
    return decision, status, "quality_threshold"


def is_execute_decision(decision: str) -> bool:
    return decision == "execute_compensation"
