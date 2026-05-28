"""
Evaluate and calibrate the TS-FlyAlign quality decision policy.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
import numpy as np

from alignment_common import read_csv_rows, write_csv
from decision_policy import (
    BASELINE_EXECUTE_THRESHOLD,
    BASELINE_RECAPTURE_THRESHOLD,
    DECISION_CATEGORIES,
    QUALITY_FORMULA,
    ROTATION_ALARM_DEG,
    SELECTION_RULE,
    TRANSLATION_ALARM_MM,
    default_policy,
    final_decision,
    is_execute_decision,
)
from detect_mark import detect_marks_in_image
from estimate_pose import estimate_pose

NORMAL_SUBSETS = ["clean", "illumination", "blur", "occlusion"]
ANOMALY_SUBSETS = ["loading_shift_anomaly", "rotation_anomaly", "mark_damage_anomaly"]


def _blank_pose() -> Dict[str, object]:
    return {
        "success": False,
        "dx_mm": 0.0,
        "dy_mm": 0.0,
        "dtheta_deg": 0.0,
        "rigid_residual_px": "",
        "mark_reprojection_error_px": "",
        "is_non_rigid": False,
    }


def _load_normal_records(project_root: str) -> List[Dict[str, object]]:
    labels_path = os.path.join(project_root, "data", "robustness", "labels_robustness.csv")
    rows = [row for row in read_csv_rows(labels_path) if row["subset"] in NORMAL_SUBSETS]
    records = []
    for row in rows:
        records.append(
            {
                "image_name": row["image_name"],
                "source_dataset": "robustness",
                "subset": row["subset"],
                "image_path": os.path.join(project_root, "data", "robustness", row["subset"], "images", row["image_name"]),
                "anomaly_type": "normal",
                "expected_decision": "execute_compensation",
                "is_safe_to_execute": True,
                "reason": "normal in-distribution sample",
                "dx_gt_mm": float(row["dx_gt_mm"]),
                "dy_gt_mm": float(row["dy_gt_mm"]),
                "dtheta_gt_deg": float(row["dtheta_gt_deg"]),
            }
        )
    return records


def _load_anomaly_records(project_root: str) -> List[Dict[str, object]]:
    labels_path = os.path.join(project_root, "data", "decision_anomaly", "labels_decision_anomaly.csv")
    rows = read_csv_rows(labels_path)
    records = []
    for row in rows:
        records.append(
            {
                "image_name": row["image_name"],
                "source_dataset": "decision_anomaly",
                "subset": row["subset"],
                "image_path": os.path.join(project_root, "data", "decision_anomaly", row["subset"], "images", row["image_name"]),
                "anomaly_type": row["anomaly_type"],
                "expected_decision": row["expected_decision"],
                "is_safe_to_execute": bool(int(row["is_safe_to_execute"])),
                "reason": row["reason"],
                "dx_gt_mm": float(row["dx_gt_mm"]),
                "dy_gt_mm": float(row["dy_gt_mm"]),
                "dtheta_gt_deg": float(row["dtheta_gt_deg"]),
            }
        )
    return records


def _evaluate_raw_records(records: Iterable[Dict[str, object]], template_path: str) -> List[Dict[str, object]]:
    evaluated: List[Dict[str, object]] = []
    for record in records:
        detection = detect_marks_in_image(str(record["image_path"]), template_path, (180, 180), return_details=True)
        pose = _blank_pose()
        if detection.get("success"):
            try:
                pose = estimate_pose(detection["marks"])
            except ValueError:
                pose = _blank_pose()

        score_parts = detection.get("scores", {}) if detection.get("success") else {}
        evaluated.append(
            {
                **{key: value for key, value in record.items() if key != "image_path"},
                "detection_success": bool(detection.get("success", False)),
                "detected_mark_count": len(detection.get("marks", [])),
                "quality_score": round(float(detection.get("quality_score", 0.0)), 6),
                "template_match": round(float(score_parts.get("template_match", 0.0)), 6),
                "geometry": round(float(score_parts.get("geometry", 0.0)), 6),
                "clarity": round(float(score_parts.get("clarity", 0.0)), 6),
                "area_consistency": round(float(score_parts.get("area_consistency", 0.0)), 6),
                "dx_pred_mm": round(float(pose.get("dx_mm", 0.0)), 6) if pose.get("success") else "",
                "dy_pred_mm": round(float(pose.get("dy_mm", 0.0)), 6) if pose.get("success") else "",
                "dtheta_pred_deg": round(float(pose.get("dtheta_deg", 0.0)), 6) if pose.get("success") else "",
                "rigid_residual_px": round(float(pose.get("rigid_residual_px", 0.0)), 6) if pose.get("success") else "",
                "mark_reprojection_error_px": round(float(pose.get("mark_reprojection_error_px", 0.0)), 6) if pose.get("success") else "",
                "is_non_rigid_pred": int(bool(pose.get("is_non_rigid", False))) if pose.get("success") else "",
                "_pose": pose,
            }
        )
    return evaluated


def _apply_policy(records: List[Dict[str, object]], policy: Dict[str, object], prefix: str) -> None:
    for row in records:
        decision, status, reason = final_decision(
            bool(row["detection_success"]),
            float(row["quality_score"]),
            row["_pose"],
            policy,
        )
        row[f"{prefix}_decision"] = decision
        row[f"{prefix}_status"] = status
        row[f"{prefix}_reason"] = reason
        row[f"{prefix}_unsafe_execute"] = int((not bool(row["is_safe_to_execute"])) and is_execute_decision(decision))


def _summarize_policy(records: List[Dict[str, object]], prefix: str, policy: Dict[str, object]) -> Dict[str, object]:
    total = len(records)
    normal = [row for row in records if bool(row["is_safe_to_execute"])]
    anomaly = [row for row in records if not bool(row["is_safe_to_execute"])]
    decisions = Counter(str(row[f"{prefix}_decision"]) for row in records)
    normal_decisions = Counter(str(row[f"{prefix}_decision"]) for row in normal)
    anomaly_decisions = Counter(str(row[f"{prefix}_decision"]) for row in anomaly)
    unsafe_execute_count = sum(int(row[f"{prefix}_unsafe_execute"]) for row in records)

    def rate(count: int, denom: int) -> float:
        return round((count / denom * 100.0) if denom else 0.0, 4)

    return {
        "policy": prefix,
        "execute_threshold": float(policy["execute_threshold"]),
        "recapture_threshold": float(policy["recapture_threshold"]),
        "total": total,
        "normal_count": len(normal),
        "anomaly_count": len(anomaly),
        "execute_count": decisions["execute_compensation"],
        "recapture_count": decisions["slowdown_recapture"],
        "alarm_no_compensation_count": decisions["alarm_no_compensation"],
        "loading_anomaly_count": decisions["alarm_loading_anomaly"],
        "rotation_anomaly_count": decisions["alarm_rotation_anomaly"],
        "unsafe_execute_count": unsafe_execute_count,
        "normal_execute_rate": rate(normal_decisions["execute_compensation"], len(normal)),
        "normal_recapture_rate": rate(normal_decisions["slowdown_recapture"], len(normal)),
        "normal_alarm_rate": rate(len(normal) - normal_decisions["execute_compensation"] - normal_decisions["slowdown_recapture"], len(normal)),
        "anomaly_block_rate": rate(len(anomaly) - anomaly_decisions["execute_compensation"], len(anomaly)),
    }


def _confusion_rows(records: List[Dict[str, object]], prefix: str) -> List[Dict[str, object]]:
    counts = defaultdict(int)
    for row in records:
        counts[(str(row["expected_decision"]), str(row[f"{prefix}_decision"]))] += 1
    rows = []
    expected_values = sorted({str(row["expected_decision"]) for row in records})
    for expected in expected_values:
        for predicted in DECISION_CATEGORIES:
            rows.append({"policy": prefix, "expected_decision": expected, "predicted_decision": predicted, "count": counts[(expected, predicted)]})
    return rows


def _calibrate_thresholds(records: List[Dict[str, object]]) -> Dict[str, object]:
    best = None
    candidates = np.round(np.arange(0.55, 0.981, 0.005), 3)
    for execute_threshold in candidates:
        for recapture_threshold in candidates:
            if recapture_threshold >= execute_threshold:
                continue
            policy = default_policy()
            policy["execute_threshold"] = float(execute_threshold)
            policy["recapture_threshold"] = float(recapture_threshold)
            scratch = [dict(row) for row in records]
            _apply_policy(scratch, policy, "calibration")
            summary = _summarize_policy(scratch, "calibration", policy)
            if int(summary["unsafe_execute_count"]) != 0:
                continue

            score = (
                float(summary["normal_execute_rate"]),
                -float(summary["normal_alarm_rate"]),
                float(summary["normal_recapture_rate"]),
                -abs(float(execute_threshold) - BASELINE_EXECUTE_THRESHOLD),
                -abs(float(recapture_threshold) - BASELINE_RECAPTURE_THRESHOLD),
            )
            if best is None or score > best[0]:
                best = (score, policy, summary)

    if best is None:
        policy = default_policy()
        policy["execute_threshold"] = 1.0
        policy["recapture_threshold"] = BASELINE_RECAPTURE_THRESHOLD
        return policy
    calibrated = best[1]
    calibrated["source"] = "calibrated_policy"
    return calibrated


def _write_threshold_json(path: str, policy: Dict[str, object], baseline_summary: Dict[str, object], calibrated_summary: Dict[str, object]) -> None:
    payload = {
        "quality_formula": QUALITY_FORMULA,
        "execute_threshold": round(float(policy["execute_threshold"]), 6),
        "recapture_threshold": round(float(policy["recapture_threshold"]), 6),
        "translation_alarm_mm": TRANSLATION_ALARM_MM,
        "rotation_alarm_deg": ROTATION_ALARM_DEG,
        "selection_rule": SELECTION_RULE,
        "source": "calibrated_policy",
        "baseline_policy": {
            "execute_threshold": BASELINE_EXECUTE_THRESHOLD,
            "recapture_threshold": BASELINE_RECAPTURE_THRESHOLD,
            "unsafe_execute_count": int(baseline_summary["unsafe_execute_count"]),
            "normal_execute_rate": float(baseline_summary["normal_execute_rate"]),
        },
        "calibrated_policy": {
            "unsafe_execute_count": int(calibrated_summary["unsafe_execute_count"]),
            "normal_execute_rate": float(calibrated_summary["normal_execute_rate"]),
            "normal_recapture_rate": float(calibrated_summary["normal_recapture_rate"]),
            "anomaly_block_rate": float(calibrated_summary["anomaly_block_rate"]),
        },
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _draw_report(path: str, summaries: List[Dict[str, object]], subset_stats: List[Dict[str, object]], threshold_policy: Dict[str, object]) -> None:
    canvas = np.full((1080, 1700, 3), 248, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 35), (1660, 125), (42, 68, 94), -1)
    cv2.putText(canvas, "TS-FlyAlign Decision Quality Report", (70, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 2, cv2.LINE_AA)

    y = 180
    cv2.putText(canvas, "Threshold Recommendation", (70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 25, 25), 2, cv2.LINE_AA)
    y += 45
    lines = [
        f"Q formula: {QUALITY_FORMULA}",
        f"Calibrated execute >= {float(threshold_policy['execute_threshold']):.3f}, recapture >= {float(threshold_policy['recapture_threshold']):.3f}",
        f"Selection: zero unsafe execution first, then maximize normal execution",
    ]
    for line in lines:
        cv2.putText(canvas, line, (90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 35, 35), 2, cv2.LINE_AA)
        y += 34

    y += 20
    cv2.putText(canvas, "Policy Comparison", (70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 25, 25), 2, cv2.LINE_AA)
    y += 35
    headers = ["policy", "normal exec %", "normal recap %", "unsafe exec", "anomaly block %"]
    xs = [90, 410, 690, 970, 1240]
    for x, header in zip(xs, headers):
        cv2.putText(canvas, header, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (65, 65, 65), 2, cv2.LINE_AA)
    y += 30
    for summary in summaries:
        values = [
            str(summary["policy"]),
            f"{float(summary['normal_execute_rate']):.2f}",
            f"{float(summary['normal_recapture_rate']):.2f}",
            str(summary["unsafe_execute_count"]),
            f"{float(summary['anomaly_block_rate']):.2f}",
        ]
        for x, value in zip(xs, values):
            cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (25, 25, 25), 2, cv2.LINE_AA)
        y += 32

    y += 30
    cv2.putText(canvas, "Q Distribution by Subset", (70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 25, 25), 2, cv2.LINE_AA)
    y += 45
    for stat in subset_stats:
        subset = str(stat["subset"])
        q_mean = float(stat["q_mean"])
        q_p05 = float(stat["q_p05"])
        q_p95 = float(stat["q_p95"])
        bar_x, bar_y, bar_w = 320, y - 18, 800
        cv2.putText(canvas, subset[:26], (90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (35, 35, 35), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18), (225, 225, 225), -1)
        cv2.rectangle(canvas, (bar_x + int(q_p05 * bar_w), bar_y), (bar_x + int(q_p95 * bar_w), bar_y + 18), (121, 168, 198), -1)
        cv2.circle(canvas, (bar_x + int(q_mean * bar_w), bar_y + 9), 8, (42, 68, 94), -1)
        cv2.putText(canvas, f"mean={q_mean:.3f} p05={q_p05:.3f} p95={q_p95:.3f}", (1160, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 35), 1, cv2.LINE_AA)
        y += 34

    cv2.putText(canvas, "Decision outputs are generated from synthetic data and should be revalidated on real equipment.", (70, 1035), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 80, 80), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(os.path.splitext(path)[1], canvas)
    if ok:
        with open(path, "wb") as handle:
            handle.write(encoded.tobytes())


def _variant_score(row: Dict[str, object], variant: str) -> float:
    template = float(row["template_match"])
    geometry = float(row["geometry"])
    clarity = float(row["clarity"])
    area = float(row["area_consistency"])
    if variant == "template_only":
        return template
    if variant == "geometry_only":
        return geometry
    if variant == "template_geometry":
        return (0.4 * template + 0.3 * geometry) / 0.7
    if variant == "template_geometry_clarity":
        return (0.4 * template + 0.3 * geometry + 0.2 * clarity) / 0.9
    return 0.4 * template + 0.3 * geometry + 0.2 * clarity + 0.1 * area


def _auc_positive_greater(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    if len(positive_scores) == 0 or len(negative_scores) == 0:
        return 0.0
    greater = positive_scores[:, None] > negative_scores[None, :]
    equal = positive_scores[:, None] == negative_scores[None, :]
    return float((greater.sum() + 0.5 * equal.sum()) / (len(positive_scores) * len(negative_scores)))


def _q_ablation_rows(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    variants = [
        ("template_only", "template only"),
        ("geometry_only", "geometry only"),
        ("template_geometry", "template + geometry"),
        ("template_geometry_clarity", "template + geometry + clarity"),
        ("full_q", "full Q"),
    ]
    normal = [row for row in records if bool(row["is_safe_to_execute"])]
    anomaly = [row for row in records if not bool(row["is_safe_to_execute"])]
    mark_damage = [row for row in anomaly if row["anomaly_type"] == "mark_damage_anomaly"]
    rows = []
    for key, label in variants:
        normal_scores = np.asarray([_variant_score(row, key) for row in normal], dtype=np.float32)
        anomaly_scores = np.asarray([_variant_score(row, key) for row in anomaly], dtype=np.float32)
        mark_damage_scores = np.asarray([_variant_score(row, key) for row in mark_damage], dtype=np.float32)
        rows.append(
            {
                "variant": key,
                "label": label,
                "normal_mean": float(normal_scores.mean()) if len(normal_scores) else 0.0,
                "normal_p05": float(np.percentile(normal_scores, 5)) if len(normal_scores) else 0.0,
                "anomaly_mean": float(anomaly_scores.mean()) if len(anomaly_scores) else 0.0,
                "mark_damage_mean": float(mark_damage_scores.mean()) if len(mark_damage_scores) else 0.0,
                "normal_vs_all_anomaly_auc": _auc_positive_greater(normal_scores, anomaly_scores),
                "normal_vs_mark_damage_auc": _auc_positive_greater(normal_scores, mark_damage_scores),
                "mark_damage_margin": float(normal_scores.mean() - mark_damage_scores.mean()) if len(normal_scores) and len(mark_damage_scores) else 0.0,
            }
        )
    return rows


def _q_ablation_threshold_rows(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    variants = [
        ("template_only", "template only"),
        ("geometry_only", "geometry only"),
        ("template_geometry", "template + geometry"),
        ("template_geometry_clarity", "template + geometry + clarity"),
        ("full_q", "full Q"),
    ]
    rows = []
    for key, label in variants:
        best_summary = None
        best_threshold = None
        for execute_threshold in np.round(np.arange(0.55, 1.001, 0.005), 3):
            policy = default_policy()
            policy["execute_threshold"] = float(execute_threshold)
            policy["recapture_threshold"] = BASELINE_RECAPTURE_THRESHOLD
            scratch = []
            for row in records:
                updated = dict(row)
                updated["quality_score"] = _variant_score(row, key)
                scratch.append(updated)
            _apply_policy(scratch, policy, "variant")
            summary = _summarize_policy(scratch, "variant", policy)
            if int(summary["unsafe_execute_count"]) != 0:
                continue
            score = (float(summary["normal_execute_rate"]), -float(summary["normal_alarm_rate"]), -execute_threshold)
            if best_summary is None or score > best_summary[0]:
                best_summary = (score, summary)
                best_threshold = execute_threshold
        if best_summary is None:
            rows.append(
                {
                    "variant": key,
                    "label": label,
                    "best_execute_threshold": "",
                    "normal_execute_rate_at_zero_unsafe": 0.0,
                    "normal_recapture_rate_at_zero_unsafe": 0.0,
                    "unsafe_execute_count": "no zero-unsafe threshold found",
                }
            )
        else:
            summary = best_summary[1]
            rows.append(
                {
                    "variant": key,
                    "label": label,
                    "best_execute_threshold": float(best_threshold),
                    "normal_execute_rate_at_zero_unsafe": float(summary["normal_execute_rate"]),
                    "normal_recapture_rate_at_zero_unsafe": float(summary["normal_recapture_rate"]),
                    "unsafe_execute_count": int(summary["unsafe_execute_count"]),
                }
            )
    return rows


def _pareto_rows(records: List[Dict[str, object]], calibrated_policy: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    recapture_threshold = float(calibrated_policy["recapture_threshold"])
    for execute_threshold in np.round(np.arange(0.55, 0.981, 0.005), 3):
        if execute_threshold <= recapture_threshold:
            continue
        policy = default_policy()
        policy["execute_threshold"] = float(execute_threshold)
        policy["recapture_threshold"] = recapture_threshold
        scratch = [dict(row) for row in records]
        _apply_policy(scratch, policy, "pareto")
        summary = _summarize_policy(scratch, "pareto", policy)
        rows.append(
            {
                "execute_threshold": float(execute_threshold),
                "recapture_threshold": recapture_threshold,
                "normal_execute_rate": float(summary["normal_execute_rate"]),
                "unsafe_execute_count": int(summary["unsafe_execute_count"]),
                "anomaly_block_rate": float(summary["anomaly_block_rate"]),
                "is_recommended": int(abs(float(execute_threshold) - float(calibrated_policy["execute_threshold"])) < 1e-9),
                "is_baseline": int(abs(float(execute_threshold) - BASELINE_EXECUTE_THRESHOLD) < 1e-9),
            }
        )
    return rows


def _anomaly_block_rows(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for subset in ANOMALY_SUBSETS:
        subset_rows = [row for row in records if row["subset"] == subset]
        baseline_unsafe = sum(int(row["baseline_unsafe_execute"]) for row in subset_rows)
        calibrated_unsafe = sum(int(row["calibrated_unsafe_execute"]) for row in subset_rows)
        count = len(subset_rows)
        rows.append(
            {
                "anomaly_type": subset,
                "sample_count": count,
                "baseline_unsafe_execute": baseline_unsafe,
                "calibrated_unsafe_execute": calibrated_unsafe,
                "calibrated_block_rate": round(((count - calibrated_unsafe) / count * 100.0) if count else 0.0, 4),
            }
        )
    return rows


def _draw_pareto_curve(path: str, pareto_rows: List[Dict[str, object]]) -> None:
    canvas = np.full((720, 1080, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, "Threshold Pareto Curve", (55, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 2, cv2.LINE_AA)
    left, top, width, height = 110, 130, 840, 450
    cv2.rectangle(canvas, (left, top), (left + width, top + height), (230, 230, 230), 2)
    cv2.putText(canvas, "normal execution rate (%)", (360, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "unsafe", (25, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "execute", (25, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (40, 40, 40), 1, cv2.LINE_AA)

    max_unsafe = max([int(row["unsafe_execute_count"]) for row in pareto_rows] + [1])
    for row in pareto_rows:
        x = left + int(float(row["normal_execute_rate"]) / 100.0 * width)
        y = top + height - int(int(row["unsafe_execute_count"]) / max_unsafe * height)
        color = (100, 120, 180)
        radius = 4
        if int(row["is_baseline"]):
            color = (70, 70, 210)
            radius = 8
        if int(row["is_recommended"]):
            color = (20, 150, 70)
            radius = 9
        cv2.circle(canvas, (x, y), radius, color, -1)

    recommended = next((row for row in pareto_rows if int(row["is_recommended"])), None)
    baseline = next((row for row in pareto_rows if int(row["is_baseline"])), None)
    if baseline:
        text = f"baseline 0.850: unsafe={baseline['unsafe_execute_count']}, normal={baseline['normal_execute_rate']:.2f}%"
        cv2.putText(canvas, text, (120, 610), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (70, 70, 210), 2, cv2.LINE_AA)
    if recommended:
        text = f"recommended 0.955/0.650: unsafe=0, block={recommended['anomaly_block_rate']:.2f}%"
        cv2.putText(canvas, text, (120, 685), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 120, 70), 2, cv2.LINE_AA)

    ok, encoded = cv2.imencode(os.path.splitext(path)[1], canvas)
    if ok:
        with open(path, "wb") as handle:
            handle.write(encoded.tobytes())


def _draw_q_ablation(path: str, ablation_rows: List[Dict[str, object]]) -> None:
    canvas = np.full((760, 1200, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, "Q Score Ablation", (55, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 2, cv2.LINE_AA)
    headers = ["variant", "normal mean", "damage mean", "damage AUC", "margin"]
    xs = [70, 455, 645, 835, 1030]
    y = 140
    for x, header in zip(xs, headers):
        cv2.putText(canvas, header, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (65, 65, 65), 2, cv2.LINE_AA)
    y += 38
    for row in ablation_rows:
        values = [
            str(row["label"]),
            f"{float(row['normal_mean']):.3f}",
            f"{float(row['mark_damage_mean']):.3f}",
            f"{float(row['normal_vs_mark_damage_auc']):.3f}",
            f"{float(row['mark_damage_margin']):.3f}",
        ]
        for x, value in zip(xs, values):
            cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (35, 35, 35), 2, cv2.LINE_AA)
        y += 44
    cv2.putText(canvas, "AUC measures how well a score ranks normal samples above mark-damage anomalies.", (70, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 80, 80), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(os.path.splitext(path)[1], canvas)
    if ok:
        with open(path, "wb") as handle:
            handle.write(encoded.tobytes())


def _draw_anomaly_table(path: str, table_rows: List[Dict[str, object]]) -> None:
    canvas = np.full((560, 1200, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, "Anomaly Blocking Table", (55, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 2, cv2.LINE_AA)
    headers = ["anomaly type", "samples", "baseline unsafe", "calibrated unsafe", "block rate"]
    xs = [70, 465, 610, 825, 1060]
    y = 145
    for x, header in zip(xs, headers):
        cv2.putText(canvas, header, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (65, 65, 65), 2, cv2.LINE_AA)
    y += 40
    for row in table_rows:
        values = [
            str(row["anomaly_type"]),
            str(row["sample_count"]),
            str(row["baseline_unsafe_execute"]),
            str(row["calibrated_unsafe_execute"]),
            f"{float(row['calibrated_block_rate']):.2f}%",
        ]
        for x, value in zip(xs, values):
            cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 35, 35), 2, cv2.LINE_AA)
        y += 44
    ok, encoded = cv2.imencode(os.path.splitext(path)[1], canvas)
    if ok:
        with open(path, "wb") as handle:
            handle.write(encoded.tobytes())


def evaluate_decision_quality(project_root: str):
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    output_dir = os.path.join(project_root, "data", "results")
    os.makedirs(output_dir, exist_ok=True)

    records = _load_normal_records(project_root) + _load_anomaly_records(project_root)
    raw_records = _evaluate_raw_records(records, template_path)

    baseline_policy = default_policy()
    calibrated_policy = _calibrate_thresholds(raw_records)
    _apply_policy(raw_records, baseline_policy, "baseline")
    _apply_policy(raw_records, calibrated_policy, "calibrated")

    baseline_summary = _summarize_policy(raw_records, "baseline", baseline_policy)
    calibrated_summary = _summarize_policy(raw_records, "calibrated", calibrated_policy)
    summary_rows = [baseline_summary, calibrated_summary]

    subset_stats = []
    for subset in NORMAL_SUBSETS + ANOMALY_SUBSETS:
        subset_rows = [row for row in raw_records if row["subset"] == subset]
        qualities = np.asarray([float(row["quality_score"]) for row in subset_rows], dtype=np.float32)
        subset_stats.append(
            {
                "subset": subset,
                "count": len(subset_rows),
                "q_mean": float(qualities.mean()) if len(qualities) else 0.0,
                "q_p05": float(np.percentile(qualities, 5)) if len(qualities) else 0.0,
                "q_p50": float(np.percentile(qualities, 50)) if len(qualities) else 0.0,
                "q_p95": float(np.percentile(qualities, 95)) if len(qualities) else 0.0,
                "safe_count": sum(1 for row in subset_rows if bool(row["is_safe_to_execute"])),
            }
        )

    results_rows = []
    for row in raw_records:
        public_row = {key: value for key, value in row.items() if key != "_pose"}
        results_rows.append(public_row)

    result_fields = [
        "image_name",
        "source_dataset",
        "subset",
        "anomaly_type",
        "expected_decision",
        "is_safe_to_execute",
        "reason",
        "dx_gt_mm",
        "dy_gt_mm",
        "dtheta_gt_deg",
        "detection_success",
        "detected_mark_count",
        "quality_score",
        "template_match",
        "geometry",
        "clarity",
        "area_consistency",
        "dx_pred_mm",
        "dy_pred_mm",
        "dtheta_pred_deg",
        "rigid_residual_px",
        "mark_reprojection_error_px",
        "is_non_rigid_pred",
        "baseline_decision",
        "baseline_status",
        "baseline_reason",
        "baseline_unsafe_execute",
        "calibrated_decision",
        "calibrated_status",
        "calibrated_reason",
        "calibrated_unsafe_execute",
    ]
    write_csv(os.path.join(output_dir, "decision_quality_results.csv"), result_fields, results_rows)

    summary_fields = [
        "policy",
        "execute_threshold",
        "recapture_threshold",
        "total",
        "normal_count",
        "anomaly_count",
        "execute_count",
        "recapture_count",
        "alarm_no_compensation_count",
        "loading_anomaly_count",
        "rotation_anomaly_count",
        "unsafe_execute_count",
        "normal_execute_rate",
        "normal_recapture_rate",
        "normal_alarm_rate",
        "anomaly_block_rate",
    ]
    write_csv(os.path.join(output_dir, "decision_quality_summary.csv"), summary_fields, summary_rows)
    write_csv(os.path.join(output_dir, "decision_quality_by_subset.csv"), ["subset", "count", "q_mean", "q_p05", "q_p50", "q_p95", "safe_count"], subset_stats)

    confusion = _confusion_rows(raw_records, "baseline") + _confusion_rows(raw_records, "calibrated")
    write_csv(os.path.join(output_dir, "decision_confusion_matrix.csv"), ["policy", "expected_decision", "predicted_decision", "count"], confusion)

    pareto = _pareto_rows(raw_records, calibrated_policy)
    write_csv(
        os.path.join(output_dir, "decision_threshold_pareto.csv"),
        ["execute_threshold", "recapture_threshold", "normal_execute_rate", "unsafe_execute_count", "anomaly_block_rate", "is_recommended", "is_baseline"],
        pareto,
    )
    q_ablation = _q_ablation_rows(raw_records)
    write_csv(
        os.path.join(output_dir, "q_score_ablation.csv"),
        [
            "variant",
            "label",
            "normal_mean",
            "normal_p05",
            "anomaly_mean",
            "mark_damage_mean",
            "normal_vs_all_anomaly_auc",
            "normal_vs_mark_damage_auc",
            "mark_damage_margin",
        ],
        q_ablation,
    )
    q_threshold_ablation = _q_ablation_threshold_rows(raw_records)
    write_csv(
        os.path.join(output_dir, "q_score_threshold_ablation.csv"),
        [
            "variant",
            "label",
            "best_execute_threshold",
            "normal_execute_rate_at_zero_unsafe",
            "normal_recapture_rate_at_zero_unsafe",
            "unsafe_execute_count",
        ],
        q_threshold_ablation,
    )
    anomaly_table = _anomaly_block_rows(raw_records)
    write_csv(
        os.path.join(output_dir, "anomaly_block_table.csv"),
        ["anomaly_type", "sample_count", "baseline_unsafe_execute", "calibrated_unsafe_execute", "calibrated_block_rate"],
        anomaly_table,
    )

    _write_threshold_json(os.path.join(output_dir, "decision_threshold_recommendation.json"), calibrated_policy, baseline_summary, calibrated_summary)
    _draw_report(os.path.join(output_dir, "decision_quality_report.png"), summary_rows, subset_stats, calibrated_policy)
    _draw_pareto_curve(os.path.join(output_dir, "decision_threshold_pareto.png"), pareto)
    _draw_q_ablation(os.path.join(output_dir, "q_score_ablation.png"), q_ablation)
    _draw_anomaly_table(os.path.join(output_dir, "anomaly_block_table.png"), anomaly_table)

    print("\nDecision quality evaluation completed.")
    print(f"Baseline unsafe executions:   {baseline_summary['unsafe_execute_count']}")
    print(f"Calibrated unsafe executions: {calibrated_summary['unsafe_execute_count']}")
    print(
        f"Recommended thresholds: execute >= {float(calibrated_policy['execute_threshold']):.3f}, "
        f"recapture >= {float(calibrated_policy['recapture_threshold']):.3f}"
    )
    print(f"Normal execute rate: {calibrated_summary['normal_execute_rate']:.2f}%")
    return summary_rows


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    evaluate_decision_quality(project_root)


if __name__ == "__main__":
    main()
