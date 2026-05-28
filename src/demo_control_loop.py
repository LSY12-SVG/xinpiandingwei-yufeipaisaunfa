"""
TS-FlyAlign - Virtual closed-loop alignment demo.
"""

from __future__ import annotations

import json
import os
import textwrap
from datetime import datetime

import cv2
import numpy as np

from alignment_common import flat_columns_to_marks, imread_chinese, read_csv_rows
from decision_policy import (
    ROTATION_ALARM_DEG,
    TRANSLATION_ALARM_MM,
    default_policy,
    final_decision,
    load_policy,
)
from detect_mark import detect_marks_in_image
from estimate_pose import estimate_pose


VIRTUAL_SERVO_GAIN = 1.0
COMMAND_QUANTIZATION_MM = 0.001
COMMAND_QUANTIZATION_DEG = 0.001


def calculate_position_error(dx_mm: float, dy_mm: float) -> float:
    return float(np.hypot(dx_mm, dy_mm))


def load_synthetic_labels(labels_path: str):
    labels = {}
    for row in read_csv_rows(labels_path):
        labels[row["image_name"]] = {
            "dx_gt_mm": float(row["dx_gt_mm"]),
            "dy_gt_mm": float(row["dy_gt_mm"]),
            "dtheta_gt_deg": float(row["dtheta_gt_deg"]),
            "gt_marks": flat_columns_to_marks(row),
        }
    return labels


def decide_control_action(detection, pose, policy):
    return final_decision(
        bool(detection.get("success", False)),
        float(detection.get("quality_score", 0.0)),
        pose,
        policy,
    )


def quantize_command(value: float, step: float) -> float:
    if step <= 0:
        return float(value)
    return float(np.round(value / step) * step)


def decision_to_upper(decision: str) -> str:
    return decision.upper()


def build_virtual_command(pose, decision: str):
    execute = decision == "execute_compensation"
    dx_command = -float(pose["dx_mm"]) if execute else 0.0
    dy_command = -float(pose["dy_mm"]) if execute else 0.0
    dtheta_command = -float(pose["dtheta_deg"]) if execute else 0.0
    return {
        "execute": execute,
        "dx_command_mm": quantize_command(dx_command * VIRTUAL_SERVO_GAIN, COMMAND_QUANTIZATION_MM),
        "dy_command_mm": quantize_command(dy_command * VIRTUAL_SERVO_GAIN, COMMAND_QUANTIZATION_MM),
        "dtheta_command_deg": quantize_command(dtheta_command * VIRTUAL_SERVO_GAIN, COMMAND_QUANTIZATION_DEG),
        "servo_gain": VIRTUAL_SERVO_GAIN,
        "quantization_mm": COMMAND_QUANTIZATION_MM,
        "quantization_deg": COMMAND_QUANTIZATION_DEG,
    }


def apply_virtual_plant(gt, command):
    after_dx = float(gt["dx_gt_mm"] + command["dx_command_mm"])
    after_dy = float(gt["dy_gt_mm"] + command["dy_command_mm"])
    after_dtheta = float(gt["dtheta_gt_deg"] + command["dtheta_command_deg"])
    return {
        "dx_mm": round(after_dx, 6),
        "dy_mm": round(after_dy, 6),
        "dtheta_deg": round(after_dtheta, 6),
        "position_error_mm": round(calculate_position_error(after_dx, after_dy), 6),
    }


def build_control_command(image_name: str, gt, detection, pose, decision: str, status: str, decision_reason: str, command, after_state, policy):
    before_error = calculate_position_error(float(gt["dx_gt_mm"]), float(gt["dy_gt_mm"]))
    return {
        "command": "ALIGN_VIRTUAL_CLOSED_LOOP",
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        "mode": "virtual_closed_loop",
        "image_name": image_name,
        "quality_score": round(float(detection["quality_score"]), 6),
        "decision": decision,
        "status": status,
        "decision_reason": decision_reason,
        "before_error_mm": round(float(before_error), 6),
        "after_error_mm": round(float(after_state["position_error_mm"]), 6),
        "data": {
            "vision_measurement": {
                "dx_mm": round(float(pose["dx_mm"]), 6),
                "dy_mm": round(float(pose["dy_mm"]), 6),
                "dtheta_deg": round(float(pose["dtheta_deg"]), 6),
            },
            "ground_truth_pose": {
                "dx_mm": round(float(gt["dx_gt_mm"]), 6),
                "dy_mm": round(float(gt["dy_gt_mm"]), 6),
                "dtheta_deg": round(float(gt["dtheta_gt_deg"]), 6),
            },
            "quality": {
                **{key: round(float(value), 6) for key, value in detection["scores"].items()},
                "candidate_count": int(detection["candidate_count"]),
                "quality_formula": "Q = 0.4*template + 0.3*geometry + 0.2*clarity + 0.1*area",
                "execute_threshold": round(float(policy["execute_threshold"]), 6),
                "recapture_threshold": round(float(policy["recapture_threshold"]), 6),
                "policy_source": str(policy.get("source", "baseline_policy")),
            },
            "virtual_command": {
                "execute": bool(command["execute"]),
                "dx_command_mm": round(float(command["dx_command_mm"]), 6),
                "dy_command_mm": round(float(command["dy_command_mm"]), 6),
                "dtheta_command_deg": round(float(command["dtheta_command_deg"]), 6),
                "servo_gain": round(float(command["servo_gain"]), 6),
                "quantization_mm": round(float(command["quantization_mm"]), 6),
                "quantization_deg": round(float(command["quantization_deg"]), 6),
            },
            "virtual_plant_after_pose": {
                "dx_mm": round(float(after_state["dx_mm"]), 6),
                "dy_mm": round(float(after_state["dy_mm"]), 6),
                "dtheta_deg": round(float(after_state["dtheta_deg"]), 6),
            },
            "residual_estimate": {
                "dx_mm": round(float(after_state["dx_mm"]), 6),
                "dy_mm": round(float(after_state["dy_mm"]), 6),
                "dtheta_deg": round(float(after_state["dtheta_deg"]), 6),
            },
            "rigid_residual_px": round(float(pose["rigid_residual_px"]), 6),
            "mark_reprojection_error_px": round(float(pose["mark_reprojection_error_px"]), 6),
            "safety_limits": {
                "translation_alarm_mm": float(policy.get("translation_alarm_mm", TRANSLATION_ALARM_MM)),
                "rotation_alarm_deg": float(policy.get("rotation_alarm_deg", ROTATION_ALARM_DEG)),
            },
        },
        "target_correction": {
            "dx_command_mm": round(float(command["dx_command_mm"]), 6),
            "dy_command_mm": round(float(command["dy_command_mm"]), 6),
            "dtheta_command_deg": round(float(command["dtheta_command_deg"]), 6),
        },
    }


def build_compact_control_result(image_name: str, pose, after_state, decision: str):
    before_error = calculate_position_error(float(pose["dx_mm"]), float(pose["dy_mm"]))
    return {
        "image_name": image_name,
        "before_error_mm": round(float(before_error), 6),
        "dx_mm": round(float(-pose["dx_mm"]), 6),
        "dy_mm": round(float(-pose["dy_mm"]), 6),
        "dtheta_deg": round(float(-pose["dtheta_deg"]), 6),
        "after_error_mm": round(float(after_state["position_error_mm"]), 6),
        "decision": decision_to_upper(decision),
    }


def draw_text_block(canvas, lines, origin, line_height=34, color=(30, 30, 30), scale=0.8, thickness=2):
    x, y = origin
    for line in lines:
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        y += line_height


def wrap_json_lines(payload, width: int = 38):
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    wrapped = []
    for line in text.splitlines():
        chunks = textwrap.wrap(line, width=width, drop_whitespace=False) or [""]
        wrapped.extend(chunks)
    return wrapped


def create_summary_board(
    project_root: str,
    sample_result,
    summary,
    compact_command,
    results_dir: str | None = None,
    board_name: str = "virtual_closed_loop_summary.png",
    title: str = "TS-FlyAlign Virtual Closed-Loop Demo",
):
    if results_dir is None:
        results_dir = os.path.join(project_root, "data", "results", "control_loop_demo")
    board_path = os.path.join(results_dir, board_name)
    sample_vis_path = os.path.join(results_dir, f"{sample_result['image_name'][:-4]}_vis.png")
    sample_vis = imread_chinese(sample_vis_path)
    if sample_vis is None:
        return

    board = np.full((960, 1800, 3), 246, dtype=np.uint8)
    cv2.rectangle(board, (40, 40), (1760, 130), (35, 49, 91), -1)
    draw_text_block(
        board,
        [title, "Vision -> Command -> Virtual Plant -> Residual"],
        (70, 92),
        line_height=30,
        color=(245, 245, 245),
        scale=1.0,
        thickness=2,
    )

    cv2.rectangle(board, (50, 170), (480, 880), (255, 255, 255), -1)
    cv2.rectangle(board, (50, 170), (480, 880), (215, 215, 215), 2)
    draw_text_block(board, ["Closed-Loop Flow"], (80, 220), scale=0.95, thickness=2)
    flow_boxes = [
        ((95, 270), (435, 335), "1. Input Offset Image"),
        ((95, 375), (435, 440), "2. Detect Mark Points"),
        ((95, 480), (435, 545), "3. Estimate dX / dY / dTheta"),
        ((95, 585), (435, 650), "4. Generate JSON Command"),
        ((95, 690), (435, 755), "5. Apply Virtual Plant"),
        ((95, 795), (435, 860), "6. Report Residual Error"),
    ]
    for idx, (pt1, pt2, label) in enumerate(flow_boxes):
        color = (235, 241, 255) if idx % 2 == 0 else (242, 248, 238)
        cv2.rectangle(board, pt1, pt2, color, -1)
        cv2.rectangle(board, pt1, pt2, (184, 196, 214), 2)
        draw_text_block(board, [label], (pt1[0] + 18, pt1[1] + 40), line_height=28, scale=0.72, thickness=2)
        if idx < len(flow_boxes) - 1:
            x = (pt1[0] + pt2[0]) // 2
            cv2.arrowedLine(board, (x, pt2[1] + 8), (x, flow_boxes[idx + 1][0][1] - 8), (90, 90, 90), 3, tipLength=0.25)

    cv2.rectangle(board, (520, 170), (1185, 880), (255, 255, 255), -1)
    cv2.rectangle(board, (520, 170), (1185, 880), (215, 215, 215), 2)
    draw_text_block(board, ["Sample Alignment View"], (550, 220), scale=0.95, thickness=2)
    display_h, display_w = 560, 600
    resized = cv2.resize(sample_vis, (display_w, display_h), interpolation=cv2.INTER_AREA)
    board[250:250 + display_h, 553:553 + display_w] = resized
    sample_lines = [
        f"Image: {sample_result['image_name']}",
        f"Decision: {decision_to_upper(sample_result['decision'])}",
        f"Before: {sample_result['error_before_mm']:.4f} mm",
        f"After:  {sample_result['error_after_mm']:.4f} mm",
        f"Residual dx/dy: {sample_result['residual_dx_mm']:.4f} / {sample_result['residual_dy_mm']:.4f} mm",
    ]
    draw_text_block(board, sample_lines, (555, 806), line_height=20, scale=0.56, thickness=2)

    cv2.rectangle(board, (1225, 170), (1750, 880), (255, 255, 255), -1)
    cv2.rectangle(board, (1225, 170), (1750, 880), (215, 215, 215), 2)
    draw_text_block(board, ["Compact Control JSON"], (1255, 220), scale=0.95, thickness=2)
    json_lines = wrap_json_lines(compact_command, width=34)
    draw_text_block(board, json_lines[:24], (1255, 270), line_height=24, scale=0.58, thickness=1)

    cv2.rectangle(board, (50, 900), (1750, 935), (229, 236, 247), -1)
    cv2.rectangle(board, (50, 900), (1750, 935), (200, 208, 222), 1)
    bottom_line = (
        f"Batch mean before: {summary['statistics']['error_before_mean_mm']:.4f} mm   |   "
        f"Batch mean after: {summary['statistics']['error_after_mean_mm']:.4f} mm   |   "
        f"Improvement: {summary['statistics']['improvement_percent']:.2f}%   |   "
        f"Virtual plant: gain={summary['virtual_plant']['servo_gain']:.2f}, "
        f"quant={summary['virtual_plant']['command_quantization_mm']:.3f} mm / "
        f"{summary['virtual_plant']['command_quantization_deg']:.3f} deg"
    )
    draw_text_block(board, [bottom_line], (75, 924), line_height=24, scale=0.58, thickness=2)

    executed_improvement = summary["statistics"].get("executed_improvement_percent", "")
    if executed_improvement != "":
        executed_line = (
            f"Executed-only: {summary['statistics']['executed_error_before_mean_mm']:.4f} -> "
            f"{summary['statistics']['executed_error_after_mean_mm']:.4f} mm, "
            f"improvement={float(executed_improvement):.2f}%"
        )
        cv2.putText(board, executed_line, (75, 954), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (35, 35, 35), 1, cv2.LINE_AA)

    ext = os.path.splitext(board_path)[1]
    ok, encoded = cv2.imencode(ext, board)
    if ok:
        with open(board_path, "wb") as handle:
            handle.write(encoded.tobytes())


def run_policy_pass(project_root: str, policy_name: str, policy, image_files, labels, test_images_dir: str, template_path: str):
    root_results_dir = os.path.join(project_root, "data", "results", "control_loop_demo")
    results_dir = os.path.join(root_results_dir, policy_name)
    os.makedirs(results_dir, exist_ok=True)

    print(
        f"Decision policy [{policy_name}]: {policy.get('source', policy_name)} "
        f"(execute>={float(policy['execute_threshold']):.3f}, recapture>={float(policy['recapture_threshold']):.3f})"
    )

    demo_results = []
    first_command = None
    for image_name in image_files:
        image_path = os.path.join(test_images_dir, image_name)
        gt = labels[image_name]
        detection = detect_marks_in_image(image_path, template_path, (180, 180), return_details=True)
        if not detection["success"]:
            print(f"[WARN] Detection failed for {image_name}")
            continue

        pose = estimate_pose(detection["marks"])
        pose["mark_reprojection_error_px"] = float(
            np.mean(
                np.linalg.norm(
                    np.asarray([[mark["x_px"], mark["y_px"]] for mark in detection["marks"]], dtype=np.float32)
                    - np.asarray(gt["gt_marks"], dtype=np.float32),
                    axis=1,
                )
            )
        )
        decision, status, decision_reason = decide_control_action(detection, pose, policy)
        virtual_command = build_virtual_command(pose, decision)
        after_state = apply_virtual_plant(gt, virtual_command)
        command = build_control_command(image_name, gt, detection, pose, decision, status, decision_reason, virtual_command, after_state, policy)
        compact_command = build_compact_control_result(image_name, pose, after_state, decision)
        if first_command is None:
            first_command = compact_command

        initial_error = float(command["before_error_mm"])
        final_error = float(command["after_error_mm"])

        json_path = os.path.join(results_dir, f"{image_name[:-4]}_command.json")
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(command, handle, indent=2, ensure_ascii=False)
        compact_json_path = os.path.join(results_dir, f"{image_name[:-4]}_compact_command.json")
        with open(compact_json_path, "w", encoding="utf-8") as handle:
            json.dump(compact_command, handle, indent=2, ensure_ascii=False)

        image = imread_chinese(image_path)
        vis = image.copy()
        for mark in detection["marks"]:
            cx, cy = int(round(mark["x_px"])), int(round(mark["y_px"]))
            cv2.circle(vis, (cx, cy), 15, (0, 255, 0), 2)
            cv2.putText(vis, f"M{mark['mark_id']}", (cx + 18, cy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        overlay = [
            f"Image: {image_name}",
            f"Quality: {detection['quality_score']:.3f}",
            f"Decision: {decision}",
            f"Measure dx/dy/dtheta: {pose['dx_mm']:.4f}, {pose['dy_mm']:.4f}, {pose['dtheta_deg']:.4f}",
            f"Cmd dx/dy/dtheta: {virtual_command['dx_command_mm']:.4f}, {virtual_command['dy_command_mm']:.4f}, {virtual_command['dtheta_command_deg']:.4f}",
            f"Before/After(mm): {initial_error:.4f} -> {final_error:.4f}",
            f"Rigid residual px: {pose['rigid_residual_px']:.4f}",
        ]
        y = 28
        for line in overlay:
            cv2.putText(vis, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            y += 24

        vis_path = os.path.join(results_dir, f"{image_name[:-4]}_vis.png")
        ext = os.path.splitext(vis_path)[1]
        ok, encoded = cv2.imencode(ext, vis)
        if ok:
            with open(vis_path, "wb") as handle:
                handle.write(encoded.tobytes())

        demo_results.append(
            {
                "image_name": image_name,
                "quality_score": round(float(detection["quality_score"]), 6),
                "decision": decision,
                "status": status,
                "decision_reason": decision_reason,
                "error_before_mm": round(initial_error, 6),
                "error_after_mm": round(final_error, 6),
                "command_dx_mm": round(float(virtual_command["dx_command_mm"]), 6),
                "command_dy_mm": round(float(virtual_command["dy_command_mm"]), 6),
                "command_dtheta_deg": round(float(virtual_command["dtheta_command_deg"]), 6),
                "residual_dx_mm": round(float(after_state["dx_mm"]), 6),
                "residual_dy_mm": round(float(after_state["dy_mm"]), 6),
                "residual_dtheta_deg": round(float(after_state["dtheta_deg"]), 6),
                "rigid_residual_px": round(float(pose["rigid_residual_px"]), 6),
                "mark_reprojection_error_px": round(float(pose["mark_reprojection_error_px"]), 6),
            }
        )

        print(
            f"{image_name}: quality={detection['quality_score']:.3f}, decision={decision}, "
            f"before={initial_error:.4f}mm, after={final_error:.4f}mm"
        )

    if not demo_results:
        print("[ERROR] No demo result generated")
        return

    before = np.asarray([row["error_before_mm"] for row in demo_results], dtype=np.float32)
    after = np.asarray([row["error_after_mm"] for row in demo_results], dtype=np.float32)
    improvement = float((1.0 - after.mean() / max(before.mean(), 1e-6)) * 100.0)
    executed_results = [row for row in demo_results if row["decision"] == "execute_compensation"]
    if executed_results:
        executed_before = np.asarray([row["error_before_mm"] for row in executed_results], dtype=np.float32)
        executed_after = np.asarray([row["error_after_mm"] for row in executed_results], dtype=np.float32)
        executed_improvement = float((1.0 - executed_after.mean() / max(executed_before.mean(), 1e-6)) * 100.0)
        executed_stats = {
            "executed_count": len(executed_results),
            "executed_error_before_mean_mm": round(float(executed_before.mean()), 6),
            "executed_error_after_mean_mm": round(float(executed_after.mean()), 6),
            "executed_improvement_percent": round(executed_improvement, 4),
        }
    else:
        executed_stats = {
            "executed_count": 0,
            "executed_error_before_mean_mm": "",
            "executed_error_after_mean_mm": "",
            "executed_improvement_percent": "",
        }
    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        "command": "BATCH_VIRTUAL_CLOSED_LOOP_SUMMARY",
        "policy_name": policy_name,
        "total_images": len(demo_results),
        "statistics": {
            "error_before_mean_mm": round(float(before.mean()), 6),
            "error_before_std_mm": round(float(before.std()), 6),
            "error_after_mean_mm": round(float(after.mean()), 6),
            "error_after_std_mm": round(float(after.std()), 6),
            "improvement_percent": round(improvement, 4),
            **executed_stats,
        },
        "virtual_plant": {
            "servo_gain": VIRTUAL_SERVO_GAIN,
            "command_quantization_mm": COMMAND_QUANTIZATION_MM,
            "command_quantization_deg": COMMAND_QUANTIZATION_DEG,
        },
        "decision_policy": {
            "source": str(policy.get("source", "baseline_policy")),
            "execute_threshold": round(float(policy["execute_threshold"]), 6),
            "recapture_threshold": round(float(policy["recapture_threshold"]), 6),
            "translation_alarm_mm": round(float(policy.get("translation_alarm_mm", TRANSLATION_ALARM_MM)), 6),
            "rotation_alarm_deg": round(float(policy.get("rotation_alarm_deg", ROTATION_ALARM_DEG)), 6),
        },
        "results": demo_results,
    }
    summary_path = os.path.join(results_dir, "control_loop_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    example_path = os.path.join(project_root, "data", "results", f"control_command_example_{policy_name}.json")
    with open(example_path, "w", encoding="utf-8") as handle:
        json.dump(first_command, handle, indent=2, ensure_ascii=False)

    if policy_name == "calibrated":
        legacy_example_path = os.path.join(project_root, "data", "results", "control_command_example.json")
        with open(legacy_example_path, "w", encoding="utf-8") as handle:
            json.dump(first_command, handle, indent=2, ensure_ascii=False)
        legacy_summary_path = os.path.join(root_results_dir, "control_loop_summary.json")
        with open(legacy_summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)

    sample_result = min(demo_results, key=lambda item: item["error_after_mm"])
    sample_compact_path = os.path.join(results_dir, f"{sample_result['image_name'][:-4]}_compact_command.json")
    with open(sample_compact_path, "r", encoding="utf-8") as handle:
        sample_compact_command = json.load(handle)
    create_summary_board(
        project_root,
        sample_result,
        summary,
        sample_compact_command,
        results_dir=results_dir,
        board_name=f"virtual_closed_loop_{policy_name}_summary.png",
        title=f"TS-FlyAlign {policy_name.title()} Closed-Loop Demo",
    )

    print("\n" + "=" * 76)
    print(f"Policy: {policy_name}")
    print(f"Processed {len(demo_results)} images")
    print(f"Error before mean: {before.mean():.4f} mm")
    print(f"Error after mean:  {after.mean():.4f} mm")
    print(f"Improvement:       {improvement:.2f}%")
    if executed_results:
        print(f"Executed-only before mean: {executed_before.mean():.4f} mm")
        print(f"Executed-only after mean:  {executed_after.mean():.4f} mm")
        print(f"Executed-only improvement: {executed_improvement:.2f}%")
    print(f"Results saved to:  {results_dir}")
    print("=" * 76)
    return summary


def run_control_loop_demo():
    print("=" * 76)
    print("TS-FlyAlign Control Loop Demo")
    print("=" * 76)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    test_images_dir = os.path.join(project_root, "data", "synthetic", "images")
    labels_path = os.path.join(project_root, "data", "synthetic", "labels_gt.csv")
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")

    labels = load_synthetic_labels(labels_path)
    image_files = sorted([name for name in os.listdir(test_images_dir) if name.endswith(".png")])[:5]
    baseline_policy = default_policy()
    calibrated_policy = load_policy(os.path.join(project_root, "data", "results"))

    baseline_summary = run_policy_pass(project_root, "baseline", baseline_policy, image_files, labels, test_images_dir, template_path)
    calibrated_summary = run_policy_pass(project_root, "calibrated", calibrated_policy, image_files, labels, test_images_dir, template_path)

    comparison = {
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        "purpose": "baseline proves compensation; calibrated proves safety blocking",
        "baseline": baseline_summary["statistics"],
        "calibrated": calibrated_summary["statistics"],
        "interpretation": (
            "calibrated non-execution is a safety decision when evidence is insufficient, "
            "not a compensation failure"
        ),
    }
    comparison_path = os.path.join(project_root, "data", "results", "control_loop_demo", "control_loop_policy_comparison.json")
    with open(comparison_path, "w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, ensure_ascii=False)
    print(f"Policy comparison saved to: {comparison_path}")


if __name__ == "__main__":
    run_control_loop_demo()
