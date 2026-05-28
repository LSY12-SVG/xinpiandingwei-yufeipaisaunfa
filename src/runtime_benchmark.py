"""
TS-FlyAlign - Runtime benchmark with per-frame timing.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

from alignment_common import imread_chinese, write_csv
from decision_policy import default_policy, final_decision
from detect_mark import (
    GEOMETRY_SCORE_FLOOR,
    _assign_template_order,
    _deduplicate_candidates,
    _extract_template_candidates,
    _extract_threshold_candidates,
    _get_template_context,
    _refine_selected_marks,
    _select_best_triplet,
    detect_marks,
)
from estimate_pose import estimate_pose


def benchmark_single_frame(name, func, frames, warmup=5):
    for frame in frames[:warmup]:
        func(frame)

    timings = []
    for frame in frames:
        start = time.perf_counter()
        func(frame)
        timings.append((time.perf_counter() - start) * 1000.0)

    timings_arr = np.asarray(timings, dtype=np.float32)
    return {
        "module": name,
        "mean_ms_per_frame": float(timings_arr.mean()),
        "std_ms_per_frame": float(timings_arr.std()),
        "p95_ms_per_frame": float(np.percentile(timings_arr, 95)),
        "p99_ms_per_frame": float(np.percentile(timings_arr, 99)),
        "min_ms_per_frame": float(timings_arr.min()),
        "max_ms_per_frame": float(timings_arr.max()),
    }


def _record_stage(timings, name, start):
    timings[name].append((time.perf_counter() - start) * 1000.0)


def benchmark_runtime_breakdown(frames, template_path):
    policy = default_policy()
    stage_timings = {
        "candidate_extraction": [],
        "mark_scoring_refinement": [],
        "pose_decoding": [],
        "q_scoring": [],
        "decision_policy": [],
        "virtual_control_update": [],
    }

    for frame in frames:
        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        template_ctx = _get_template_context(template_path, (180, 180))
        template_patch = template_ctx["patch"]
        expected_area = float(template_ctx["expected_area"])

        start = time.perf_counter()
        threshold_candidates = _extract_threshold_candidates(img_gray, template_patch, expected_area)
        _record_stage(stage_timings, "candidate_extraction", start)

        start = time.perf_counter()
        clarity_score = 0.0
        threshold_ranked = sorted(
            threshold_candidates,
            key=lambda item: (item["template_score"] + item["area_score"] + item["circularity"]),
            reverse=True,
        )
        selected = _select_best_triplet(threshold_ranked, clarity_score)
        all_candidates = threshold_ranked
        if selected is None or selected["scores"]["geometry"] < GEOMETRY_SCORE_FLOOR:
            template_candidates = _extract_template_candidates(img_gray, template_patch)
            all_candidates = _deduplicate_candidates(threshold_ranked + template_candidates)
            all_candidates = sorted(
                all_candidates,
                key=lambda item: (item["template_score"] + item["area_score"] + item["circularity"]),
                reverse=True,
            )
            selected = _select_best_triplet(all_candidates, clarity_score)
        if selected is not None:
            refined_marks = _refine_selected_marks(img_gray, selected["marks"], template_patch, expected_area)
            marks = _assign_template_order(refined_marks)
        else:
            marks = []
        _record_stage(stage_timings, "mark_scoring_refinement", start)

        pose = None
        start = time.perf_counter()
        if marks:
            pose = estimate_pose(marks)
        _record_stage(stage_timings, "pose_decoding", start)

        start = time.perf_counter()
        if selected is not None:
            scores = selected["scores"]
            quality_score = (
                0.4 * float(scores["template_match"])
                + 0.3 * float(scores["geometry"])
                + 0.2 * float(scores["clarity"])
                + 0.1 * float(scores["area_consistency"])
            )
        else:
            quality_score = 0.0
        _record_stage(stage_timings, "q_scoring", start)

        start = time.perf_counter()
        if pose is not None:
            decision, _, _ = final_decision(True, quality_score, pose, policy)
        else:
            decision = "alarm_no_compensation"
        _record_stage(stage_timings, "decision_policy", start)

        start = time.perf_counter()
        if decision == "execute_compensation" and pose is not None:
            _ = {
                "dx_command_mm": round(-float(pose["dx_mm"]), 3),
                "dy_command_mm": round(-float(pose["dy_mm"]), 3),
                "dtheta_command_deg": round(-float(pose["dtheta_deg"]), 3),
            }
        else:
            _ = {"dx_command_mm": 0.0, "dy_command_mm": 0.0, "dtheta_command_deg": 0.0}
        _record_stage(stage_timings, "virtual_control_update", start)

    rows = []
    total_mean = sum(float(np.mean(values)) for values in stage_timings.values() if values)
    for stage, values in stage_timings.items():
        arr = np.asarray(values, dtype=np.float32)
        rows.append(
            {
                "stage": stage,
                "mean_ms_per_frame": float(arr.mean()),
                "p95_ms_per_frame": float(np.percentile(arr, 95)),
                "max_ms_per_frame": float(arr.max()),
                "share_percent": float(arr.mean() / max(total_mean, 1e-9) * 100.0),
            }
        )
    return rows


def run_runtime_benchmark():
    print("=" * 76)
    print("TS-FlyAlign Runtime Benchmark")
    print("=" * 76)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_path = os.path.join(project_root, "data", "template", "carrier_template.png")
    images_dir = os.path.join(project_root, "data", "synthetic", "images")
    image_files = sorted(Path(images_dir).glob("*.png"))[:30]
    frames = [imread_chinese(str(path)) for path in image_files]

    def detect_only(frame):
        return detect_marks(frame, template_path, (180, 180))

    detected_cache = []
    for frame in frames:
        detected_cache.append(detect_only(frame))

    def pose_only(item):
        if item["success"]:
            estimate_pose(item["marks"])

    def end_to_end(frame):
        detection = detect_only(frame)
        if detection["success"]:
            estimate_pose(detection["marks"])

    detect_stats = benchmark_single_frame("detect_only", detect_only, frames)
    pose_stats = benchmark_single_frame("pose_only", pose_only, detected_cache)
    end_to_end_stats = benchmark_single_frame("end_to_end", end_to_end, frames)

    batch_start = time.perf_counter()
    for frame in frames:
        end_to_end(frame)
    batch_total_s = time.perf_counter() - batch_start
    throughput_fps = len(frames) / max(batch_total_s, 1e-9)

    results = [
        detect_stats,
        pose_stats,
        end_to_end_stats,
        {
            "module": "batch_throughput",
            "mean_ms_per_frame": float(batch_total_s * 1000.0 / len(frames)),
            "std_ms_per_frame": 0.0,
            "p95_ms_per_frame": 0.0,
            "p99_ms_per_frame": 0.0,
            "min_ms_per_frame": 0.0,
            "max_ms_per_frame": 0.0,
            "throughput_fps": float(throughput_fps),
        },
    ]
    breakdown_rows = benchmark_runtime_breakdown(frames, template_path)

    print(f"\nUsing {len(frames)} preloaded frames; disk I/O excluded from benchmark.")
    print("-" * 92)
    print("\nRuntime breakdown:")
    print("-" * 92)
    print(f"{'Stage':<28} {'Mean ms/frame':>15} {'P95':>10} {'Share':>10}")
    print("-" * 92)
    for row in breakdown_rows:
        print(
            f"{row['stage']:<28} {row['mean_ms_per_frame']:>15.4f} "
            f"{row['p95_ms_per_frame']:>10.4f} {row['share_percent']:>9.2f}%"
        )
    print("-" * 92)
    print(f"{'Module':<18} {'Mean ms/frame':>15} {'P95':>10} {'P99':>10} {'Min':>10} {'Max':>10}")
    print("-" * 92)
    for row in results[:3]:
        print(
            f"{row['module']:<18} {row['mean_ms_per_frame']:>15.3f} {row['p95_ms_per_frame']:>10.3f} "
            f"{row['p99_ms_per_frame']:>10.3f} {row['min_ms_per_frame']:>10.3f} {row['max_ms_per_frame']:>10.3f}"
        )
    print(
        f"{'batch_throughput':<18} {results[3]['mean_ms_per_frame']:>15.3f} {'-':>10} {'-':>10} {'-':>10} "
        f"{results[3]['throughput_fps']:>10.2f} fps"
    )
    print("-" * 92)

    frame_budget = 50.0
    if end_to_end_stats["mean_ms_per_frame"] <= frame_budget:
        print(f"[OK] end_to_end mean {end_to_end_stats['mean_ms_per_frame']:.2f} ms/frame <= {frame_budget:.1f} ms")
    else:
        print(
            f"[INFO] end_to_end mean {end_to_end_stats['mean_ms_per_frame']:.2f} ms/frame > {frame_budget:.1f} ms; "
            f"detect dominates={detect_stats['mean_ms_per_frame']:.2f} ms/frame"
        )

    results_dir = os.path.join(project_root, "data", "results")
    output_path = os.path.join(results_dir, "runtime_benchmark.csv")
    fieldnames = [
        "module",
        "mean_ms_per_frame",
        "std_ms_per_frame",
        "p95_ms_per_frame",
        "p99_ms_per_frame",
        "min_ms_per_frame",
        "max_ms_per_frame",
        "throughput_fps",
    ]
    for row in results:
        row.setdefault("throughput_fps", "")
    write_csv(output_path, fieldnames, results)
    breakdown_path = os.path.join(results_dir, "runtime_breakdown.csv")
    breakdown_fields = ["stage", "mean_ms_per_frame", "p95_ms_per_frame", "max_ms_per_frame", "share_percent"]
    write_csv(breakdown_path, breakdown_fields, breakdown_rows)
    print(f"Results saved to: {output_path}")
    print(f"Breakdown saved to: {breakdown_path}")
    return results


if __name__ == "__main__":
    run_runtime_benchmark()
