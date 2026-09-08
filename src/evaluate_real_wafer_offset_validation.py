"""
Real wafer center-offset validation.

This script turns the real wafer/die detection results into a defensible
"center offset validation" experiment:

1. Per-image die-to-stage offset vector and radius
2. Decision counts under baseline and real-photo policies
3. Repeatability over short burst captures
4. PPT-ready validation figure and summary JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alignment_common import ensure_parent


def read_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_capture_time_seconds(name: str) -> float | None:
    match = re.search(r"img(\d{2})-(\d{2})-(\d{2})-(\d{3})", name)
    if not match:
        return None
    hour, minute, second, millis = [int(value) for value in match.groups()]
    return float(timedelta(hours=hour, minutes=minute, seconds=second, milliseconds=millis).total_seconds())


def assign_burst_groups(rows: List[Dict[str, str]], max_gap_s: float = 2.2) -> List[int]:
    groups: List[int] = []
    last_time = None
    group_id = 0
    for row in rows:
        current_time = parse_capture_time_seconds(row["image_name"])
        if last_time is not None and current_time is not None and current_time - last_time > max_gap_s:
            group_id += 1
        groups.append(group_id)
        last_time = current_time
    return groups


def build_validation_rows(rows: List[Dict[str, str]]) -> List[Dict[str, object]]:
    groups = assign_burst_groups(rows)
    output: List[Dict[str, object]] = []
    for index, (row, group_id) in enumerate(zip(rows, groups), start=1):
        offset_x = float(row["die_to_stage_offset_x_px"])
        offset_y = float(row["die_to_stage_offset_y_px"])
        radius = float(row["die_to_stage_offset_radius_px"])
        output.append(
            {
                "image_index": index,
                "image_name": row["image_name"],
                "burst_group": group_id,
                "die_center_x_px": float(row["die_center_x_px"]),
                "die_center_y_px": float(row["die_center_y_px"]),
                "stage_center_x_px": float(row["stage_center_x_px"]),
                "stage_center_y_px": float(row["stage_center_y_px"]),
                "offset_x_px": offset_x,
                "offset_y_px": offset_y,
                "offset_radius_px": radius,
                "quality_score": float(row["quality_score"]),
                "baseline_decision": row.get("baseline_decision", ""),
                "real_photo_decision": row.get("decision", ""),
            }
        )
    return output


def summarize(rows: List[Dict[str, object]]) -> Dict[str, object]:
    offsets = np.array([[row["offset_x_px"], row["offset_y_px"]] for row in rows], dtype=np.float32)
    radius = np.array([row["offset_radius_px"] for row in rows], dtype=np.float32)
    quality = np.array([row["quality_score"] for row in rows], dtype=np.float32)
    baseline_counts = {
        name: sum(1 for row in rows if row["baseline_decision"] == name)
        for name in ("execute_compensation", "slowdown_recapture", "alarm_no_compensation")
    }
    real_counts = {
        name: sum(1 for row in rows if row["real_photo_decision"] == name)
        for name in ("execute_compensation", "slowdown_recapture", "alarm_no_compensation")
    }

    group_summaries = []
    for group_id in sorted({int(row["burst_group"]) for row in rows}):
        group_rows = [row for row in rows if int(row["burst_group"]) == group_id]
        if len(group_rows) < 2:
            continue
        gx = np.array([row["offset_x_px"] for row in group_rows], dtype=np.float32)
        gy = np.array([row["offset_y_px"] for row in group_rows], dtype=np.float32)
        gr = np.array([row["offset_radius_px"] for row in group_rows], dtype=np.float32)
        group_summaries.append(
            {
                "burst_group": group_id,
                "num_frames": len(group_rows),
                "offset_x_std_px": float(gx.std()),
                "offset_y_std_px": float(gy.std()),
                "offset_radius_std_px": float(gr.std()),
                "offset_radius_mean_px": float(gr.mean()),
            }
        )

    repeat_radius_std = np.array([item["offset_radius_std_px"] for item in group_summaries], dtype=np.float32)
    return {
        "num_images": len(rows),
        "offset_x_mean_px": float(offsets[:, 0].mean()),
        "offset_y_mean_px": float(offsets[:, 1].mean()),
        "offset_radius_mean_px": float(radius.mean()),
        "offset_radius_median_px": float(np.median(radius)),
        "offset_radius_p95_px": float(np.percentile(radius, 95)),
        "offset_radius_max_px": float(radius.max()),
        "quality_mean": float(quality.mean()),
        "quality_min": float(quality.min()),
        "quality_max": float(quality.max()),
        "baseline_decision_counts": baseline_counts,
        "real_photo_decision_counts": real_counts,
        "num_repeat_burst_groups": len(group_summaries),
        "repeatability_radius_std_mean_px": float(repeat_radius_std.mean()) if len(repeat_radius_std) else None,
        "repeatability_radius_std_p95_px": float(np.percentile(repeat_radius_std, 95)) if len(repeat_radius_std) else None,
        "burst_group_summaries": group_summaries,
        "validation_scope": "real-image center offset validation, not 3-Mark pose GT validation",
    }


def save_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    ensure_parent(str(path))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(rows: List[Dict[str, object]], summary: Dict[str, object], output_path: Path) -> None:
    index = np.array([row["image_index"] for row in rows], dtype=np.int32)
    x = np.array([row["offset_x_px"] for row in rows], dtype=np.float32)
    y = np.array([row["offset_y_px"] for row in rows], dtype=np.float32)
    r = np.array([row["offset_radius_px"] for row in rows], dtype=np.float32)
    q = np.array([row["quality_score"] for row in rows], dtype=np.float32)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), constrained_layout=True)
    scatter = axes[0, 0].scatter(x, y, c=index, cmap="viridis", s=72)
    axes[0, 0].axhline(0, color="#94a3b8", linewidth=1)
    axes[0, 0].axvline(0, color="#94a3b8", linewidth=1)
    axes[0, 0].set_title("Die-to-Stage Offset Vector")
    axes[0, 0].set_xlabel("offset_x (px)")
    axes[0, 0].set_ylabel("offset_y (px)")
    axes[0, 0].grid(True, alpha=0.25)
    fig.colorbar(scatter, ax=axes[0, 0], label="image index")

    axes[0, 1].bar(index, r, color="#1d4ed8")
    axes[0, 1].axhline(summary["offset_radius_mean_px"], color="#dc2626", linestyle="--", label="mean")
    axes[0, 1].set_title("Center Offset Radius")
    axes[0, 1].set_xlabel("image index")
    axes[0, 1].set_ylabel("offset radius (px)")
    axes[0, 1].grid(True, axis="y", alpha=0.25)
    axes[0, 1].legend()

    axes[1, 0].plot(index, q, marker="o", color="#0f766e", linewidth=2)
    axes[1, 0].axhline(0.74, color="#16a34a", linestyle="--", label="real-photo execute")
    axes[1, 0].axhline(0.84, color="#64748b", linestyle=":", label="baseline execute")
    axes[1, 0].set_title("Q Score and Policy Thresholds")
    axes[1, 0].set_xlabel("image index")
    axes[1, 0].set_ylabel("Q")
    axes[1, 0].set_ylim(0.55, 0.9)
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend()

    group_items = summary["burst_group_summaries"]
    if group_items:
        group_ids = [item["burst_group"] for item in group_items]
        group_std = [item["offset_radius_std_px"] for item in group_items]
        axes[1, 1].bar(group_ids, group_std, color="#7c3aed")
    axes[1, 1].set_title("Burst Repeatability")
    axes[1, 1].set_xlabel("burst group")
    axes[1, 1].set_ylabel("offset radius std (px)")
    axes[1, 1].grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Real Wafer Center Offset Validation | "
        f"N={summary['num_images']} | mean={summary['offset_radius_mean_px']:.1f}px | "
        f"P95={summary['offset_radius_p95_px']:.1f}px",
        fontsize=14,
        fontweight="bold",
    )
    ensure_parent(str(output_path))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--result-csv",
        default=str(project_root / "data" / "results" / "real_wafer_validation" / "real_wafer_detection_results.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "data" / "results" / "real_wafer_validation"),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    rows = build_validation_rows(read_rows(Path(args.result_csv)))
    summary = summarize(rows)

    csv_path = output_dir / "real_wafer_offset_validation.csv"
    summary_path = output_dir / "real_wafer_offset_validation_summary.json"
    fig_path = output_dir / "real_wafer_offset_validation.png"
    save_csv(csv_path, rows)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    save_figure(rows, summary, fig_path)

    print("=" * 72)
    print("Real wafer center offset validation")
    print("=" * 72)
    print(f"Images: {summary['num_images']}")
    print(f"Mean offset radius: {summary['offset_radius_mean_px']:.3f} px")
    print(f"P95 offset radius: {summary['offset_radius_p95_px']:.3f} px")
    print(f"Real-photo decisions: {summary['real_photo_decision_counts']}")
    print(f"Repeat burst groups: {summary['num_repeat_burst_groups']}")
    print(f"Repeatability radius std mean: {summary['repeatability_radius_std_mean_px']}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
