"""
TS-FlyAlign - Flying shot compensation simulation.
"""

from __future__ import annotations

import json
import os

import numpy as np

from alignment_common import get_rng, read_csv_rows, write_csv


def compute_flying_compensation(vx, vy, t_exp, t_trigger, t_process, t_comm, dx_vision, dy_vision):
    t_delay = t_trigger + t_process + t_comm
    t_center = t_exp / 2.0 + t_delay
    return {
        "dx_comp_mm": dx_vision + vx * t_center / 1000.0,
        "dy_comp_mm": dy_vision + vy * t_center / 1000.0,
        "t_center_ms": t_center,
        "t_delay_ms": t_delay,
        "t_total_ms": t_delay + t_exp,
    }


def load_static_error_distribution(results_dir: str):
    rows = read_csv_rows(os.path.join(results_dir, "evaluation_results.csv"))
    rigid_rows = [row for row in rows if row["detection_success"] == "True" or row["detection_success"] == "1"]
    err_x = np.asarray([float(row["error_x_mm"]) for row in rigid_rows if row["error_x_mm"] != ""], dtype=np.float32)
    err_y = np.asarray([float(row["error_y_mm"]) for row in rigid_rows if row["error_y_mm"] != ""], dtype=np.float32)
    return {
        "err_x_mean": float(err_x.mean()),
        "err_x_std": float(err_x.std()),
        "err_y_mean": float(err_y.mean()),
        "err_y_std": float(err_y.std()),
    }


def simulate_velocity_test(
    base_error_distribution,
    velocities,
    t_exp=2.0,
    t_trigger=1.0,
    t_process=50.0,
    t_comm=5.0,
    trigger_jitter_sigma=0.10,
    process_jitter_sigma=0.25,
    speed_error_ratio=0.02,
    n_monte_carlo=2000,
):
    rng = get_rng("synthetic")
    results = []
    assumptions = {
        "t_exp_ms": t_exp,
        "t_trigger_ms": t_trigger,
        "t_process_ms": t_process,
        "t_comm_ms": t_comm,
        "trigger_jitter_sigma_ms": trigger_jitter_sigma,
        "process_jitter_sigma_ms": process_jitter_sigma,
        "speed_error_ratio": speed_error_ratio,
        "samples": n_monte_carlo,
    }

    static_sigma = max(base_error_distribution["err_x_std"], 0.003)
    static_abs_bias = base_error_distribution["err_x_mean"]

    for velocity in velocities:
        analytic = compute_flying_compensation(velocity, 0.0, t_exp, t_trigger, t_process, t_comm, 0.0, 0.0)
        nominal_motion_mm = velocity * analytic["t_center_ms"] / 1000.0
        uncompensated_error_mm = nominal_motion_mm + static_abs_bias
        residuals = []

        for _ in range(n_monte_carlo):
            vision_noise = rng.normal(0.0, static_sigma)
            trigger_jitter = rng.normal(0.0, trigger_jitter_sigma)
            process_jitter = rng.normal(0.0, process_jitter_sigma)
            estimated_speed = velocity * (1.0 + rng.normal(0.0, speed_error_ratio))

            true_delay = analytic["t_center_ms"] + trigger_jitter + process_jitter
            true_required_compensation = velocity * true_delay / 1000.0
            measured_required_compensation = true_required_compensation + vision_noise
            commanded_compensation = estimated_speed * analytic["t_center_ms"] / 1000.0 + vision_noise
            residual = abs(true_required_compensation - commanded_compensation)
            residuals.append(residual)

        residuals_arr = np.asarray(residuals, dtype=np.float32)
        results.append(
            {
                "velocity": velocity,
                "uncompensated_error_mm": round(float(uncompensated_error_mm), 6),
                "analytic_compensation_mm": round(float(nominal_motion_mm), 6),
                "compensated_mean_mm": round(float(residuals_arr.mean()), 6),
                "compensated_p95_mm": round(float(np.percentile(residuals_arr, 95)), 6),
                "improvement_ratio": round(float(uncompensated_error_mm / max(residuals_arr.mean(), 1e-6)), 6),
                "t_center_ms": round(float(analytic["t_center_ms"]), 6),
                "t_total_ms": round(float(analytic["t_total_ms"]), 6),
                "timing_assumptions": json.dumps(assumptions, ensure_ascii=False, separators=(",", ":")),
            }
        )

    return results


def print_flying_shot_results(results):
    print("\n" + "=" * 108)
    print("FLYING SHOT COMPENSATION SIMULATION RESULTS")
    print("=" * 108)
    print(f"{'Velocity':>10} {'Uncomp(mm)':>12} {'MeanResid(mm)':>14} {'P95(mm)':>12} {'Improve':>12} {'tCenter(ms)':>12}")
    print("-" * 108)
    for row in results:
        print(
            f"{row['velocity']:>10.0f} {row['uncompensated_error_mm']:>12.4f} "
            f"{row['compensated_mean_mm']:>14.4f} {row['compensated_p95_mm']:>12.4f} "
            f"{row['improvement_ratio']:>12.2f} {row['t_center_ms']:>12.2f}"
        )
    print("=" * 108)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    results_dir = os.path.join(project_root, "data", "results")

    base_distribution = load_static_error_distribution(results_dir)
    print("Base static error distribution:")
    print(base_distribution)

    velocities = [20, 50, 100, 150]
    results = simulate_velocity_test(base_distribution, velocities)
    print_flying_shot_results(results)

    output_path = os.path.join(results_dir, "flying_shot_results.csv")
    fieldnames = [
        "velocity",
        "uncompensated_error_mm",
        "analytic_compensation_mm",
        "compensated_mean_mm",
        "compensated_p95_mm",
        "improvement_ratio",
        "t_center_ms",
        "t_total_ms",
        "timing_assumptions",
    ]
    write_csv(output_path, fieldnames, results)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
