"""
TS-FlyAlign - One-Click Reproduction Script
一键复现当前仓库的主要结果。

Run:
    python run_all.py
"""

import os
import sys
import subprocess
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = script_dir
os.chdir(project_root)


def print_step(step_num, total, title, description=""):
    print(f"\n{'='*70}")
    print(f"[{step_num}/{total}] {title}")
    if description:
        print(f"  {description}")
    print('='*70)


def run_script(script_path, description=""):
    rel_path = os.path.relpath(script_path, project_root)
    print(f"\n>>> Running: {rel_path}")
    if description:
        print(f"    {description}")

    start = time.time()
    result = subprocess.run([sys.executable, script_path], capture_output=False)
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"[OK] Completed in {elapsed:.1f}s")
        return True
    else:
        print(f"[FAIL] Failed (exit code {result.returncode})")
        return False


def main():
    print(f"\n{'='*70}")
    print("  TS-FlyAlign - One-Click Reproduction")
    print("  Vision Alignment Algorithm Simulation Verification")
    print("="*70)
    print(f"\nProject root: {project_root}\n")

    total_steps = 11
    results = {}

    # Step 1: Generate Template
    print_step(1, total_steps, "Step 1: Generate Template",
              "Generate standard carrier template image")
    results['template'] = run_script(
        os.path.join(project_root, 'src', 'generate_template.py'),
        "Generate carrier_template.png"
    )

    # Step 2: Generate Synthetic Data
    print_step(2, total_steps, "Step 2: Generate Synthetic Data",
              "Generate 100 synthetic offset images for baseline test")
    results['synthetic'] = run_script(
        os.path.join(project_root, 'src', 'generate_synthetic_data.py'),
        "Generate data/synthetic/images/*.png and labels_gt.csv"
    )

    # Step 3: Generate Robustness Data
    print_step(3, total_steps, "Step 3: Generate Robustness Data",
              "Generate 6 perturbation types x 200 images = 1200 total")
    results['robustness_data'] = run_script(
        os.path.join(project_root, 'src', 'generate_robustness_data.py'),
        "Generate data/robustness/{clean,illumination,noise,blur,occlusion,perspective}/"
    )

    # Step 4: Generate Decision Anomaly Data
    print_step(4, total_steps, "Step 4: Generate Decision Anomaly Data",
              "Generate synthetic anomaly samples for safety-decision calibration")
    results['decision_anomaly_data'] = run_script(
        os.path.join(project_root, 'src', 'generate_decision_anomaly_data.py'),
        "Generate data/decision_anomaly/{loading_shift,rotation,mark_damage}/"
    )

    # Step 5: Ablation Study
    print_step(5, total_steps, "Step 5: Ablation Study",
              "Compare template-only top3 vs geometry detector + SVD")
    results['ablation'] = run_script(
        os.path.join(project_root, 'src', 'ablation_study.py'),
        "Compare: Original template matching -> Center correction -> SVD geometric constraint"
    )

    # Step 6: Robustness Evaluation
    print_step(6, total_steps, "Step 6: Robustness Evaluation",
              "Evaluate detection rate and position error under 6 perturbations")
    results['robustness_eval'] = run_script(
        os.path.join(project_root, 'src', 'evaluate_robustness.py'),
        "Output: data/results/robustness_summary.csv"
    )

    # Step 7: Decision Quality Evaluation
    print_step(7, total_steps, "Step 7: Decision Quality Evaluation",
              "Calibrate Q thresholds and evaluate unsafe-execution risk")
    results['decision_quality'] = run_script(
        os.path.join(project_root, 'src', 'evaluate_decision_quality.py'),
        "Output: decision_quality_summary.csv and decision_threshold_recommendation.json"
    )

    # Step 8: Flying Shot Simulation
    print_step(8, total_steps, "Step 8: Flying Shot Simulation",
              "Run timing-aware Monte Carlo compensation simulation")
    results['flying_shot'] = run_script(
        os.path.join(project_root, 'src', 'simulate_flying_shot.py'),
        "Output: Compensation error distribution at different velocities"
    )

    # Step 9: Control Loop Demo
    print_step(9, total_steps, "Step 9: Control Loop Demo",
              "Demonstrate calibrated virtual control loop: GT -> measurement -> decision -> command")
    results['control_demo'] = run_script(
        os.path.join(project_root, 'src', 'demo_control_loop.py'),
        "Output: data/results/control_loop_demo/*.json and *_vis.png"
    )

    # Step 10: Runtime Benchmark
    print_step(10, total_steps, "Step 10: Runtime Benchmark",
              "Measure detect_only / pose_only / end_to_end in ms/frame")
    results['benchmark'] = run_script(
        os.path.join(project_root, 'src', 'runtime_benchmark.py'),
        "Output: data/results/runtime_benchmark.csv"
    )

    # Step 11: SafeVisionTwin Digital Twin
    print_step(11, total_steps, "Step 11: SafeVisionTwin Digital Twin",
              "Build frame_state, frame_log, demo frames and visual twin report")
    results['digital_twin'] = run_script(
        os.path.join(project_root, 'visual_twin_dashboard.py'),
        "Run with python entrypoint to generate data/results/digital_twin/*"
    )

    # Summary
    print(f"\n{'='*70}")
    print("  REPRODUCTION SUMMARY")
    print("="*70)
    print()

    all_passed = True
    for name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status}  {name}")
        if not passed:
            all_passed = False

    print(f"\n{'='*70}")
    if all_passed:
        print("All steps completed successfully!")
        print("\nResults saved to:")
        print("  - data/results/ablation_study.csv")
        print("  - data/results/robustness_summary.csv")
        print("  - data/results/decision_quality_summary.csv")
        print("  - data/results/decision_threshold_recommendation.json")
        print("  - data/results/runtime_benchmark.csv")
        print("  - data/results/control_loop_demo/")
        print("  - data/results/digital_twin/")
    else:
        print("Some steps failed. Check output above for details.")
    print(f"{'='*70}\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
