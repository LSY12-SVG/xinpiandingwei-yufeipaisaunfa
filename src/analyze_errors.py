"""
TS-FlyAlign - Error Analysis
分析平移误差是系统性偏差还是随机漂移
"""

import numpy as np
import os
from pathlib import Path

def analyze_errors(results_file):
    """分析误差分布"""
    errors = []
    signed_errors_x = []
    signed_errors_y = []

    with open(results_file, 'r') as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 10:
                dx_gt = float(parts[2])
                dy_gt = float(parts[3])
                dx_pred = float(parts[4])
                dy_pred = float(parts[5])
                err_x = float(parts[7])
                err_y = float(parts[8])

                signed_err_x = dx_pred - dx_gt
                signed_err_y = dy_pred - dy_gt

                errors.append({
                    'name': parts[0],
                    'dx_gt': dx_gt, 'dy_gt': dy_gt,
                    'dx_pred': dx_pred, 'dy_pred': dy_pred,
                    'err_x': err_x, 'err_y': err_y,
                    'signed_err_x': signed_err_x,
                    'signed_err_y': signed_err_y
                })

                signed_errors_x.append(signed_err_x)
                signed_errors_y.append(signed_err_y)

    signed_errors_x = np.array(signed_errors_x)
    signed_errors_y = np.array(signed_errors_y)
    err_x = np.array([e['err_x'] for e in errors])
    err_y = np.array([e['err_y'] for e in errors])

    print("=" * 70)
    print("ERROR ANALYSIS")
    print("=" * 70)

    print("\n1. SIGNED ERROR ANALYSIS (Systematic Bias Check)")
    print("-" * 50)
    mean_signed_x = np.mean(signed_errors_x)
    mean_signed_y = np.mean(signed_errors_y)
    std_signed_x = np.std(signed_errors_x)
    std_signed_y = np.std(signed_errors_y)

    print(f"   Mean signed error X: {mean_signed_x:+.4f} mm (Std: {std_signed_x:.4f})")
    print(f"   Mean signed error Y: {mean_signed_y:+.4f} mm (Std: {std_signed_y:.4f})")

    if abs(mean_signed_x) > 0.3:
        print(f"   >>> X has SYSTEMATIC BIAS of {mean_signed_x:+.4f} mm")
    else:
        print(f"   >>> X appears RANDOM (mean ≈ 0)")

    if abs(mean_signed_y) > 0.3:
        print(f"   >>> Y has SYSTEMATIC BIAS of {mean_signed_y:+.4f} mm")
    else:
        print(f"   >>> Y appears RANDOM (mean ≈ 0)")

    print("\n2. ABSOLUTE ERROR (MAE)")
    print("-" * 50)
    mae_x = np.mean(err_x)
    mae_y = np.mean(err_y)
    print(f"   MAE X: {mae_x:.4f} mm")
    print(f"   MAE Y: {mae_y:.4f} mm")

    print("\n3. ERROR STATISTICS")
    print("-" * 50)
    print(f"   X Error: Mean={np.mean(err_x):.4f}, Std={np.std(err_x):.4f}, "
          f"Min={np.min(err_x):.4f}, Max={np.max(err_x):.4f}")
    print(f"   Y Error: Mean={np.mean(err_y):.4f}, Std={np.std(err_y):.4f}, "
          f"Min={np.min(err_y):.4f}, Max={np.max(err_y):.4f}")

    print("\n4. DIAGNOSIS")
    print("-" * 50)
    if abs(mean_signed_x) > 0.3 and abs(mean_signed_y) > 0.3:
        print("   >>> SYSTEMATIC BIAS detected in BOTH X and Y")
        print("   Likely causes:")
        print("     - Template matching returns top-left corner, not center")
        print("     - Scale factor inconsistency (px/mm conversion)")
        print("     - Y-axis direction mismatch")
        print("     - Rotation center inconsistency")
    elif abs(mean_signed_x) < 0.2 and abs(mean_signed_y) < 0.2:
        print("   >>> NO systematic bias, errors appear random")
        print("   Likely causes:")
        print("     - Mark detection instability")
        print("     - Random noise in synthetic data")
    else:
        print("   >>> MIXED: One axis has bias, other is random")
        if abs(mean_signed_x) > 0.3:
            print(f"     - X has systematic bias: {mean_signed_x:+.4f} mm")
        if abs(mean_signed_y) > 0.3:
            print(f"     - Y has systematic bias: {mean_signed_y:+.4f} mm")

    return errors

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    results_file = os.path.join(project_root, 'data', 'results', 'evaluation_results.csv')

    print(f"Reading results from: {results_file}")
    errors = analyze_errors(results_file)

if __name__ == "__main__":
    main()