"""
TS-FlyAlign - Flying Shot Uncertainty Simulation
添加真实误差源的飞拍补偿仿真

真实误差源包括:
1. 触发延迟抖动 (trigger jitter)
2. 速度估计误差 (speed estimation error)
3. 运动控制延迟 (motion control delay)
4. 视觉测量噪声 (vision measurement noise)
5. 时钟同步误差 (timestamp synchronization error)
"""

import numpy as np
import os


def simulate_trigger_jitter(t_trigger_nominal, jitter_sigma=0.1):
    """
    模拟触发延迟抖动

    参数:
        t_trigger_nominal: 标称触发延迟 (ms)
        jitter_sigma: 抖动标准差 (ms)

    返回:
        t_trigger_actual: 实际触发延迟 (ms)
    """
    return t_trigger_nominal + np.random.normal(0, jitter_sigma)


def simulate_speed_estimation_error(v_true, error_ratio=0.02):
    """
    模拟速度估计误差

    参数:
        v_true: 真实速度 (mm/s)
        error_ratio: 误差比例 (默认2%)

    返回:
        v_estimated: 估计速度 (mm/s)
    """
    return v_true * (1 + np.random.normal(0, error_ratio))


def simulate_motion_delay(t_motion_nominal, jitter_sigma=0.05):
    """
    模拟运动控制延迟

    参数:
        t_motion_nominal: 标称运动延迟 (ms)
        jitter_sigma: 抖动标准差 (ms)

    返回:
        t_motion_actual: 实际运动延迟 (ms)
    """
    return t_motion_nominal + np.random.normal(0, jitter_sigma)


def simulate_vision_noise(base_error, noise_ratio=0.1):
    """
    模拟视觉测量噪声

    参数:
        base_error: 基础误差 (mm)
        noise_ratio: 噪声比例

    返回:
        error_with_noise: 带噪声的误差 (mm)
    """
    return base_error + np.random.normal(0, abs(base_error) * noise_ratio)


def compute_compensated_pose(dx_vision, dy_vision, vx, vy,
                             t_exp=2.0, t_trigger=1.0, t_process=50.0, t_comm=5.0,
                             include_uncertainties=True,
                             trigger_jitter_sigma=0.1,
                             speed_error_ratio=0.02,
                             motion_delay_jitter=0.05,
                             vision_noise_ratio=0.1):
    """
    计算飞拍补偿后的姿态

    参数:
        dx_vision, dy_vision: 视觉测量偏差 (mm)
        vx, vy: 平台运动速度 (mm/s)
        t_exp: 曝光时间 (ms)
        t_trigger: 触发延迟 (ms)
        t_process: 图像处理延迟 (ms)
        t_comm: 通信下发延迟 (ms)
        include_uncertainties: 是否包含不确定误差
        trigger_jitter_sigma: 触发抖动标准差 (ms)
        speed_error_ratio: 速度估计误差比例
        motion_delay_jitter: 运动延迟抖动标准差 (ms)
        vision_noise_ratio: 视觉噪声比例

    返回:
        包含所有参数和结果的字典
    """
    result = {
        'dx_vision': dx_vision,
        'dy_vision': dy_vision,
        'vx_true': vx,
        'vy_true': vy,
        't_exp': t_exp,
        't_trigger_nominal': t_trigger,
        't_process': t_process,
        't_comm': t_comm
    }

    if include_uncertainties:
        # 触发延迟抖动
        t_trigger_actual = simulate_trigger_jitter(t_trigger, trigger_jitter_sigma)
        # 速度估计误差
        vx_est = simulate_speed_estimation_error(vx, speed_error_ratio)
        vy_est = simulate_speed_estimation_error(vy, speed_error_ratio)
        # 运动控制延迟
        t_motion_actual = simulate_motion_delay(0, motion_delay_jitter)  # 假设已包含在t_process中

        # 总延迟时间
        t_delay = t_trigger_actual + t_process + t_comm
        # 曝光中心时刻的延迟
        t_center = t_exp / 2 + t_delay

        # 视觉测量噪声
        dx_vision_noisy = simulate_vision_noise(dx_vision, vision_noise_ratio)
        dy_vision_noisy = simulate_vision_noise(dy_vision, vision_noise_ratio)

        # 补偿量计算 (使用估计速度 × 实际延迟)
        dx_compensation = vx_est * t_center / 1000
        dy_compensation = vy_est * t_center / 1000

        # 最终补偿后的姿态
        dx_final = dx_vision_noisy + dx_compensation
        dy_final = dy_vision_noisy + dy_compensation

        result.update({
            't_trigger_actual': t_trigger_actual,
            'vx_estimated': vx_est,
            'vy_estimated': vy_est,
            't_delay': t_delay,
            't_center': t_center,
            'dx_vision_noisy': dx_vision_noisy,
            'dy_vision_noisy': dy_vision_noisy,
            'dx_compensation': dx_compensation,
            'dy_compensation': dy_compensation,
            'dx_final': dx_final,
            'dy_final': dy_final,
            'dx_error': abs(dx_final - dx_vision),
            'dy_error': abs(dy_final - dy_vision)
        })
    else:
        # 无不确定性时的理想情况
        t_delay = t_trigger + t_process + t_comm
        t_center = t_exp / 2 + t_delay

        dx_compensation = vx * t_center / 1000
        dy_compensation = vy * t_center / 1000

        dx_final = dx_vision + dx_compensation
        dy_final = dy_vision + dy_compensation

        result.update({
            't_trigger_actual': t_trigger,
            'vx_estimated': vx,
            'vy_estimated': vy,
            't_delay': t_delay,
            't_center': t_center,
            'dx_vision_noisy': dx_vision,
            'dy_vision_noisy': dy_vision,
            'dx_compensation': dx_compensation,
            'dy_compensation': dy_compensation,
            'dx_final': dx_final,
            'dy_final': dy_final,
            'dx_error': 0.0,
            'dy_error': 0.0
        })

    return result


def run_monte_carlo_simulation(base_error_x, base_error_y, vx, vy,
                               n_samples=1000,
                               t_exp=2.0, t_trigger=1.0, t_process=50.0, t_comm=5.0,
                               **uncertainty_params):
    """
    运行Monte Carlo仿真评估不确定性影响

    参数:
        base_error_x, base_error_y: 基础视觉误差 (mm)
        vx, vy: 平台运动速度 (mm/s)
        n_samples: 仿真样本数
        **uncertainty_params: 不确定性参数

    返回:
        results: 统计结果字典
    """
    dx_finals = []
    dy_finals = []
    dx_errors = []
    dy_errors = []

    for _ in range(n_samples):
        result = compute_compensated_pose(
            base_error_x, base_error_y, vx, vy,
            t_exp=t_exp, t_trigger=t_trigger, t_process=t_process, t_comm=t_comm,
            include_uncertainties=True, **uncertainty_params
        )
        dx_finals.append(result['dx_final'])
        dy_finals.append(result['dy_final'])
        dx_errors.append(result['dx_error'])
        dy_errors.append(result['dy_error'])

    dx_finals = np.array(dx_finals)
    dy_finals = np.array(dy_finals)
    dx_errors = np.array(dx_errors)
    dy_errors = np.array(dy_errors)

    # 计算统计指标
    results = {
        'n_samples': n_samples,
        'dx_final_mean': np.mean(dx_finals),
        'dx_final_std': np.std(dx_finals),
        'dx_final_p95': np.percentile(dx_finals, 95),
        'dx_final_p99': np.percentile(dx_finals, 99),
        'dy_final_mean': np.mean(dy_finals),
        'dy_final_std': np.std(dy_finals),
        'dy_final_p95': np.percentile(dy_finals, 95),
        'dy_final_p99': np.percentile(dy_finals, 99),
        'position_error_mean': np.mean(np.sqrt(dx_errors**2 + dy_errors**2)),
        'position_error_p95': np.percentile(np.sqrt(dx_errors**2 + dy_errors**2), 95),
        'position_error_max': np.max(np.sqrt(dx_errors**2 + dy_errors**2))
    }

    return results


def compare_velocities_with_uncertainty(base_errors, velocities,
                                       n_samples=500,
                                       t_exp=2.0, t_trigger=1.0, t_process=50.0, t_comm=5.0,
                                       **uncertainty_params):
    """
    比较不同速度下的补偿效果(含不确定性)

    参数:
        base_errors: 基础误差字典
        velocities: 速度列表 (mm/s)
        n_samples: Monte Carlo样本数
        **uncertainty_params: 不确定性参数

    返回:
        comparison_results: 比较结果列表
    """
    vision_error_x = base_errors.get('clean', {}).get('dx_mean', 0.05)
    vision_error_y = base_errors.get('clean', {}).get('dy_mean', 0.05)

    comparison_results = []

    for v in velocities:
        # 无补偿时的误差 (仅视觉测量 + 运动误差)
        motion_error = v * (t_trigger + t_process + t_comm + t_exp) / 1000
        uncompensated_error = np.sqrt(vision_error_x**2 + vision_error_y**2) + motion_error

        # Monte Carlo仿真
        mc_results = run_monte_carlo_simulation(
            vision_error_x, vision_error_y, v, 0,
            n_samples=n_samples,
            t_exp=t_exp, t_trigger=t_trigger, t_process=t_process, t_comm=t_comm,
            **uncertainty_params
        )

        # 理想补偿 (无不确定性)
        ideal_result = compute_compensated_pose(
            vision_error_x, vision_error_y, v, 0,
            t_exp=t_exp, t_trigger=t_trigger, t_process=t_process, t_comm=t_comm,
            include_uncertainties=False
        )

        comparison_results.append({
            'velocity': v,
            'motion_error': motion_error,
            'uncompensated_error': uncompensated_error,
            'ideal_compensated_x': ideal_result['dx_final'],
            'ideal_compensated_y': ideal_result['dy_final'],
            'mc_final_x_mean': mc_results['dx_final_mean'],
            'mc_final_x_std': mc_results['dx_final_std'],
            'mc_final_y_mean': mc_results['dy_final_mean'],
            'mc_final_y_std': mc_results['dy_final_std'],
            'position_error_mean': mc_results['position_error_mean'],
            'position_error_p95': mc_results['position_error_p95'],
            'position_error_max': mc_results['position_error_max']
        })

    return comparison_results


def print_comparison_results(results):
    """打印比较结果"""
    print("\n" + "=" * 110)
    print("FLYING SHOT COMPENSATION WITH UNCERTAINTY ANALYSIS")
    print("=" * 110)
    print(f"{'Velocity':>8} {'Motion Err':>12} {'Uncomp Err':>12} {'Ideal DX':>12} "
          f"{'MC DX Mean':>12} {'MC DX Std':>12} {'Err P95':>12} {'Err Max':>12}")
    print(f"{'(mm/s)':>8} {'(mm)':>12} {'(mm)':>12} {'(mm)':>12} "
          f"{'(mm)':>12} {'(mm)':>12} {'(mm)':>12} {'(mm)':>12}")
    print("-" * 110)

    for r in results:
        print(f"{r['velocity']:>8.0f} "
              f"{r['motion_error']:>12.4f} "
              f"{r['uncompensated_error']:>12.4f} "
              f"{r['ideal_compensated_x']:>12.4f} "
              f"{r['mc_final_x_mean']:>12.4f} "
              f"{r['mc_final_x_std']:>12.4f} "
              f"{r['position_error_p95']:>12.4f} "
              f"{r['position_error_max']:>12.4f}")

    print("=" * 110)

    # 打印不确定性参数
    print("\nUncertainty Parameters Used:")
    print("  Trigger jitter sigma: 0.1 ms")
    print("  Speed estimation error ratio: 2%")
    print("  Motion delay jitter: 0.05 ms")
    print("  Vision noise ratio: 10%")


def main():
    """主函数 - 运行不确定性分析"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # 加载鲁棒性评估结果
    from simulate_flying_shot import load_robustness_results
    results_dir = os.path.join(project_root, 'data', 'results')
    base_errors = load_robustness_results(results_dir)

    print("Flying Shot Compensation with Uncertainty Analysis")
    print("=" * 60)
    print(f"\nBase vision errors from robustness evaluation:")
    for subset, errors in base_errors.items():
        print(f"  {subset}: dx={errors['dx_mean']:.4f}mm, dy={errors['dy_mean']:.4f}mm")

    # 测试不同速度
    velocities = [20, 50, 100, 150]

    print(f"\nUncertainty parameters:")
    print(f"  Trigger jitter sigma: 0.1 ms")
    print(f"  Speed estimation error ratio: 2%")
    print(f"  Motion delay jitter: 0.05 ms")
    print(f"  Vision noise ratio: 10%")

    # 运行比较
    comparison_results = compare_velocities_with_uncertainty(
        base_errors,
        velocities,
        n_samples=500,
        t_exp=2.0,
        t_trigger=1.0,
        t_process=50.0,
        t_comm=5.0,
        trigger_jitter_sigma=0.1,
        speed_error_ratio=0.02,
        motion_delay_jitter=0.05,
        vision_noise_ratio=0.1
    )

    # 打印结果
    print_comparison_results(comparison_results)

    # 保存结果
    output_path = os.path.join(results_dir, 'flying_shot_uncertainty_results.csv')
    with open(output_path, 'w') as f:
        f.write("velocity,motion_error,uncompensated_error,ideal_compensated_x,"
                "mc_final_x_mean,mc_final_x_std,position_error_p95,position_error_max\n")
        for r in comparison_results:
            f.write(f"{r['velocity']},{r['motion_error']:.6f},"
                    f"{r['uncompensated_error']:.6f},"
                    f"{r['ideal_compensated_x']:.6f},"
                    f"{r['mc_final_x_mean']:.6f},"
                    f"{r['mc_final_x_std']:.6f},"
                    f"{r['position_error_p95']:.6f},"
                    f"{r['position_error_max']:.6f}\n")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()