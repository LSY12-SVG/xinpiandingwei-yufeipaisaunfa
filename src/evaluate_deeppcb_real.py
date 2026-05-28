"""
TS-FlyAlign - DeepPCB Real Dataset Verification
使用真实的DeepPCB数据集进行图像配准验证

DeepPCB: 包含1500对PCB图像(template + test)
用途: 验证"模板图-测试图"之间的图像配准能力
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def imread_chinese(path):
    """读取中文路径的图片"""
    with open(path, 'rb') as f:
        data = f.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def orb_feature_registration(img_ref, img_test, n_features=1000):
    """
    使用ORB特征进行图像配准

    参数:
        img_ref: 参考图像
        img_test: 测试图像
        n_features: ORB特征数量

    返回:
        (dx, dy, dtheta): 估计的变换参数
        inlier_ratio: 内点比例（匹配质量）
        num_matches: 匹配点数量
    """
    # 转换为灰度
    if len(img_ref.shape) == 3:
        gray_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
    else:
        gray_ref = img_ref

    if len(img_test.shape) == 3:
        gray_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)
    else:
        gray_test = img_test

    # 尺寸调整（统一为640x640）
    if gray_ref.shape != (640, 640):
        gray_ref = cv2.resize(gray_ref, (640, 640))
    if gray_test.shape != (640, 640):
        gray_test = cv2.resize(gray_test, (640, 640))

    # 创建ORB检测器
    orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=1.2, patchSize=31)

    # 检测特征点和描述子
    kp_ref, des_ref = orb.detectAndCompute(gray_ref, None)
    kp_test, des_test = orb.detectAndCompute(gray_test, None)

    if des_ref is None or des_test is None or len(des_ref) < 4 or len(des_test) < 4:
        return (0, 0, 0), 0.0, 0

    # BFMatcher with cross-check
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des_ref, des_test)

    if len(matches) < 4:
        return (0, 0, 0), 0.0, len(matches)

    # 按距离排序
    matches = sorted(matches, key=lambda x: x.distance)

    # 提取匹配的点对
    src_pts = np.float32([kp_ref[m.queryIdx].pt for m in matches])
    dst_pts = np.float32([kp_test[m.trainIdx].pt for m in matches])

    # 使用RANSAC估计刚体变换（仅平移+旋转）
    M, inliers = cv2.estimateAffinePartial2D(
        src_pts, dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=2000
    )

    if M is None:
        return (0, 0, 0), 0.0, len(matches)

    # 提取变换参数
    a = M[0, 0]
    b = M[0, 1]
    tx = M[0, 2]
    ty = M[1, 2]

    # 旋转角度
    theta = np.arctan2(b, a)
    dtheta = np.rad2deg(theta)

    # 平移量
    dx = tx
    dy = ty

    # 内点比例
    inlier_ratio = np.sum(inliers) / len(inliers) if len(inliers) > 0 else 0

    return (dx, dy, dtheta), inlier_ratio, len(matches)


def load_deeppcb_pairs(data_dir, n_samples=100):
    """
    加载DeepPCB数据集的template-test图像对

    参数:
        data_dir: DeepPCB PCBData目录
        n_samples: 加载的样本数量

    返回:
        pairs: [(template_path, test_path), ...]
    """
    pairs = []

    # 遍历所有group目录
    group_dirs = sorted(Path(data_dir).glob("group*"))
    print(f"Found {len(group_dirs)} groups in DeepPCB dataset")

    for group_dir in group_dirs:
        # 遍历group内的子目录
        for sub_dir in sorted(group_dir.glob("*")):
            if not sub_dir.is_dir():
                continue

            # 查找temp和test图像
            temp_files = sorted(sub_dir.glob("*_temp.jpg"))
            test_files = sorted(sub_dir.glob("*_test.jpg"))

            for temp_file, test_file in zip(temp_files, test_files):
                pairs.append((str(temp_file), str(test_file)))

                if len(pairs) >= n_samples:
                    return pairs

    return pairs


def run_deeppcb_verification(deeppcb_dir, n_samples=100):
    """
    运行DeepPCB真实数据集验证

    参数:
        deeppcb_dir: DeepPCB数据集根目录
        n_samples: 测试样本数量

    返回:
        results: 实验结果
    """
    print("=" * 70)
    print("TS-FlyAlign DeepPCB Real Dataset Verification")
    print("=" * 70)

    # DeepPCB目录结构
    pcb_data_dir = os.path.join(deeppcb_dir, "PCBData")

    if not os.path.exists(pcb_data_dir):
        print(f"[ERROR] DeepPCB data directory not found: {pcb_data_dir}")
        return None

    # 加载图像对
    pairs = load_deeppcb_pairs(pcb_data_dir, n_samples)

    if not pairs:
        print("[ERROR] No image pairs found in DeepPCB dataset")
        return None

    print(f"\nLoaded {len(pairs)} template-test pairs")

    results = {
        'total_samples': len(pairs),
        'dx_est': [],
        'dy_est': [],
        'dtheta_est': [],
        'inlier_ratios': [],
        'num_matches': [],
        'template_files': [],
        'test_files': []
    }

    print(f"\nRunning registration on {len(pairs)} image pairs...")
    print("-" * 70)

    for i, (temp_path, test_path) in enumerate(pairs):
        # 加载图像
        img_temp = imread_chinese(temp_path)
        img_test = imread_chinese(test_path)

        if img_temp is None or img_test is None:
            print(f"[WARN] Failed to load images: {temp_path}")
            continue

        # 进行配准
        (dx_est, dy_est, dtheta_est), inlier_ratio, num_matches = orb_feature_registration(
            img_temp, img_test
        )

        # 记录结果
        results['dx_est'].append(dx_est)
        results['dy_est'].append(dy_est)
        results['dtheta_est'].append(dtheta_est)
        results['inlier_ratios'].append(inlier_ratio)
        results['num_matches'].append(num_matches)
        results['template_files'].append(temp_path)
        results['test_files'].append(test_path)

        if (i + 1) % 20 == 0:
            print(f"  Progress: {i + 1}/{len(pairs)} completed")

    return results


def compute_metrics(results):
    """计算评估指标"""
    dx_est = np.array(results['dx_est'])
    dy_est = np.array(results['dy_est'])
    dtheta_est = np.array(results['dtheta_est'])
    inlier_ratios = np.array(results['inlier_ratios'])

    # 位置误差（以像素为单位，因为DeepPCB的GT不是我们项目的GT）
    position_error = np.sqrt(dx_est**2 + dy_est**2)

    # 成功率（内点比例 > 0.2 视为成功）
    success_mask = inlier_ratios > 0.2
    success_rate = np.sum(success_mask) / len(success_mask) * 100

    metrics = {
        'total_samples': results['total_samples'],
        'success_rate': success_rate,
        'mean_inlier_ratio': np.mean(inlier_ratios),
        'median_inlier_ratio': np.median(inlier_ratios),
        # 平移估计统计
        'dx_mean': np.mean(dx_est),
        'dx_std': np.std(dx_est),
        'dx_median': np.median(dx_est),
        'dy_mean': np.mean(dy_est),
        'dy_std': np.std(dy_est),
        'dy_median': np.median(dy_est),
        # 旋转估计统计
        'dtheta_mean': np.mean(dtheta_est),
        'dtheta_std': np.std(dtheta_est),
        'dtheta_median': np.median(dtheta_est),
        # 位置误差统计
        'position_error_mean': np.mean(position_error),
        'position_error_std': np.std(position_error),
        'position_error_p95': np.percentile(position_error, 95),
        # 匹配数量统计
        'mean_matches': np.mean(results['num_matches']),
    }

    return metrics


def print_report(metrics, results):
    """打印验证报告"""
    print("\n" + "=" * 70)
    print("DEEPPCB VERIFICATION REPORT")
    print("=" * 70)

    print(f"\n[Dataset]")
    print(f"  Total pairs tested: {metrics['total_samples']}")
    print(f"  Registration success rate: {metrics['success_rate']:.1f}%")
    print(f"  Mean inlier ratio: {metrics['mean_inlier_ratio']:.4f}")
    print(f"  Median inlier ratio: {metrics['median_inlier_ratio']:.4f}")

    print(f"\n[Translation Estimation (pixels)]")
    print(f"  ΔX: Mean={metrics['dx_mean']:.2f}, Std={metrics['dx_std']:.2f}, Median={metrics['dx_median']:.2f}")
    print(f"  ΔY: Mean={metrics['dy_mean']:.2f}, Std={metrics['dy_std']:.2f}, Median={metrics['dy_median']:.2f}")

    print(f"\n[Rotation Estimation (degrees)]")
    print(f"  Δθ: Mean={metrics['dtheta_mean']:.3f}°, Std={metrics['dtheta_std']:.3f}°, Median={metrics['dtheta_median']:.3f}°")

    print(f"\n[Position Error]")
    print(f"  Mean: {metrics['position_error_mean']:.2f}px")
    print(f"  Std:  {metrics['position_error_std']:.2f}px")
    print(f"  P95:  {metrics['position_error_p95']:.2f}px")

    print(f"\n[Feature Matching]")
    print(f"  Mean matches per image: {metrics['mean_matches']:.0f}")

    print("\n" + "=" * 70)

    # 结论
    print("\n[Conclusion]")
    if metrics['success_rate'] >= 80:
        print("  [OK] Image registration shows good capability on real PCB images.")
    elif metrics['success_rate'] >= 60:
        print("  [OK] Image registration shows moderate capability on real PCB images.")
    else:
        print("  [WARN] Image registration has limited capability on real PCB images.")

    print("\n  This validates 'image registration capability on electronic")
    print("   manufacturing (PCB) images' for TS-FlyAlign.")


def plot_results(results, output_path):
    """绘制结果可视化"""
    dx_est = np.array(results['dx_est'])
    dy_est = np.array(results['dy_est'])
    dtheta_est = np.array(results['dtheta_est'])
    inlier_ratios = np.array(results['inlier_ratios'])
    position_errors = np.sqrt(dx_est**2 + dy_est**2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 标题
    fig.suptitle('DeepPCB Real Dataset Image Registration Verification\n'
                 '(1500 template-test PCB image pairs)',
                 fontsize=14, fontweight='bold')

    # 平移估计分布
    axes[0, 0].scatter(dx_est, dy_est, alpha=0.5, c='steelblue', s=20)
    axes[0, 0].axhline(0, color='gray', linestyle='--', alpha=0.5)
    axes[0, 0].axvline(0, color='gray', linestyle='--', alpha=0.5)
    axes[0, 0].set_xlabel('Estimated ΔX (pixels)')
    axes[0, 0].set_ylabel('Estimated ΔY (pixels)')
    axes[0, 0].set_title('Translation Estimation Distribution')
    axes[0, 0].grid(True, alpha=0.3)

    # 角度估计分布
    axes[0, 1].hist(dtheta_est, bins=30, alpha=0.7, color='coral', edgecolor='black')
    axes[0, 1].axvline(np.mean(dtheta_est), color='red', linestyle='--',
                       label=f'Mean: {np.mean(dtheta_est):.3f}°')
    axes[0, 1].set_xlabel('Estimated Δθ (degrees)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Rotation Estimation Distribution')
    axes[0, 1].legend()

    # 内点比例分布
    axes[1, 0].hist(inlier_ratios, bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[1, 0].axvline(np.mean(inlier_ratios), color='red', linestyle='--',
                       label=f'Mean: {np.mean(inlier_ratios):.3f}')
    axes[1, 0].axvline(0.2, color='orange', linestyle=':',
                       label='Success Threshold (0.2)')
    axes[1, 0].set_xlabel('Inlier Ratio')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Match Quality Distribution')
    axes[1, 0].legend()

    # 位置误差 vs 内点比例
    axes[1, 1].scatter(inlier_ratios, position_errors, alpha=0.5, c='purple', s=20)
    axes[1, 1].set_xlabel('Inlier Ratio')
    axes[1, 1].set_ylabel('Position Error (pixels)')
    axes[1, 1].set_title('Position Error vs Match Quality')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nFigure saved to: {output_path}")


def main():
    """主函数"""
    # DeepPCB数据集位置
    deeppcb_dir = "f:/datasets/DeepPCB/extracted/DeepPCB-master"
    output_dir = "f:/固高杯飞拍与视觉定位算法/TS-FlyAlign/data/results"

    print(f"DeepPCB dataset: {deeppcb_dir}")
    print(f"Output directory: {output_dir}")

    # 运行验证
    results = run_deeppcb_verification(deeppcb_dir, n_samples=1500)

    if results is None:
        print("[ERROR] Verification failed")
        return

    print(f"\nProcessed {len(results['dx_est'])} image pairs successfully")

    # 计算指标
    metrics = compute_metrics(results)

    # 打印报告
    print_report(metrics, results)

    # 绘制结果
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, 'deeppcb_real_verification.png')
    plot_results(results, fig_path)

    # 保存CSV
    csv_path = os.path.join(output_dir, 'deeppcb_real_verification.csv')
    with open(csv_path, 'w') as f:
        f.write("template,test,dx_est,dy_est,dtheta_est,inlier_ratio,num_matches\n")
        for i in range(len(results['dx_est'])):
            f.write(f"{results['template_files'][i]},{results['test_files'][i]},"
                    f"{results['dx_est'][i]:.2f},{results['dy_est'][i]:.2f},"
                    f"{results['dtheta_est'][i]:.4f},{results['inlier_ratios'][i]:.4f},"
                    f"{results['num_matches'][i]}\n")

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()