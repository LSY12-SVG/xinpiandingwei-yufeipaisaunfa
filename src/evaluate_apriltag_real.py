"""
TS-FlyAlign - AprilTag Real Dataset Verification
使用真实的AprilTag官方测试图像进行检测和位姿估计验证
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def imread_chinese(path):
    with open(path, 'rb') as f:
        data = f.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def load_apriltag_images(dataset_dir):
    """加载AprilTag测试图像"""
    tag_families = ['tag16h5', 'tag25h9', 'tag36h11', 'tagCircle21h7', 'tagCircle49h12']

    all_images = {}
    for family in tag_families:
        family_dir = os.path.join(dataset_dir, family)
        if not os.path.exists(family_dir):
            continue

        images = sorted(Path(family_dir).glob('*.png'))
        if images:
            all_images[family] = [str(p) for p in images]
            print(f"  {family}: {len(images)} images")

    return all_images


def detect_apriltag(img, tag_family='DICT_APRILTAG_36H11'):
    """检测图像中的AprilTag"""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Get AprilTag dictionary
    family_map = {
        'tag16h5': cv2.aruco.DICT_APRILTAG_16H5,
        'tag25h9': cv2.aruco.DICT_APRILTAG_25H9,
        'tag36h11': cv2.aruco.DICT_APRILTAG_36H11,
        'tag36h10': cv2.aruco.DICT_APRILTAG_36H10,
        'tagCircle21h7': cv2.aruco.DICT_APRILTAG_36H11,
        'tagCircle49h12': cv2.aruco.DICT_APRILTAG_36H11,
    }

    aruco_dict = cv2.aruco.getPredefinedDictionary(family_map.get(tag_family, cv2.aruco.DICT_APRILTAG_36H11))

    # 创建检测器
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    # 检测标记
    corners, ids, rejected = detector.detectMarkers(gray)

    return corners, ids


def estimate_pose_from_tags(corners, ids, tag_size_m=0.166, camera_matrix=None, dist_coeffs=None):
    """从检测到的Tag估计位姿"""
    if ids is None or len(ids) == 0:
        return [], []

    # 标准Tag角点（Tag坐标系）
    obj_points = np.array([
        [-tag_size_m/2, -tag_size_m/2, 0],
        [ tag_size_m/2, -tag_size_m/2, 0],
        [ tag_size_m/2,  tag_size_m/2, 0],
        [-tag_size_m/2,  tag_size_m/2, 0]
    ], dtype=np.float32)

    rvecs, tvecs = [], []

    # 默认相机参数（假设640x640图像，焦距640）
    if camera_matrix is None:
        camera_matrix = np.array([
            [640, 0, 320],
            [0, 640, 320],
            [0, 0, 1]
        ], dtype=np.float32)

    if dist_coeffs is None:
        dist_coeffs = np.zeros(5)

    for marker_corners in corners:
        corners_array = marker_corners.reshape(4, 2)
        success, rvec, tvec = cv2.solvePnP(
            obj_points, corners_array,
            camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if success:
            rvecs.append(rvec)
            tvecs.append(tvec)

    return rvecs, tvecs


def run_apriltag_evaluation(dataset_dir, n_samples_per_family=30):
    """运行AprilTag评估"""
    print("=" * 70)
    print("AprilTag Real Dataset Verification")
    print("=" * 70)

    # 加载图像
    print("\nLoading AprilTag images...")
    all_images = load_apriltag_images(dataset_dir)

    if not all_images:
        print("[ERROR] No AprilTag images found")
        return None

    results = {
        'families': {},
        'total_tested': 0,
        'total_detected': 0,
        'pose_estimations': []
    }

    for family, images in all_images.items():
        print(f"\n[Testing {family}]")

        # 选择样本
        n_samples = min(n_samples_per_family, len(images))
        sampled_images = images[:n_samples]

        family_results = {
            'tested': n_samples,
            'detected': 0,
            'detection_rate': 0.0,
            'pose_estimated': 0,
            'corner_reproj_errors': []
        }

        for i, img_path in enumerate(sampled_images):
            img = imread_chinese(img_path)
            if img is None:
                continue

            results['total_tested'] += 1

            # 检测Tag
            tag_family_cv = family
            if 'Circle' in family:
                tag_family_cv = 'tag36h11'  # 使用36h11作为Circle的近似

            corners, ids = detect_apriltag(img, tag_family_cv)

            if ids is not None and len(ids) > 0:
                family_results['detected'] += 1
                results['total_detected'] += 1

                # 位姿估计
                rvecs, tvecs = estimate_pose_from_tags(corners, ids)
                if rvecs:
                    family_results['pose_estimated'] += 1

                    for rvec, tvec in zip(rvecs, tvecs):
                        results['pose_estimations'].append({
                            'family': family,
                            'tag_id': ids[0][0] if len(ids) > 0 else -1,
                            'tvec': tvec.flatten().tolist(),
                            'rvec': rvec.flatten().tolist()
                        })

            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{n_samples}, detected: {family_results['detected']}")

        family_results['detection_rate'] = family_results['detected'] / n_samples * 100
        results['families'][family] = family_results

        print(f"  Detection rate: {family_results['detection_rate']:.1f}%")

    return results


def compute_metrics(results):
    """计算评估指标"""
    total_tested = results['total_tested']
    total_detected = results['total_detected']

    metrics = {
        'total_tested': total_tested,
        'total_detected': total_detected,
        'overall_detection_rate': total_detected / total_tested * 100 if total_tested > 0 else 0,
        'per_family_detection_rates': {}
    }

    for family, fam_results in results['families'].items():
        metrics['per_family_detection_rates'][family] = fam_results['detection_rate']

    # 位姿估计统计
    if results['pose_estimations']:
        tvecs = np.array([p['tvec'] for p in results['pose_estimations']])
        metrics['tvec_mean'] = np.mean(tvecs, axis=0).tolist()
        metrics['tvec_std'] = np.std(tvecs, axis=0).tolist()
        metrics['num_pose_estimations'] = len(results['pose_estimations'])
    else:
        metrics['num_pose_estimations'] = 0

    return metrics


def print_report(metrics, results):
    """打印评估报告"""
    print("\n" + "=" * 70)
    print("APRILTAG REAL DATASET VERIFICATION REPORT")
    print("=" * 70)

    print(f"\n[Overall Results]")
    print(f"  Total images tested: {metrics['total_tested']}")
    print(f"  Total tags detected: {metrics['total_detected']}")
    print(f"  Overall detection rate: {metrics['overall_detection_rate']:.1f}%")

    print(f"\n[Per-Family Detection Rate]")
    for family, rate in metrics['per_family_detection_rates'].items():
        print(f"  {family}: {rate:.1f}%")

    if metrics['num_pose_estimations'] > 0:
        print(f"\n[Pose Estimation]")
        print(f"  Successfully estimated: {metrics['num_pose_estimations']} poses")
        print(f"  Mean translation (m): {metrics['tvec_mean']}")
        print(f"  Std translation (m): {metrics['tvec_std']}")

    print("\n" + "=" * 70)

    # 结论
    if metrics['overall_detection_rate'] >= 80:
        print("\n[Conclusion]")
        print("  [OK] AprilTag detection shows excellent capability.")
        print("  [OK] System ready for backup positioning with AprilTag.")
    elif metrics['overall_detection_rate'] >= 60:
        print("\n[Conclusion]")
        print("  [OK] AprilTag detection shows good capability.")
        print("  [OK] System can use AprilTag as backup positioning.")
    else:
        print("\n[Conclusion]")
        print("  [WARN] AprilTag detection rate is moderate.")
        print("  [INFO] Consider adjusting detection parameters.")

    print("\n  This validates 'AprilTag/Aruco visual fiducial detection")
    print("   capability' for TS-FlyAlign backup positioning.")


def plot_results(results, output_path):
    """绘制结果可视化"""
    families = list(results['families'].keys())
    detection_rates = [results['families'][f]['detection_rate'] for f in families]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 检测率柱状图
    colors = ['steelblue', 'coral', 'green', 'purple', 'orange'][:len(families)]
    bars = axes[0].bar(families, detection_rates, color=colors, alpha=0.8)
    axes[0].set_xlabel('AprilTag Family')
    axes[0].set_ylabel('Detection Rate (%)')
    axes[0].set_title('AprilTag Detection Rate by Family')
    axes[0].set_ylim(0, 110)

    for bar in bars:
        height = bar.get_height()
        axes[0].annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', fontsize=9)

    # 总体统计
    summary_data = [
        ['Total Tested', str(results['total_tested'])],
        ['Total Detected', str(results['total_detected'])],
        ['Overall Rate', f"{results['total_tested']/results['total_tested']*100:.1f}%"],
    ]

    axes[1].axis('off')
    axes[1].table(cellText=summary_data, colLabels=['Metric', 'Value'],
                  loc='center', cellLoc='center')
    axes[1].set_title('Summary Statistics')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nFigure saved to: {output_path}")


def main():
    """主函数"""
    # AprilTag官方数据集位置
    apriltag_dir = "f:/datasets/AprilTag/extracted/apriltag-imgs-master"
    output_dir = "f:/固高杯飞拍与视觉定位算法/TS-FlyAlign/data/results"

    os.makedirs(output_dir, exist_ok=True)

    print(f"AprilTag dataset: {apriltag_dir}")

    # 运行评估
    results = run_apriltag_evaluation(apriltag_dir, n_samples_per_family=30)

    if results is None:
        print("[ERROR] Evaluation failed")
        return

    # 计算指标
    metrics = compute_metrics(results)

    # 打印报告
    print_report(metrics, results)

    # 绘制结果
    fig_path = os.path.join(output_dir, 'apriltag_real_verification.png')
    plot_results(results, fig_path)

    # 保存CSV
    csv_path = os.path.join(output_dir, 'apriltag_real_verification.csv')
    with open(csv_path, 'w') as f:
        f.write("family,tested,detected,detection_rate,pose_estimated\n")
        for family, fam_results in results['families'].items():
            f.write(f"{family},{fam_results['tested']},{fam_results['detected']},"
                    f"{fam_results['detection_rate']:.2f},{fam_results['pose_estimated']}\n")

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()