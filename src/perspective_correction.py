"""
TS-FlyAlign - Perspective Correction Module
使用Homography校正透视畸变

问题: perspective子集误差0.33mm vs baseline 0.05mm
原因: 透视畸变破坏了圆形Mark的几何假设

解决方案:
1. 检测载具边框矩形的4个角点
2. 计算 Homography 矩阵将畸变图像矫正为标准矩形
3. 在校正后的图像上进行Mark检测和姿态估计
"""

import cv2
import numpy as np
import os
from pathlib import Path

# 图像参数
IMG_SIZE = 1024

# 载具边框参数 (与generate_template.py一致)
CARRIER_MARGIN = 50  # px

# 标定参数
REAL_SIZE = 100.0  # mm
PX_TO_MM = REAL_SIZE / IMG_SIZE


def imread_chinese(path):
    """读取中文路径的图片"""
    with open(path, 'rb') as f:
        data = f.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def detect_carrier_corners(img_gray):
    """
    检测载具边框的4个角点

    方法:
    1. Canny边缘检测
    2. 轮廓查找
    3. 近似多边形拟合
    4. 找到最接近矩形的大轮廓

    返回:
        corners: 4个角点坐标 (numpy array, shape=[4,2])
    """
    # 边缘检测
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # 轮廓查找
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # 找到最大的接近矩形的轮廓
    largest_rect = None
    max_area = 0

    for cnt in contours:
        # 轮廓逼近
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        # 只考虑四边形且面积足够大
        if len(approx) == 4 and cv2.contourArea(approx) > 50000:
            if cv2.contourArea(approx) > max_area:
                max_area = cv2.contourArea(approx)
                largest_rect = approx

    if largest_rect is None:
        return None

    # 按左上、右上、右下、左下顺序排列角点
    corners = largest_rect.reshape(4, 2).astype(np.float32)

    # 计算每个角的.position (基于x+y的和以及x-y的差)
    sums = corners.sum(axis=1)
    diffs = corners[:, 0] - corners[:, 1]

    # 点0: 左上 (sum最小)
    # 点1: 右上 (diff最小，即y-x最大)
    # 点2: 右下 (sum最大)
    # 点3: 左下 (diff最大，即y-x最小)

    ordered = np.zeros((4, 2), dtype=np.float32)
    idx_sum_sorted = np.argsort(sums)

    # sum最小的两个: 左上(0)和左下(3)
    # sum最大的两个: 右上(1)和右下(2)
    small_two = idx_sum_sorted[:2]
    large_two = idx_sum_sorted[2:]

    # 在小的两个中，x更小的那个是左上
    if corners[small_two[0]][0] < corners[small_two[1]][0]:
        ordered[0] = corners[small_two[0]]  # 左上
        ordered[3] = corners[small_two[1]]  # 左下
    else:
        ordered[0] = corners[small_two[1]]  # 左上
        ordered[3] = corners[small_two[0]]  # 左下

    # 在大的两个中，x更大的那个是右上
    if corners[large_two[0]][0] > corners[large_two[1]][0]:
        ordered[1] = corners[large_two[0]]  # 右上
        ordered[2] = corners[large_two[1]]  # 右下
    else:
        ordered[1] = corners[large_two[1]]  # 右上
        ordered[2] = corners[large_two[0]]  # 右下

    return ordered


def compute_homography(corners_src, width=IMG_SIZE - 2 * CARRIER_MARGIN, height=IMG_SIZE - 2 * CARRIER_MARGIN):
    """
    计算从检测到的角点到标准矩形的Homography

    corners_src: 检测到的4个角点 [4,2]
    width, height: 目标矩形尺寸

    返回:
        H: Homography矩阵 (3x3)
    """
    # 目标角点 (标准矩形)
    dst_corners = np.array([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height]
    ], dtype=np.float32)

    # 计算Homography
    H, _ = cv2.findHomography(corners_src, dst_corners)

    return H


def correct_perspective(img, H, output_size=None):
    """
    使用Homography校正图像透视畸变

    参数:
        img: 输入图像
        H: Homography矩阵
        output_size: 输出尺寸 (默认: 去掉margin后的尺寸)

    返回:
        corrected_img: 校正后的图像
    """
    if output_size is None:
        output_size = (IMG_SIZE - 2 * CARRIER_MARGIN, IMG_SIZE - 2 * CARRIER_MARGIN)

    # 应用透视变换
    corrected = cv2.warpPerspective(img, H, output_size, flags=cv2.INTER_LINEAR)

    return corrected


def correct_and_pad(img, H, output_size=None):
    """
    校正透视畸变并填充回原尺寸

    用于保持与原始代码的接口兼容
    """
    if output_size is None:
        output_size = (IMG_SIZE - 2 * CARRIER_MARGIN, IMG_SIZE - 2 * CARRIER_MARGIN)

    # 校正
    corrected = cv2.warpPerspective(img, H, output_size, flags=cv2.INTER_LINEAR)

    # 填充回原尺寸 (在四周添加margin)
    padded = np.full((IMG_SIZE, IMG_SIZE, 3), 40, dtype=np.uint8)
    y_offset = CARRIER_MARGIN
    x_offset = CARRIER_MARGIN
    padded[y_offset:y_offset + output_size[1], x_offset:x_offset + output_size[0]] = corrected

    return padded


def estimate_quality(corners, ideal_corners=None):
    """
    估计校正质量

    参数:
        corners: 检测到的角点
        ideal_corners: 理想角点位置

    返回:
        quality_score: 0-1之间的质量分数
        metrics: 详细指标字典
    """
    if corners is None:
        return 0.0, {'status': 'no_corners_detected'}

    # 计算各边长度
    def edge_length(p1, p2):
        return np.linalg.norm(p1 - p2)

    edges = [
        edge_length(corners[0], corners[1]),  # 上边
        edge_length(corners[1], corners[2]),  # 右边
        edge_length(corners[2], corners[3]),  # 下边
        edge_length(corners[3], corners[0])   # 左边
    ]

    # 计算对角线长度
    diag1 = edge_length(corners[0], corners[2])
    diag2 = edge_length(corners[1], corners[3])

    # 计算长宽比
    avg_width = (edges[0] + edges[2]) / 2
    avg_height = (edges[1] + edges[3]) / 2
    aspect_ratio = max(avg_width, avg_height) / (min(avg_width, avg_height) + 1e-6)

    # 计算对角线比率 (理想情况下应该相等)
    diag_ratio = max(diag1, diag2) / (min(diag1, diag2) + 1e-6)

    # 计算角度偏差 (理想情况下90度)
    def angle_between(p1, p2, p3):
        v1 = p1 - p2
        v2 = p3 - p2
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        return np.arccos(np.clip(cos_angle, -1, 1))

    angles = [
        angle_between(corners[3], corners[0], corners[1]),  # 左上
        angle_between(corners[0], corners[1], corners[2]),  # 右上
        angle_between(corners[1], corners[2], corners[3]),  # 右下
        angle_between(corners[2], corners[3], corners[0])   # 左下
    ]
    angle_deviation = np.std(np.array(angles) - np.pi / 2)

    # 综合评分
    # 1. 长宽比接近1.0
    aspect_score = 1.0 - min(abs(aspect_ratio - 1.0) / 2.0, 1.0)
    # 2. 对角线比率接近1.0
    diag_score = 1.0 - min((diag_ratio - 1.0) / 2.0, 1.0)
    # 3. 角度接近90度
    angle_score = 1.0 - min(angle_deviation / (np.pi / 4), 1.0)

    quality_score = (aspect_score * 0.3 + diag_score * 0.3 + angle_score * 0.4)

    metrics = {
        'aspect_ratio': aspect_ratio,
        'diag_ratio': diag_ratio,
        'angle_deviation_rad': angle_deviation,
        'aspect_score': aspect_score,
        'diag_score': diag_score,
        'angle_score': angle_score,
        'quality_score': quality_score
    }

    return quality_score, metrics


def detect_and_correct(img_path, return_corners=False):
    """
    检测载具角点并校正透视畸变

    参数:
        img_path: 图像路径
        return_corners: 是否返回检测到的角点

    返回:
        corrected_img: 校正后的图像
        corners (可选): 检测到的角点
        H (可选): Homography矩阵
        quality (可选): 质量分数
    """
    img = imread_chinese(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    # 检测角点
    corners = detect_carrier_corners(img_gray)

    if corners is None:
        # 如果检测失败，返回原始图像
        if return_corners:
            return img, None, None, 0.0
        return img

    # 计算Homography
    H = compute_homography(corners)

    # 估计校正质量
    quality, _ = estimate_quality(corners)

    # 校正并填充回原尺寸
    corrected = correct_and_pad(img, H)

    if return_corners:
        return corrected, corners, H, quality
    return corrected


def batch_correct(input_dir, output_dir, extensions={'.png', '.jpg', '.jpeg'}):
    """
    批量校正目录下所有图像的透视畸变

    参数:
        input_dir: 输入目录
        output_dir: 输出目录

    返回:
        results: 校正结果统计
    """
    os.makedirs(output_dir, exist_ok=True)

    input_path = Path(input_dir)
    image_files = [f for f in input_path.iterdir() if f.suffix.lower() in extensions]

    results = {
        'total': len(image_files),
        'successful': 0,
        'failed': 0,
        'low_quality': 0,
        'quality_scores': []
    }

    print(f"Processing {results['total']} images...")

    for img_file in image_files:
        try:
            corrected, corners, H, quality = detect_and_correct(
                str(img_file), return_corners=True
            )

            if corners is None:
                results['failed'] += 1
                print(f"  [FAIL] {img_file.name} - corners not detected")
                continue

            results['successful'] += 1
            results['quality_scores'].append(quality)

            if quality < 0.7:
                results['low_quality'] += 1

            # 保存校正后的图像
            output_path = os.path.join(output_dir, img_file.name)
            ext = os.path.splitext(output_path)[1]
            result, n = cv2.imencode(ext, corrected)
            if result:
                with open(output_path, 'wb') as f:
                    f.write(n.tobytes())

            if (results['successful']) % 50 == 0:
                print(f"  Processed {results['successful']}/{results['total']}...")

        except Exception as e:
            results['failed'] += 1
            print(f"  [ERROR] {img_file.name} - {str(e)}")

    if results['quality_scores']:
        results['avg_quality'] = np.mean(results['quality_scores'])
    else:
        results['avg_quality'] = 0.0

    return results


def visualize_corners(img, corners, quality):
    """可视化检测到的角点"""
    vis = img.copy()
    if corners is not None:
        # 绘制角点
        for i, corner in enumerate(corners):
            color = (0, 255, 0)  # 绿色
            cv2.circle(vis, (int(corner[0]), int(corner[1])), 10, color, -1)
            cv2.putText(vis, str(i), (int(corner[0]) + 15, int(corner[1]) + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # 绘制边框
        pts = corners.astype(np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=3)

        # 显示质量分数
        cv2.putText(vis, f"Quality: {quality:.3f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return vis


def main():
    """测试透视校正功能"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # 测试图像
    test_dirs = [
        os.path.join(project_root, 'data', 'robustness', 'perspective', 'images'),
        os.path.join(project_root, 'data', 'robustness', 'clean', 'images')
    ]

    for test_dir in test_dirs:
        if not os.path.exists(test_dir):
            continue

        print(f"\nTesting on: {test_dir}")
        image_files = list(Path(test_dir).glob('*.png'))[:3]  # 测试前3张

        for img_file in image_files:
            print(f"\n  Processing: {img_file.name}")
            corrected, corners, H, quality = detect_and_correct(
                str(img_file), return_corners=True
            )

            if corners is not None:
                print(f"    Corners: {corners}")
                print(f"    Quality: {quality:.3f}")

                # 可视化
                orig = imread_chinese(str(img_file))
                vis = visualize_corners(orig, corners, quality)
                vis_path = os.path.join(project_root, 'data', 'results',
                                        f'vis_{img_file.stem}.png')
                ext = os.path.splitext(vis_path)[1]
                result, n = cv2.imencode(ext, vis)
                if result:
                    with open(vis_path, 'wb') as f:
                        f.write(n.tobytes())
                print(f"    Visualization saved to: {vis_path}")
            else:
                print(f"    [FAIL] No corners detected")


if __name__ == "__main__":
    main()