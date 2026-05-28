"""
TS-FlyAlign - Debug Visualization
保存20张合成图像的调试图，标注GT和检测到的Mark点
"""

import cv2
import numpy as np
import os
from pathlib import Path

# 标定参数
IMG_SIZE = 1024
REAL_SIZE = 100.0
PX_TO_MM = REAL_SIZE / IMG_SIZE

# 模板Mark点位置
TEMPLATE_MARKS = {
    0: {'x': 180, 'y': 180},
    1: {'x': 844, 'y': 180},
    2: {'x': 512, 'y': 844}
}


def imread_chinese(path):
    with open(path, 'rb') as f:
        data = f.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def imwrite_chinese(path, img):
    ext = os.path.splitext(path)[1]
    result, n = cv2.imencode(ext, img)
    if result:
        with open(path, 'wb') as f:
            f.write(n.tobytes())
        return True
    return False


def sort_marks_by_angle(marks):
    """按相对于图像中心的极坐标角度排序"""
    center = np.array([IMG_SIZE / 2, IMG_SIZE / 2], dtype=np.float32)
    return sorted(marks, key=lambda m: np.arctan2(m[1] - center[1], m[0] - center[0]))


def draw_debug_visualization(img_path, detected_marks, gt_info, pred_info, output_path):
    """画出一张图像的调试图"""
    img = imread_chinese(img_path)
    if img is None:
        return False

    # 复制图像用于绘制
    vis_img = img.copy()

    # BGR颜色
    red = (0, 0, 255)
    green = (0, 255, 0)
    blue = (255, 0, 0)
    yellow = (0, 255, 255)
    white = (255, 255, 255)

    # 排序后的模板Mark点（按角度）
    template_marks_sorted = sorted(TEMPLATE_MARKS.items(), key=lambda x: np.arctan2(
        x[1]['y'] - IMG_SIZE/2, x[1]['x'] - IMG_SIZE/2))
    template_pts = np.array([[p[1]['x'], p[1]['y']] for p in template_marks_sorted], dtype=np.float32)

    # 排序后的检测Mark点
    detected_sorted = sort_marks_by_angle(detected_marks[:3])
    detected_pts = np.array([[m[0], m[1]] for m in detected_sorted], dtype=np.float32)

    # 绘制模板Mark点（红色）
    for i, pt in enumerate(template_pts):
        cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 15, red, 2)
        cv2.putText(vis_img, f"T{i}", (int(pt[0]) + 20, int(pt[1]) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, red, 2)

    # 绘制检测Mark点（绿色）
    for i, pt in enumerate(detected_pts):
        cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 12, green, 2)
        cv2.putText(vis_img, f"D{i}", (int(pt[0]) + 20, int(pt[1]) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, green, 2)

    # 绘制对应关系线（蓝色）
    for i in range(len(template_pts)):
        t_pt = template_pts[i]
        d_pt = detected_pts[i]
        cv2.line(vis_img,
                 (int(t_pt[0]), int(t_pt[1])),
                 (int(d_pt[0]), int(d_pt[1])),
                 blue, 2)

    # 绘制信息文字
    info_text = [
        f"GT: dx={gt_info['dx']:.3f}mm, dy={gt_info['dy']:.3f}mm, dtheta={gt_info['theta']:.3f}deg",
        f"PD: dx={pred_info['dx']:.3f}mm, dy={pred_info['dy']:.3f}mm, dtheta={pred_info['theta']:.3f}deg",
        f"Err: dx={pred_info['dx'] - gt_info['dx']:.4f}mm, dy={pred_info['dy'] - gt_info['dy']:.4f}mm, dtheta={pred_info['theta'] - gt_info['theta']:.4f}deg"
    ]

    for i, text in enumerate(info_text):
        y_pos = 30 + i * 25
        cv2.putText(vis_img, text, (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, white, 2)

    imwrite_chinese(output_path, vis_img)
    return True


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    template_path = os.path.join(project_root, 'data', 'template', 'carrier_template.png')
    synthetic_folder = os.path.join(project_root, 'data', 'synthetic', 'images')
    labels_file = os.path.join(project_root, 'data', 'synthetic', 'labels_gt.csv')
    results_file = os.path.join(project_root, 'data', 'results', 'evaluation_results.csv')
    output_dir = os.path.join(project_root, 'data', 'results', 'debug_vis')

    os.makedirs(output_dir, exist_ok=True)

    # 导入检测模块
    from detect_mark import create_mark_template, detect_marks_in_image

    # 创建mark模板
    mark_positions = [(180, 180), (844, 180), (512, 844)]
    mark_templates = create_mark_template(template_path, mark_positions)
    print(f"Created {len(mark_templates)} mark templates")

    # 读取GT标签
    gt_labels = {}
    with open(labels_file, 'r') as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 5:
                gt_labels[parts[1]] = {
                    'dx': float(parts[2]),
                    'dy': float(parts[3]),
                    'theta': float(parts[4])
                }

    # 读取预测结果
    pred_labels = {}
    with open(results_file, 'r') as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 10:
                pred_labels[parts[0]] = {
                    'dx': float(parts[4]),
                    'dy': float(parts[5]),
                    'theta': float(parts[6])
                }

    # 处理前20张图像
    image_files = sorted(Path(synthetic_folder).glob('*.png'))[:20]

    print(f"\nGenerating debug visualizations for {len(image_files)} images...")

    for img_file in image_files:
        img_name = img_file.name
        img_path = str(img_file)

        if img_name not in gt_labels:
            continue
        if img_name not in pred_labels:
            continue

        gt = gt_labels[img_name]
        pred = pred_labels[img_name]

        # 检测mark点
        detected_marks = detect_marks_in_image(img_path, mark_templates)

        if len(detected_marks) < 3:
            print(f"Warning: {img_name} has only {len(detected_marks)} marks")
            continue

        # 保存调试图
        output_path = os.path.join(output_dir, f"debug_{img_name}")
        draw_debug_visualization(img_path, detected_marks, gt, pred, output_path)

        print(f"Saved: debug_{img_name}")

    print(f"\nDebug visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()