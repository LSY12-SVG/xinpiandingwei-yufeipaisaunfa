"""
TS-FlyAlign - Standard Carrier Template Generator
生成半导体封装载具俯视模板图
"""

import cv2
import numpy as np
import os

# 图像参数
IMG_SIZE = 1024       # 像素尺寸
REAL_SIZE = 100.0     # 实际视野 mm
PX_TO_MM = REAL_SIZE / IMG_SIZE  # 1 px ≈ 0.0977 mm

# Mark点参数
MARK_COUNT = 3
MARK_RADIUS = 20      # px
MARK_COLOR = 255      # 白色

# 载具边框
CARRIER_MARGIN = 50   # px

def create_template():
    """创建标准载具模板图"""
    # 创建深色背景（模拟金属载具）
    img = np.ones((IMG_SIZE, IMG_SIZE), dtype=np.uint8) * 40

    # 绘制载具边框 (矩形)
    carrier_box = np.array([
        [CARRIER_MARGIN, CARRIER_MARGIN],
        [IMG_SIZE - CARRIER_MARGIN, CARRIER_MARGIN],
        [IMG_SIZE - CARRIER_MARGIN, IMG_SIZE - CARRIER_MARGIN],
        [CARRIER_MARGIN, IMG_SIZE - CARRIER_MARGIN]
    ], dtype=np.int32)
    cv2.polylines(img, [carrier_box], isClosed=True, color=180, thickness=3)

    # 绘制Mark点 (3个圆形)
    # Mark点位置：左上、右上、底部中心
    mark_centers = [
        (180, 180),           # 左上 Mark
        (IMG_SIZE - 180, 180),  # 右上 Mark
        (IMG_SIZE // 2, IMG_SIZE - 180)  # 底部中心 Mark
    ]

    for center in mark_centers:
        cx, cy = center
        # 绘制圆形Mark（黑底白圈）
        cv2.circle(img, (cx, cy), MARK_RADIUS + 5, color=60, thickness=-1)  # 黑底
        cv2.circle(img, (cx, cy), MARK_RADIUS, color=MARK_COLOR, thickness=-1)  # 白圈
        # 中心十字
        cv2.drawMarker(img, (cx, cy), color=255, markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2)

    # 绘制芯片阵列 (3x3网格)
    chip_w, chip_h = 120, 120
    chip_gap = 30
    chip_start_x = (IMG_SIZE - (3 * chip_w + 2 * chip_gap)) // 2
    chip_start_y = (IMG_SIZE - (3 * chip_h + 2 * chip_gap)) // 2 + 30

    for row in range(3):
        for col in range(3):
            x = chip_start_x + col * (chip_w + chip_gap)
            y = chip_start_y + row * (chip_h + chip_gap)
            # 芯片边框
            cv2.rectangle(img, (x, y), (x + chip_w, y + chip_h), color=140, thickness=2)
            # 芯片内部（深色方形模拟封装件）
            cv2.rectangle(img, (x + 15, y + 15), (x + chip_w - 15, y + chip_h - 15), color=100, thickness=-1)

    # 绘制扫码区域 (右侧)
    scan_area_x = IMG_SIZE - 150
    scan_area_y = IMG_SIZE // 2 - 100
    cv2.rectangle(img, (scan_area_x, scan_area_y),
                  (scan_area_x + 80, scan_area_y + 200), color=150, thickness=2)
    # 扫码线
    for i in range(5):
        cv2.line(img, (scan_area_x + 10, scan_area_y + 30 + i * 35),
                 (scan_area_x + 70, scan_area_y + 30 + i * 35), color=200, thickness=2)

    # 绘制OK/NG分拣区标记 (底部区域)
    # OK区域 - 绿色指示
    ok_x, ok_y = 80, IMG_SIZE - 120
    cv2.putText(img, "OK", (ok_x, ok_y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 180, thickness=2)
    cv2.rectangle(img, (ok_x - 10, ok_y - 35), (ok_x + 50, ok_y + 10), color=180, thickness=2)

    # NG区域 - 红色指示
    ng_x, ng_y = IMG_SIZE - 130, IMG_SIZE - 120
    cv2.putText(img, "NG", (ng_x, ng_y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 100, thickness=2)
    cv2.rectangle(img, (ng_x - 10, ng_y - 35), (ng_x + 50, ng_y + 10), color=100, thickness=2)

    # 添加标题文字
    cv2.putText(img, "Semiconductor Carrier Template", (IMG_SIZE // 2 - 200, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, 200, thickness=1)

    return img, mark_centers

def save_template(img, mark_centers, output_path):
    """保存模板图像和Mark点坐标"""
    # 使用imencode保存图片（解决中文路径问题）
    ext = os.path.splitext(output_path)[1]
    result, n = cv2.imencode(ext, img)
    if result:
        with open(output_path, 'wb') as f:
            f.write(n.tobytes())

    # 保存Mark点坐标到txt
    txt_path = output_path.replace('.png', '_marks.txt')
    with open(txt_path, 'w') as f:
        f.write("# Template Mark Points Coordinates\n")
        f.write(f"# Image size: {IMG_SIZE}x{IMG_SIZE}\n")
        f.write(f"# Real size: {REAL_SIZE}mm x {REAL_SIZE}mm\n")
        f.write(f"# PX to MM: {PX_TO_MM:.4f} mm/px\n\n")
        f.write("mark_id,x_px,y_px,x_mm,y_mm\n")
        for i, (x, y) in enumerate(mark_centers):
            f.write(f"{i},{x},{y},{x * PX_TO_MM:.4f},{y * PX_TO_MM:.4f}\n")

    print(f"Template saved to: {output_path}")
    print(f"Mark points saved to: {txt_path}")
    return txt_path

def main():
    # 创建输出目录 - 使用绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    template_dir = os.path.join(project_root, 'data', 'template')
    template_dir = os.path.normpath(template_dir)  # 规范化路径
    os.makedirs(template_dir, exist_ok=True)

    # 生成模板
    img, mark_centers = create_template()

    # 保存 - 使用绝对路径避免路径问题
    output_path = os.path.join(template_dir, 'carrier_template.png')
    output_path = os.path.normpath(output_path)
    txt_path = save_template(img, mark_centers, output_path)

    print(f"\nTemplate generation completed!")
    print(f"Mark count: {MARK_COUNT}")
    print(f"Mark radius: {MARK_RADIUS} px")
    print(f"Scale: 1 px = {PX_TO_MM:.4f} mm")
    print(f"Output image: {output_path}")

    # Reproduction runs must be non-interactive. Set TS_FLYALIGN_SHOW_TEMPLATE=1
    # only when manually inspecting the generated template.
    if os.environ.get("TS_FLYALIGN_SHOW_TEMPLATE") == "1":
        cv2.imshow("Carrier Template", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
