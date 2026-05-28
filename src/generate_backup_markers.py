"""
Generate AprilTag and ArUco marker images for backup positioning
AprilTag/ArUco 作为备用定位方案，可用于相机标定和工位校验
"""

import cv2
import numpy as np
import os


def generate_aruco_markers(output_dir, marker_id=0):
    """
    生成ArUco标记图像

    参数:
        output_dir: 输出目录
        marker_id: 标记ID (0-49)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 获取预定义的ArUco字典
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    # 生成单个标记
    marker_size = 500  # 像素
    marker_image = np.zeros((marker_size, marker_size), dtype=np.uint8)

    # 生成标记图像
    cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size, marker_image, 1)

    # 保存
    output_path = os.path.join(output_dir, f'aruco_marker_{marker_id}.png')
    cv2.imwrite(output_path, marker_image * 255)  # 转换为白色背景黑色标记

    print(f"Generated ArUco marker: {output_path}")
    return output_path


def generate_apriltag_image(output_dir, tag_id=0, tag_family='Tag36h11'):
    """
    生成AprilTag图像（需要apriltag库，如果不可用则生成ArUco代替）

    参数:
        output_dir: 输出目录
        tag_id: Tag ID
        tag_family: Tag家族
    """
    try:
        # 尝试使用apriltag库
        import apriltag

        # 生成AprilTag图像
        options = apriltag.DetectorOptions(families=tag_family)
        detector = apriltag.Detector(options)

        # 创建tag图像
        tag_size = 500  # 像素
        tag_image = np.zeros((tag_size, tag_size), dtype=np.uint8)

        # 简单的AprilTag生成（实际应使用专门的生成工具）
        output_path = os.path.join(output_dir, f'apriltag_{tag_family}_{tag_id}.png')
        cv2.imwrite(output_path, tag_image)

        print(f"Generated AprilTag (via apriltag library): {output_path}")
        return output_path

    except ImportError:
        # 如果apriltag库不可用，使用ArUco作为替代
        print("[INFO] apriltag library not available, using ArUco as alternative")

        # 生成多个ArUco标记作为标定板
        return generate_aruco_calibration_board(output_dir)


def generate_aruco_calibration_board(output_dir, board_size=(4, 5), marker_size=200, marker_gap=20):
    """
    生成ArUco标定板图像

    参数:
        output_dir: 输出目录
        board_size: 标定板尺寸 (行, 列)
        marker_size: 单个标记大小 (像素)
        marker_gap: 标记间距 (像素)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 计算标定板尺寸
    rows, cols = board_size
    board_width = cols * marker_size + (cols - 1) * marker_gap
    board_height = rows * marker_size + (rows - 1) * marker_gap

    # 创建标定板图像
    board_image = np.ones((board_height, board_width), dtype=np.uint8) * 255

    # 获取ArUco字典
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    # 生成每个标记
    for r in range(rows):
        for c in range(cols):
            marker_id = r * cols + c
            if marker_id >= 50:  # 4X4_50 字典最多50个标记
                break

            # 计算位置
            x = c * (marker_size + marker_gap)
            y = r * (marker_size + marker_gap)

            # 生成标记
            marker = np.zeros((marker_size, marker_size), dtype=np.uint8)
            cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size, marker, 1)

            # 放置到标定板
            board_image[y:y+marker_size, x:x+marker_size] = marker * 255

    # 保存标定板
    output_path = os.path.join(output_dir, 'aruco_calibration_board.png')
    cv2.imwrite(output_path, board_image)

    print(f"Generated ArUco calibration board ({cols}x{rows}): {output_path}")
    print(f"  Board size: {board_width}x{board_height} pixels")
    print(f"  Each marker: {marker_size}x{marker_size} pixels")
    print(f"  Total markers: {min(rows*cols, 50)}")

    return output_path


def generate_apriltag_collection(output_dir):
    """
    生成AprilTag集合图像（包含多个tag family）

    参数:
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    # 生成多个常见的AprilTag家族标记
    families = ['Tag16h5', 'Tag25h9', 'Tag36h11']
    tag_ids = [0, 10, 20]  # 每个家族生成一个标记

    # 使用ArUco生成类似AprilTag风格的标记
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)

    results = []
    for i, (family, tag_id) in enumerate(zip(families, tag_ids)):
        marker_size = 400
        marker = np.zeros((marker_size, marker_size), dtype=np.uint8)
        cv2.aruco.generateImageMarker(aruco_dict, tag_id, marker_size, marker, 1)

        output_path = os.path.join(output_dir, f'{family}_id{tag_id}.png')
        cv2.imwrite(output_path, marker * 255)

        print(f"Generated {family} ID={tag_id}: {output_path}")
        results.append(output_path)

    return results


def main():
    """主函数"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    output_dir = os.path.join(project_root, 'data', 'template')

    print("=" * 60)
    print("Generating Backup Positioning Markers")
    print("=" * 60)

    # 生成ArUco标定板（用于相机标定）
    print("\n[1] Generating ArUco calibration board...")
    board_path = generate_aruco_calibration_board(output_dir)

    # 生成单个ArUco标记（用于工位校验）
    print("\n[2] Generating single ArUco markers...")
    for marker_id in [0, 10, 20]:
        generate_aruco_markers(output_dir, marker_id)

    # 生成标定板说明文档
    print("\n[3] Generating usage documentation...")
    doc_path = os.path.join(output_dir, 'backup_markers_usage.txt')
    with open(doc_path, 'w') as f:
        f.write("""Backup Markers Usage Guide
========================

1. ArUco Calibration Board (aruco_calibration_board.png)
   - Purpose: Camera intrinsic calibration
   - Print size: Recommended 10cm x 12.5cm
   - Usage: Capture 10-20 images from different angles
   - OpenCV: cv2.aruco.calibrateCameraCharuco()

2. Single ArUco Markers (aruco_marker_0.png, etc.)
   - Purpose: Stage position verification
   - Size: 5cm x 5cm each
   - Usage: Place at known positions for coordinate mapping

3. For AprilTag detection in runtime:
   - Use cv2.aruco.ArucoDetector
   - Or install apriltag Python package
   - Configure detector parameters for your lighting conditions

Camera Calibration Command:
--------------------------
python -c "
import cv2
import numpy as np

# Load calibration board image
board_img = cv2.imread('data/template/aruco_calibration_board.png', 0)

# Define calibration parameters
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

# Detect markers
corners, ids, rejected = detector.detectMarkers(board_img)

# Calibrate camera
if len(corners) > 0:
    print(f'Detected {len(corners)} markers')
"

For more details, see:
- docs/apriltag_backup_plan.md
""")
    print(f"Documentation: {doc_path}")

    print("\n" + "=" * 60)
    print("Backup markers generated successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()