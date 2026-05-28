# AprilTag / ArUco 备用方案说明

## 一、方案定位

AprilTag / ArUco 作为视觉基准标记系统，可作为 TS-FlyAlign 圆形 Mark 方案的**备用定位方案**，适用于以下场景：

1. 设备调试与标定
2. 工位坐标校验
3. 圆形 Mark 异常时的备用定位
4. 相机内参标定

## 二、AprilTag 简介

AprilTag 是一个流行的视觉基准标记系统，广泛用于机器人、相机标定和位姿估计任务。

### 2.1 特点

| 特性 | 说明 |
|------|------|
| 编码方式 | 2D条形码样式，包含唯一ID |
| 检测速度 | 实时（>100fps） |
| 检测精度 | 亚像素级角点估计 |
| 位姿估计 | 可输出 6-DOF 相机位姿 |
| 抗干扰性 | 具备纠错编码，支持部分遮挡 |

### 2.2 家族类型

| 家族 | 数量 | 用途 |
|------|------|------|
| Tag16h5 | 30 | 通用 |
| Tag25h9 | 35 | 高密度 |
| Tag36h11 | 587 | 远距离 |
| Tag36h10 | 2320 | 大规模部署 |

## 三、与圆形 Mark 的对比

| 特性 | 圆形 Mark (当前方案) | AprilTag (备用方案) |
|------|---------------------|---------------------|
| 外观 | 白色实心圆 | 黑白方格图案 |
| 检测方法 | 模板匹配 | 边缘检测+解码 |
| 旋转不变性 | 圆形自然旋转不变 | 需要特定角度拍摄 |
| 遮挡容忍 | 一般 | 较强（有纠错） |
| ID数量 | 仅3个标记 | 可扩展数百个 |
| 位姿估计 | 需多标记三角化 | 单标记即可6-DOF |
| 部署复杂度 | 低 | 中等 |

## 四、备用方案应用场景

### 4.1 相机标定

```
步骤：
1. 打印 AprilTag 标定板
2. 拍摄多角度标定板图像
3. 使用 OpenCV calibrateCamera 或 Kalibr 工具
4. 获取相机内参和畸变参数

用途：
- 消除镜头畸变影响
- 提高测量精度
- 为数字孪生提供准确相机参数
```

### 4.2 工位坐标校验

```
步骤：
1. 在工作区固定位置放置 AprilTag
2. 定期用相机检测 Tag 位置
3. 与期望坐标对比，验证系统精度

用途：
- 检测机械运动误差
- 验证数字孪生同步精度
- 发现并补偿累计误差
```

### 4.3 圆形 Mark 异常时的备用

当圆形 Mark 出现以下异常时：
- Mark 污染或损坏
- 光照极端变化导致检测失败
- 遮挡严重

可切换到 AprilTag 定位模式保障生产连续性。

## 五、生成 AprilTag 图像

```python
import cv2
import numpy as np

# 生成 AprilTag 图像
tag_id = 0
tag_family = 'Tag36h11'

# 使用 apriltag 库生成（需要安装apriltag库）
# 或使用在线生成器生成后下载

# 示例：使用 ArUco 库生成
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
tag_size = 200  # 像素
tag_image = np.zeros((tag_size, tag_size), dtype=np.uint8)
cv2.aruco.generateImageMarker(aruco_dict, tag_id, tag_size, tag_image, 1)

cv2.imwrite(f'april_tag_{tag_id}.png', tag_image * 255)
```

## 六、位姿估计示例

```python
import cv2
import numpy as np

# 相机参数（需要标定获得）
camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
dist_coeffs = np.array([k1, k2, p1, p2, k3])

# AprilTag 检测
detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
    cv2.aruco.DetectorParameters()
)

corners, ids, rejected = detector.detectMarkers(gray_image)

if ids is not None and len(ids) > 0:
    # 估计单目位姿（需要先标定相机）
    # Tag 实际尺寸（米）
    tag_size_m = 0.166  # 16.6cm

    # 每个标记的角点
    obj_points = np.array([
        [-tag_size_m/2, -tag_size_m/2, 0],
        [ tag_size_m/2, -tag_size_m/2, 0],
        [ tag_size_m/2,  tag_size_m/2, 0],
        [-tag_size_m/2,  tag_size_m/2, 0]
    ], dtype=np.float32)

    for i, marker_corners in enumerate(corners):
        # 解码角点顺序
        corners_array = marker_corners.reshape(4, 2)

        # PnP 求解
        success, rvec, tvec = cv2.solvePnP(
            obj_points, corners_array,
            camera_matrix, dist_coeffs,
            useExtrinsicGuess=False,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            # 输出 6-DOF 位姿
            print(f"Tag {ids[i][0]}:")
            print(f"  Position: {tvec.flatten()}")
            print(f"  Rotation: {rvec.flatten()}")

            # 转换为欧拉角
            R, _ = cv2.Rodrigues(rvec)
            roll = np.arctan2(R[2,1], R[2,2])
            pitch = np.arctan2(-R[2,0], np.sqrt(R[2,1]**2 + R[2,2]**2))
            yaw = np.arctan2(R[1,0], R[0,0])
            print(f"  Euler (deg): roll={np.degrees(roll):.2f}, pitch={np.degrees(pitch):.2f}, yaw={np.degrees(yaw):.2f}")
```

## 七、与 TS-FlyAlign 的集成

### 7.1 切换逻辑

```
IF 圆形 Mark 检测失败次数 > 3
   OR 圆形 Mark 质量评分 Q < 0.5
THEN
   SWITCH TO AprilTag MODE
   USE AprilTag 位姿估计结果
   OUTPUT 补偿指令
END
```

### 7.2 坐标映射

AprilTag 位姿估计结果需要映射到载具坐标系：

```
P_carrier = T_camera_tag × P_tag
```

其中 `T_camera_tag` 是相机到 Tag 的变换矩阵，由标定确定。

### 7.3 备份策略

| 主方案状态 | 备用方案 | 切换条件 |
|------------|----------|----------|
| 圆形 Mark 正常 | - | - |
| 圆形 Mark 低质量 | AprilTag | Q < 0.65 |
| 圆形 Mark 失败 | AprilTag | 连续3次检测失败 |
| AprilTag 也失败 | 报警停机 | 连续2次失败 |

## 八、部署建议

1. **标定优先**：部署前完成相机标定，获取准确内参
2. **Tag 布局**：在载具固定位置粘贴 2-3 个 AprilTag 作为基准
3. **光照适配**：AprilTag 对光照敏感，准备补光灯
4. **定期校验**：每周运行一次工位坐标校验流程

## 九、参考资源

- AprilTag 官方仓库：https://github.com/AprilRobotics/apriltag
- OpenCV ArUco 文档：https://docs.opencv.org/4.x/d9/d6a/group__aruco.html
- Kalibr 多相机标定工具：https://github.com/ethz-asl/kalibr

---

*本方案作为 TS-FlyAlign 的备用定位方案，增强系统在异常情况下的鲁棒性。*