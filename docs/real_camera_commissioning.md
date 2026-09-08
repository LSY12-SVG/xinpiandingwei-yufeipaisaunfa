# 真实相机与数字孪生联调清单

## 当前安全状态

- 相机型号为 `MV-CS050-90GC`，序列号由现场环境配置。
- 调试阶段使用 `CONTINUOUS`，确认稳定后切换 `SOFTWARE_TRIGGER`。
- `LINE0` 只能在 PLC/PSO 接线、极性和急停联锁验收后启用。
- 当前标定文件状态为 `COMMISSIONING_REQUIRED`，系统不会生成毫米补偿命令。

## 接回相机后的顺序

1. 将相机专用网卡和相机配置到同一独立网段。
2. 运行 `python scripts/check_hikrobot_camera.py --serial <camera-serial> --grab-one`。
3. 在 MVS 中完成光源、光圈和焦距调整，再确定固定曝光与固定增益。
4. 将现场参数写入 `data/config/camera_mv_cs050_90gc.json`。
5. 连续运行 30 分钟，确认无断流、黑帧、过曝和持续丢帧。
6. 使用至少 6 个覆盖视野的点拟合像素到平台坐标仿射变换。
7. 验证 X/Y 正负方向、旋转正负方向和补偿误差，再将标定状态设为 `VALID`。

## 仿射标定接口

请求 `POST /api/twin/calibration/affine`：

```json
{
  "camera_id": "camera_top",
  "image_width": 2448,
  "image_height": 2048,
  "pixel_points": [[200, 200], [1200, 200], [2200, 200], [200, 1800], [1200, 1800], [2200, 1800]],
  "stage_points_mm": [[10, 10], [20, 10], [30, 10], [10, 20], [20, 20], [30, 20]],
  "rotation_sign": 1,
  "max_rms_error_mm": 0.1
}
```

标定结果记录矩阵、RMS误差、最大误差、点数、分辨率和版本。分辨率比例不一致或标定无效时，算法只返回像素测量并禁止补偿。

## 实时追踪字段

每个实时结果包含：

- `stream_session_id`
- `capture_id`
- `trigger_id`
- `material_id`
- `camera_frame_id`
- `controller_position_at_capture`

控制器触发前可调用 `POST /api/camera/capture-context`，给下一帧绑定物料编号、触发编号和控制器位置。

## 运行验收

- `/api/camera/status` 中 `connected=true`、`stale=false`。
- 图像质量门无暗帧、过曝、饱和或模糊告警。
- 算法延迟查看 P50/P95/P99，生产验收以 P95 为准。
- 非 OK 结果自动归档到 `data/results/camera_live/ng/`。
- `execution.command_sent=false` 时，数字孪生不得显示平台已经完成补偿。
