# 真实设备接入与切换清单

## 当前软件边界

- 控制器：固高 `GNC-008-G41-G2V01`，逻辑轴 `X/Y/Z/THETA`，物理轴 `X/Y1/Y2/Z/THETA`。
- 相机：海康 `MV-CS050-90GC`，序列号由现场配置，GigE。
- IO：本地 IO 加 `HCB5-1616-DTD01`，映射见 `data/config/io_map.json`。
- GNC 适配器已实现双 Y 同步、方向系数、软限位、反馈读取、到位等待、PSO 配置和 IO 映射。
- 厂商 SDK 函数绑定必须使用设备随附 DLL、头文件和示例完成，不能猜测函数名。

## SDK Bridge 必须实现

复制 `adapters/googol_bridge_template.py`，实现以下项目侧方法：

```text
connect / disconnect / controller_status
read_axis_state / move_group / stop_all
servo / clear_alarm / home_axes
configure_position_trigger
read_inputs / read_outputs / write_output
```

`move_group` 必须保证 Y1/Y2 在控制器层同步下发。所有 Bridge 方法返回厂商调用结果，上层不直接调用 DLL。

## 分阶段启用

1. 复制 `.env.real.example` 为本机私有环境配置，例如 `.env.real.local`，不提交真实令牌。
2. 配置 `SAFEVISION_GNC_BRIDGE` 指向实际 SDK Bridge。
3. 保持 `SAFEVISION_Y2_DIRECTION_CONFIRMED=0`，先进行只读状态检查。
4. 逐点切换急停、门、原点、限位、真空输入，核对 `/api/device/status`。
5. 使用 MotionStudio 完成伺服参数和电子齿轮配置，再进行单轴低速点动。
6. 核对每轴电子齿轮、机械单位和软限位后设置 `SAFEVISION_AXIS_PARAMETERS_CONFIRMED=1`。
7. 根据真实机械避让关系填写 `SAFEVISION_HOME_SEQUENCE`，低速验证后设置 `SAFEVISION_HOME_SEQUENCE_CONFIRMED=1`；顺序必须且只能包含 `X/Y/Z/THETA`，其中 `Y` 会同步回零 Y1/Y2。
8. 确认 Y1/Y2 机械正方向一致后设置 `SAFEVISION_Y2_DIRECTION_CONFIRMED=1`。
9. 执行回零并确认五个物理轴 `homed=true`。
10. 使用至少 9 个点完成仿射标定，记录工作高度、相机型号和序列号。
11. 保存并验证模型坐标映射。
12. 相机先使用连续模式验证图像，再切换 `LINE0` 硬件触发。
13. 使用原材料编号武装一次 PSO 触发，确认 `trace.status=VERIFIED` 后才允许真实补偿。

## 自检

```powershell
python scripts/start_safevision_twin.py --env-file .env.real.local --no-browser
python scripts/check_real_device_readiness.py
```

自检分为：

- `read_only`：控制器、PLC 和反馈读取可用。
- `motion`：安全输入、Y2 方向和写权限满足运动条件。
- `fly_capture`：相机、标定和硬件触发满足飞拍条件。
- `closed_loop`：全部条件满足，允许闭环补偿。

## 关键接口

```text
GET  /api/device/preflight
GET  /api/device/status
POST /api/device/reconnect
POST /api/device/fly-capture/arm
POST /api/camera/control/start
POST /api/camera/control/stop
POST /api/twin/calibration/affine
POST /api/twin/calibration/model-map
```

所有写接口要求 `X-Operator-Id` 和 `X-Device-Token`。相机、控制器或 PLC 断线、轴报警、双 Y 偏差超限、上下文过期或帧关联未核验时，系统必须保持禁止补偿。

## 飞拍触发关联请求

完成硬件触发和回零验收后，每颗物料先武装一次触发上下文：

```http
POST /api/device/fly-capture/arm
X-Operator-Id: engineer-name
X-Device-Token: <engineer token>
Content-Type: application/json

{
  "material_id": "chip-000001",
  "trigger_id": "pso-000001",
  "axis": "Y",
  "position": 128.5
}
```

服务会同时保存 `trigger_id`、`material_id`、控制器位置和武装时间。只有相机处于 `LINE0` 等硬件触发模式且下一帧在上下文有效期内到达时，图像关联才标记为 `VERIFIED`；否则禁止真实补偿。

## 上机前必须补齐

- 固高 SDK Bridge：依据随控制器提供的 DLL、头文件和官方样例实现 `SAFEVISION_GNC_BRIDGE`，不要猜测厂商函数名。
- 电气核对：逐点验证输入极性、急停/门禁常闭逻辑、真空压力、正负限位、报警复位和输出负载电压。
- 运动核对：确认轴号、电子齿轮、机械单位、软限位、回零顺序以及 Y1/Y2 同步方向。
- 标定核对：同一工作高度采集至少 9 个覆盖视野的点，完成像素到平台仿射标定，再验证平台到 Three.js 模型坐标映射。
- 触发核对：示波器或逻辑分析仪确认 PSO0、PSO1 的电平、脉宽、极性和相机 Line0 响应，再进行带 `material_id` 的连续飞拍测试。
