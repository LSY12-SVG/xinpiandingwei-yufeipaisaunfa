# 本机位置越点软件触发底座

## 数据链

```text
原控制电脑驱动机构
  -> Janus 发布轴反馈
  -> 本机 PositionTriggerCoordinator 判断越过拍照点
  -> 本机调用海康 TriggerSoftware
  -> CameraStreamService 获取唯一对应帧
  -> 本机算法分析
  -> TwinState / WebSocket / 结果图更新
```

该链路不向原控制器发送运动、回零、复位或 IO 命令。`JanusReadOnlyMotionAdapter`
始终是只读适配器。

## 启用前配置

1. 相机先在 MVS 中验证连续取图，再验证软件触发。
2. 服务环境设置 `SAFEVISION_CAMERA_MODE=SOFTWARE_TRIGGER`。
3. 在 `data/config/local_position_trigger.json` 中确认：
   - `axis`：Janus 轴 key，当前可选 `feed / conveyor / sort`。
   - `position`：拍照位置，单位与 Janus 反馈一致。
   - `direction`：`POSITIVE / NEGATIVE / ANY`。
   - `hysteresis`：进入越点判定前必须离目标点的距离。
   - `maximum_telemetry_age_ms`：允许用于触发的最大遥测年龄。
   - `lead_time_ms`：按当前速度向前预测的补偿时间，首次联调保持 `0`。
4. 低速空载试验确认方向和点位后，才把 `enabled` 改为 `true`。

环境变量可覆盖 JSON：

```powershell
$env:SAFEVISION_POSITION_TRIGGER_ENABLED="1"
$env:SAFEVISION_POSITION_TRIGGER_AXIS="conveyor"
$env:SAFEVISION_POSITION_TRIGGER_POSITION="125.0"
$env:SAFEVISION_POSITION_TRIGGER_DIRECTION="POSITIVE"
$env:SAFEVISION_POSITION_TRIGGER_MAX_TELEMETRY_AGE_MS="100"
$env:SAFEVISION_POSITION_TRIGGER_LEAD_TIME_MS="0"
```

## 接口

- `GET /api/flyshot/status`：配置、相机/遥测互锁、最近采样和最近触发。
- `POST /api/flyshot/configure`：修改越点参数，必须先解除布防。
- `POST /api/flyshot/arm`：为一个 `material_id` 布防一次拍照。
- `POST /api/flyshot/disarm`：取消当前布防。
- `POST /api/device/fly-capture/arm`：兼容入口，配置点位并布防本机软件触发。

写接口继续使用 `X-Device-Token` 和 `X-Operator-Id`。示例：

```powershell
$headers = @{
  "X-Device-Token" = $env:SAFEVISION_ENGINEER_TOKEN
  "X-Operator-Id" = "commissioning_engineer"
}

$body = @{
  material_id = "chip-000001"
  trigger_id = "local-chip-000001"
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8765/api/flyshot/arm" `
  -Method Post `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```

## 必须满足的互锁

触发只有在以下条件全部成立时执行：

- 功能配置已启用。
- 相机流运行且相机已连接。
- 相机模式为 `SOFTWARE_TRIGGER`。
- Janus 遥测在线且未过期。
- 配置轴存在于真实反馈。
- 材料已显式布防。
- 轴按指定方向从目标点一侧越过目标位置。
- 当前材料未触发过，且冷却时间结束。

每次触发先登记 `trigger_id / material_id / controller_position`，再调用相机。
算法结果的 `TwinState.trace.association_status` 应为
`VERIFIED_SOFTWARE_TRIGGER`。任何互锁失败都不拍照，并在
`/api/flyshot/status` 的 `last_error` 中给出原因。

## 联调顺序

1. `enabled=false`，只看 `/api/device/status` 的轴反馈方向和单位。
2. 软件触发模式下手动调用相机触发，确认一触发只返回一帧。
3. 空载、低速、远离极限位置，确认越点只触发一次。
4. 对比 `trigger_position_error` 和结果图时间戳。
5. 测量 100 次触发的 P50/P95 延迟，再决定 `lead_time_ms`。
6. 最后接入材料号来源，并验证结果不会绑定到下一颗晶粒。

软件触发的空间误差近似为 `轴速度 x 总触发延迟`。如果 Janus 实际反馈仍为
`200 ms` 周期，该方案只能用于低速联调；高速高精度飞拍需要更高频反馈或控制器
PSO 硬件触发。
