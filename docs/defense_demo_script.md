# SafeVisionTwin 答辩演示脚本

## 1. 演示目标

本次演示不再把项目表述成“视觉算法结果展示”，而是表述为：

> 面向芯片封装视觉对位工位的安全感知数字孪生系统

演示重点不是 3D 效果，而是以下闭环：

```text
视觉检测 -> Pose 解码 -> Q 质量评分 -> 安全决策 -> TwinSafetyFSM -> Virtual Plant -> Residual
```

## 2. 演示总时长

建议控制在 `3~5` 分钟。

推荐节奏：

1. `30s` 项目定位
2. `45s` 正常补偿
3. `45s` 低质量重拍
4. `45s` 异常报警
5. `30s` 多帧状态机和 realistic plant
6. `30s` 总结创新点

## 3. 开场话术

可直接这样讲：

> 本项目构建了一个面向芯片封装固晶前视觉对位工位的安全感知数字孪生系统。系统将基板、Mark、相机、XYTheta 补偿平台和贴装吸嘴映射到虚拟空间，并持续同步视觉检测结果、Q 质量评分、安全决策、多帧状态机以及 virtual plant 残差变化。与传统只显示设备状态的数字孪生不同，本系统能够根据视觉可信度自动切换执行补偿、减速重拍和异常阻断状态，实现视觉结果到安全控制决策的闭环映射。

## 4. 演示步骤

### 4.1 打开 live dashboard

先展示 live mode 页面，说明系统当前不是静态截图，而是在接收持续状态流。

可说：

> 左侧是工位级 2.5D 示意图，右侧是当前图像与 Mark 检测叠加。下方实时显示 Pose、Q、decision、FSM 状态以及 virtual plant 残差。

### 4.2 正常补偿

切到 `execute_compensation` 样本。

强调点：

- `Q >= 0.955`
- `decision = execute_compensation`
- `fsm_state = NORMAL`
- `residual_after < residual_before`
- `command_raw` 与 `command_applied` 可见

建议原话：

> 这里视觉证据充足，系统允许执行补偿。可以看到补偿前 residual 明显高于补偿后 residual，说明 virtual plant 闭环是有效的。

### 4.3 低质量重拍

切到 `slowdown_recapture` 样本。

强调点：

- `0.650 <= Q < 0.955`
- `decision = slowdown_recapture`
- `fsm_state = RECOVERING`
- 不执行补偿
- 蓝灯或黄灯体现恢复/重拍状态

建议原话：

> 这里不是补偿失败，而是系统判断视觉证据不足，主动进入减速重拍流程。也就是说系统不会在低置信度条件下盲目补偿。

### 4.4 异常报警

切到 `loading_shift_anomaly` 或 `rotation_anomaly`。

强调点：

- `decision = alarm_loading_anomaly` 或 `alarm_rotation_anomaly`
- `fsm_state = ALARM_LOCKED`
- 不执行补偿
- 平台锁定，吸嘴不上料

建议原话：

> 这里输入已经超出安全边界，系统会立刻进入锁定状态。即使后续再收到执行类信号，也必须先 reset 才能解除。这更接近真实设备联调场景。

### 4.5 多帧状态机

展示 `frame_log.csv` 或 dashboard 的 history replay。

强调点：

- 单帧低质量 -> `RECOVERING`
- 连续低质量 -> `RECATURE_REQUIRED`
- 硬异常 -> `ALARM_LOCKED`
- 复位后重新进入恢复链

建议原话：

> 原来的决策只有单帧规则，这里在其上增加了 TwinSafetyFSM，使工位具备多帧安全逻辑，而不是每一帧都独立决策。

### 4.6 realistic plant

切 `plant_mode = realistic`。

强调点：

- `command_raw` 与 `command_applied` 有差异
- 存在 `saturation_triggered`
- 可以通过 `plant_mode.flag` 在线切换 `ideal / realistic`

建议原话：

> 这里不再假设执行器完全理想，而是引入增益偏差、耦合和饱和。这样数字孪生更像工位联调平台，而不只是算法结果播放器。

## 5. 结尾总结

建议原话：

> 因此，本项目的创新点不只在于视觉精度，而在于将视觉定位、质量评分、安全决策、多帧状态机和虚拟执行器统一到工位级数字孪生中，使其能够以准在线方式支撑芯片封装视觉对位工位的联调展示。

## 6. 备选回答

如果评委问“为什么 calibrated 下有时不补偿”，建议回答：

> calibrated 策略下不执行补偿不是失败，而是安全优先策略生效。它的目标不是提高补偿次数，而是避免异常或低置信度条件下的错误补偿。

如果评委问“为什么不是整条产线”，建议回答：

> 本项目刻意聚焦最关键的视觉对位补偿工位。这样既能保证工程可落地，也能把视觉算法、安全决策和 virtual plant 闭环做深做实，而不是做一个范围很大但逻辑空心的整线模型。
