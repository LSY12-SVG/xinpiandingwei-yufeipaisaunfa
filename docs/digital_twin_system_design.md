# SafeVisionTwin 系统设计

## 1. 定位

`SafeVisionTwin` 是一个面向芯片封装固晶 / Flip-Chip 贴装前视觉对位工位的安全感知数字孪生系统。它不是整厂级数字孪生，也不是复杂 CAD 机械仿真，而是围绕 `VisionAlignmentStation` 的工位级可运行展示系统。

系统目标是把现有视觉算法、Q 质量评分、安全决策与虚拟 XYTheta 补偿闭环映射到可视化工位状态中，用于答辩展示和结果复现。

## 2. 总体流程

```text
基板进入工位
  -> 相机飞拍 Mark
  -> Mark 检测
  -> Pose 解码 dx/dy/dtheta
  -> 计算 Q 质量评分
  -> 安全决策
  -> execute / slowdown_recapture / alarm
  -> virtual XYTheta 补偿
  -> 输出 residual_before / residual_after
  -> dashboard 与日志更新
```

## 3. 模块划分

### 3.1 Vision Processor

复用现有 `detect_mark.py` 和 `estimate_pose.py`：

- 候选提取 + 三点几何评分 + 模板回退 + 局部圆斑精化
- Pose 解码输出 `dx_mm / dy_mm / dtheta_deg`
- 质量评分保留 `Q = 0.4*template + 0.3*geometry + 0.2*clarity + 0.1*area`

输出字段：

- `mark_points`
- `template_score`
- `geometry_score`
- `clarity_score`
- `area_score`
- `Q`
- `dx_mm`
- `dy_mm`
- `dtheta_deg`

### 3.2 Decision Engine

复用 `decision_policy.py` 的 calibrated 阈值：

- `execute_threshold = 0.955`
- `recapture_threshold = 0.650`

决策规则：

- `Q >= 0.955` 且 pose 正常 -> `execute_compensation`
- `0.650 <= Q < 0.955` -> `slowdown_recapture`
- `Q < 0.650` -> `alarm_no_compensation`
- `|dx| > 3 mm` 或 `|dy| > 3 mm` -> `alarm_loading_anomaly`
- `|dtheta| > 3 deg` -> `alarm_rotation_anomaly`

每帧同时输出 `decision_reason`，用于解释为什么执行、重拍或阻断。

### 3.3 Virtual Plant

复用 `demo_control_loop.py` 中的虚拟控制闭环：

```text
vision measurement
  -> target correction command
  -> virtual plant apply
  -> residual_after
```

约束：

- 只有 `execute_compensation` 才计算 `residual_after`
- `slowdown_recapture` 和 `alarm_xxx` 不记为补偿失败
- 红灯和黄灯状态下平台锁定，不下发补偿量

### 3.4 Twin State Logger

核心文件：

- `data/results/digital_twin/frame_state.json`
- `data/results/digital_twin/frame_log.csv`
- `data/results/digital_twin/frame_state_examples.json`
- `data/results/digital_twin/twin_state_schema.json`

状态字段覆盖：

- 帧号、时间戳、图像路径
- Mark 点和 Q 子分项
- Pose
- 决策与决策原因
- `residual_before / residual_after`
- `compensation_executed`
- `anomaly_type`
- `latency_ms`

### 3.5 Digital Twin Dashboard

入口文件：

- `visual_twin_dashboard.py`

布局：

- 左上：2.5D 工位示意图
- 右上：当前图像与 Mark 叠加
- 左下：Pose、residual、virtual command
- 右下：Q 评分、decision、decision_reason、anomaly_type、latency
- 底部：residual 曲线、决策时间线、baseline vs calibrated 摘要

## 4. 工位建模

工位示意采用轻量 2.5D 绘制，不引入复杂 CAD：

```text
PackagingLine
  Loader
  Conveyor
  VisionAlignmentStation
    Camera
    Light
    Substrate
    Fiducial Marks
    XYTheta Stage
    Decision Panel
  DieAttachStation
    Pick Head
    Nozzle
  AOIStation
```

重点突出 `VisionAlignmentStation`，通过箭头和状态灯表达：

- 红色箭头：补偿前偏差
- 橙色箭头：补偿指令
- 绿色箭头：补偿后残差
- 绿色灯：execute
- 黄色灯：recapture
- 红色灯：alarm

## 5. 演示模式

### 5.1 正常补偿

- 样本来源：`clean`
- 条件：`Q >= 0.955`
- 输出：`execute_compensation`
- 结果：显示补偿前后 residual 下降

### 5.2 低质量重拍

- 样本来源：`illumination`
- 条件：`0.650 <= Q < 0.955`
- 输出：`slowdown_recapture`
- 结果：不执行补偿，黄色状态灯

### 5.3 异常报警

样本来源：

- `loading_shift_anomaly`
- `rotation_anomaly`
- `mark_damage_anomaly`

输出：

- `alarm_loading_anomaly`
- `alarm_rotation_anomaly`
- `alarm_no_compensation`

结果：平台锁定，吸嘴不上料，红色状态灯。

## 6. 关键结果

复用当前仓库已验证结果：

- 静态刚体精度：`ΔX=0.0033 mm`, `ΔY=0.0036 mm`, `Δθ=0.0051 deg`
- `illumination`：约 `0.033 mm -> 0.014 mm`
- baseline 异常误执行：`19`
- calibrated 异常误执行：`0`
- calibrated 正常执行率：`50.88%`
- calibrated 异常阻断率：`100%`
- 端到端运行时间：约 `10.76~10.93 ms/frame`

数字孪生演示中，`normal_compensation` 显示补偿链路有效，`calibrated` 下的 recapture 和 alarm 样本展示安全阻断能力。

## 7. 复现方式

生成数字孪生产物：

```bash
python visual_twin_dashboard.py --build-only --regenerate
```

启动 dashboard：

```bash
streamlit run visual_twin_dashboard.py
```

一键全链路复现：

```bash
python run_all.py
```

## 8. 创新点包装

### 8.1 工位级视觉安全数字孪生

不是泛化整厂仿真，而是聚焦芯片封装中最关键的视觉对位补偿工位。

### 8.2 视觉质量驱动的孪生状态

将 `template / geometry / clarity / area / Q` 映射为孪生状态，使孪生系统具备视觉可信度认知。

### 8.3 安全决策驱动的虚拟控制闭环

系统不只输出补偿量，还能根据质量评分和安全边界切换执行、重拍和报警。

### 8.4 异常样本回放与阈值标定

利用三类异常样本完成阈值标定，实现 `异常误执行 19 -> 0`，证明 calibrated 策略以安全优先。
