# SafeVisionTwin 准在线升级说明

## 1. 升级目标

本次升级将 `SafeVisionTwin` 从离线数字孪生演示推进为准在线工位孪生联调平台。核心变化不是重写视觉算法，而是在现有检测、Pose 解码、Q 评分和安全决策之上补三层能力：

- 实时状态流
- 多帧安全状态机
- 更真实的 virtual plant

## 2. 新增模块

### 2.1 实时状态流

新增脚本：

- `scripts/run_twin_stream.py`
- `scripts/twin_state_server.py`

作用：

- `run_twin_stream.py` 按帧读取 `synthetic_demo` 或 `real_images`
- 每帧调用已有视觉链路和新 FSM / plant
- 持续覆盖 `data/results/digital_twin/frame_state.json`
- 持续追加 `data/results/digital_twin/frame_log.csv`
- 通过 `FastAPI + WebSocket` 提供最新状态和历史接口

支持参数：

- `--fps`
- `--loop`
- `--source synthetic_demo|real_images`
- `--image_dir`
- `--plant-mode ideal|realistic`

### 2.2 多帧安全状态机

新增：

- `safevision_twin/safety_fsm.py`
- `tests/test_safety_fsm.py`

FSM 状态：

- `NORMAL`
- `RECOVERING`
- `RECATURE_REQUIRED`
- `ALARM_LOCKED`
- `MANUAL_CHECK_REQUIRED`

主要规则：

- 单帧 `execute_compensation` 且高 Q -> `NORMAL`
- 单帧 `slowdown_recapture` -> `RECOVERING`
- 连续 2 次 `slowdown_recapture` -> `RECATURE_REQUIRED`
- `alarm_loading_anomaly` / `alarm_rotation_anomaly` -> 立即 `ALARM_LOCKED`
- `alarm_no_compensation` 首次 -> `MANUAL_CHECK_REQUIRED`
- 连续通用异常达到阈值 -> `ALARM_LOCKED`
- `ALARM_LOCKED` 需要 `reset.flag` 解除
- 连续高质量 execute 达到确认帧数后才从恢复态回到 `NORMAL`

FSM 不替换原单帧 Decision Engine，而是在其上输出：

- `fsm_state`
- `fsm_reason`
- `recapture_count`
- `anomaly_count`
- `effective_decision`

### 2.3 更真实的 virtual plant

新增：

- `safevision_twin/plant_models.py`

支持两种模式：

- `ideal`
- `realistic`

`realistic` 引入：

- `servo_gain_error`
- `axis_coupling`
- `command_delay_frames`
- `command_saturation`

状态字段新增：

- `plant_mode`
- `command_raw`
- `command_applied`
- `actuator_delay`
- `saturation_triggered`

## 3. Dashboard 升级

`visual_twin_dashboard.py` 新增两种运行方式：

- `Live`
- `Replay`

### 3.1 Live

- 读取本地 `frame_state.json` / `frame_log.csv`，或通过 `http://127.0.0.1:8765`
- 使用 Streamlit fragment 定时刷新
- 支持显示 latest frame 和 history replay
- 支持写入 `reset.flag` 与 `plant_mode.flag`

### 3.2 Replay

- 基于离线 `synthetic_demo` 生成一套稳定答辩样例
- 支持 `ideal / realistic` 切换
- 保留原有总览图和示意图能力

## 4. 真实图像接入

`run_twin_stream.py` 已支持：

- `--source real_images`
- `--image_dir path/to/images`

行为：

- 逐张读取真实图
- 尝试运行已有 Mark 检测
- 成功则按实时状态处理
- 失败不终止流程，而是写入 `alarm_no_compensation`

## 5. 文件变化

新增：

- `safevision_twin/__init__.py`
- `safevision_twin/runtime.py`
- `safevision_twin/safety_fsm.py`
- `safevision_twin/plant_models.py`
- `scripts/run_twin_stream.py`
- `scripts/twin_state_server.py`
- `tests/test_safety_fsm.py`
- `docs/twin_realtime_upgrade.md`

更新：

- `visual_twin_dashboard.py`
- `src/safe_vision_twin.py`
- `data/results/digital_twin/twin_state_schema.json`
- `data/results/digital_twin/frame_state_examples.json`

## 6. 运行方式

生成 replay 资产：

```bash
python visual_twin_dashboard.py --build-only --regenerate --plant-mode realistic
```

启动实时流：

```bash
python scripts/run_twin_stream.py --source synthetic_demo --fps 2 --loop --plant-mode realistic
```

启动状态服务：

```bash
python scripts/twin_state_server.py
```

启动 dashboard：

```bash
streamlit run visual_twin_dashboard.py
```

## 7. 当前定位

升级后的系统仍然保持“轻量、可运行、可复现”的工位级数字孪生定位，不引入 ROS、Unity、OPC UA 或复杂 3D 引擎。重点是让视觉质量、位姿偏差、安全决策、执行器响应和残差变化能够以准在线方式持续映射到虚拟工位状态中。
