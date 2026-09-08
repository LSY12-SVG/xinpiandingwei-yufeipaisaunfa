# SafeVisionTwin 演示操作步骤

## 1. 演示前准备

在项目根目录：

```bash
cd TS-FlyAlign
```

建议先确认 replay 资产存在：

```bash
python visual_twin_dashboard.py --build-only --regenerate --plant-mode realistic
```

## 2. 现场 live 演示流程

### 2.1 启动实时状态流

```bash
python scripts/run_twin_stream.py --source synthetic_demo --fps 2 --loop --plant-mode realistic
```

如果要接真实图像目录：

```bash
python scripts/run_twin_stream.py --source real_images --image_dir data/robustness/clean/images --fps 2 --plant-mode ideal
```

说明：

- 默认会重置当前 live `frame_log.csv`
- `frame_state.json` 始终保留最新一帧
- `--append-history` 可保留旧 live 会话历史

### 2.2 启动状态服务

```bash
python scripts/twin_state_server.py
```

可用接口：

- `http://127.0.0.1:8765/state/latest`
- `http://127.0.0.1:8765/state/history`
- `ws://127.0.0.1:8765/ws`

### 2.3 启动 dashboard

```bash
streamlit run visual_twin_dashboard.py
```

进入后建议：

1. 选择 `Live`
2. `Live source` 选 `State server`
3. `Plant mode` 先选 `realistic`
4. `Latest frame` 先演示实时状态
5. 再切 `History replay` 展示异常回放

## 3. 现场切换动作

### 3.1 切换 plant mode

dashboard 侧边栏选择：

- `realistic`
- `ideal`

点击 `Apply Plant Mode`

系统会写入：

- `data/results/digital_twin/plant_mode.flag`

实时流检测到后会切换执行器模型。

### 3.2 复位 FSM

dashboard 点击 `Reset FSM`

系统会写入：

- `data/results/digital_twin/reset.flag`

实时流读取后会清除 `ALARM_LOCKED`，重新进入恢复链。

## 4. 回放模式

如果现场不想依赖实时流，可直接使用 `Replay`：

1. dashboard 切 `Replay`
2. 选择样本帧
3. 依次展示：
   - `normal_compensation`
   - `low_quality_recapture`
   - `loading_anomaly_alarm`
   - `rotation_anomaly_alarm`
   - `mark_damage_alarm`

## 5. 自动视频导出

### 5.1 从 replay 资产导出

```bash
python scripts/export_twin_demo_video.py --source replay
```

输出：

- `data/results/digital_twin/safevision_twin_demo.mp4`

### 5.2 从最近一次 live 会话导出

```bash
python scripts/export_twin_demo_video.py --source latest_session
```

### 5.3 从指定 session 导出

```bash
python scripts/export_twin_demo_video.py --source session --session-id 20260528-144357
```

可调参数：

- `--fps`
- `--seconds-per-panel`
- `--output`

## 6. 推荐答辩演示顺序

1. 先展示 live mode，证明系统是持续更新的
2. 再展示 normal / recapture / alarm 三种路径
3. 然后展示 FSM 状态和 history replay
4. 最后切换 realistic / ideal，对比 `command_raw` 和 `command_applied`
5. 若时间紧，用自动导出视频兜底

## 7. 兜底方案

如果现场网络、浏览器或 Streamlit 页面不稳定，可直接展示：

- `data/results/digital_twin/visual_twin_report.png`
- `data/results/digital_twin/safevision_twin_demo.mp4`
- `docs/defense_demo_script.md`

这样仍然能完整说明系统结构、演示路径和创新点。
