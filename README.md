# TS-FlyAlign

视觉对位与飞拍补偿最小闭环原型，现已扩展为面向芯片封装视觉对位工位的安全感知数字孪生系统，用于半导体封装载具的 Mark 检测、刚体位姿估计、飞拍补偿仿真、控制指令导出与工位级数字孪生展示。

## 项目介绍

本项目由“工农联盟”团队面向半导体封装固晶环节开发，完整名称为**基于“动态飞拍 + 在线补偿 + NG 剔除”的固晶机视觉定位工艺改善验证工作站**。项目针对传统“走—停—拍”方式带来的节拍损失，以及高速运动下视觉延迟、定位误差和误贴装风险，构建从取晶、运动中采图、位姿解算到补偿贴装或异常分流的单颗工艺闭环。

### 工作流程

```text
取晶与高速运动
  → 位置触发相机与频闪光源
  → Mark 检测与 ΔX / ΔY / Δθ 位姿解算
  → 质量评分 Q 与安全阈值判定
  → 在线补偿贴装 / 降速重拍 / 报警与 NG 分流
  → 数字孪生状态记录与结果回溯
```

### 总体方案

| 层级 | 组成 | 作用 |
| --- | --- | --- |
| 机械执行 | XYTheta 平台、Z 轴、真空贴装头、取晶区、飞拍区、贴装区、NG 区 | 完成芯片吸取、转运、角度修正、贴装和不良品分流 |
| 视觉感知 | 海康工业相机、镜头、频闪光源、OpenCV 算法 | 在连续运动中采图，检测 Mark 并计算位置和角度偏差 |
| 运动控制 | GNC 控制器、伺服驱动器、IO、位置比较输出 | 完成多轴运动、相机触发、阀控、安全互锁和补偿指令执行 |
| 安全决策 | Q 评分、数据校准阈值、异常样本检测、安全状态机 | 决定执行补偿、重拍、报警或 NG 分流，阻止低可信结果进入贴装动作 |
| 数字孪生 | FastAPI、WebSocket、React、Vite、Three.js | 映射真实工位状态，展示图像、位姿、决策、运动过程和补偿残差 |

### 三项核心创新

1. **动态飞拍与时序补偿**：视觉检测嵌入连续运动过程，使用速度与系统延迟估计补偿曝光、处理和通信期间产生的位置偏移，减少停机等待时间。
2. **补偿与 NG 剔除一体化**：视觉结果直接参与 XYTheta 修正；低质量或异常样本在贴装前进入重拍、报警或 NG 流程，形成速度、精度与质量约束下的闭环。
3. **算法与设备数字孪生**：将真实图像、Mark 检测、位姿、Q 分数、安全决策、三轴遥测和虚拟执行残差统一映射到 3D 工位，支持实时监控与历史回溯。

### 当前验证结果

- 端到端算法处理耗时：`10.93 ms/frame`，批处理吞吐率 `97.73 fps`。
- 静态刚体定位平均误差：`ΔX=0.0033 mm`、`ΔY=0.0036 mm`、`Δθ=0.0051°`。
- 在 `100 mm/s` 飞拍仿真中，补偿前误差 `5.7033 mm`，补偿后平均残差 `0.0960 mm`。
- 数据校准阈值为 `execute>=0.955`、`recapture>=0.650`；240 张合成异常样本的误执行数由 `19` 降至 `0`。

以上介绍根据《7.25 创新点后置》比赛汇报内容整理，具体参数以本仓库当前代码、配置和可复现实验结果为准。

### PPT 关键页截图

#### 项目名称与定位

![项目名称与定位](docs/assets/presentation/01-project-overview.jpg)

#### 工作站总体方案

![工作站总体方案](docs/assets/presentation/05-workstation-overview.jpg)

#### 软件系统与算法流程

![软件系统与算法流程](docs/assets/presentation/09-software-stack.jpg)

#### 动态飞拍算法与良品保障机制

![动态飞拍算法与良品保障机制](docs/assets/presentation/32-flyshot-algorithm-innovation.jpg)

#### 飞拍补偿与 NG 剔除一体化工作站

![飞拍补偿与 NG 剔除一体化工作站](docs/assets/presentation/34-equipment-innovation.jpg)

#### 飞拍与补偿算法数字孪生监控

![飞拍与补偿算法数字孪生监控](docs/assets/presentation/35-digital-twin-innovation.jpg)

> 截图原样保留 7 月 25 日比赛汇报时的阶段性数据；算法耗时、Q 阈值和设备接入参数请以本 README 的“当前结果口径”及仓库最新配置为准。

## 当前状态

- 检测主路径已改为“候选提取 + 三点几何评分 + 必要时模板回退”，并对模板回退点增加局部圆斑精化，不再依赖全图模板匹配作为唯一方案。
- 静态刚体评测、扰动鲁棒性评测、决策阈值校准、飞拍补偿仿真、闭环 demo、运行时 benchmark 已统一为可复现脚本。
- 质量评分 Q 保持 `0.4*template + 0.3*geometry + 0.2*clarity + 0.1*area`，并新增合成异常样本库用于校准安全阈值。
- `perspective` 子集不再错误地报告刚体 pose 误差，只报告非刚体场景下的 Mark 重投影误差。
- 新增 `SafeVisionTwin`：将基板、Mark、相机、XYTheta 平台、Q 质量评分、安全决策和 virtual plant residual 映射到工位级 dashboard 与日志。

## 目录

```text
TS-FlyAlign/
├── data/
│   ├── synthetic/          # 刚体合成数据与 labels_gt.csv
│   ├── robustness/         # 6 个扰动子集与 labels_robustness.csv
│   ├── decision_anomaly/   # 决策异常样本库与 labels_decision_anomaly.csv
│   ├── template/           # 标准载具模板与 Mark 坐标
│   └── results/            # 所有评测结果、JSON 示例和可视化
├── docs/
│   ├── vision_subsystem_design.md
│   └── digital_twin_system_design.md
├── src/
│   ├── alignment_common.py
│   ├── safe_vision_twin.py
│   ├── detect_mark.py
│   ├── estimate_pose.py
│   ├── generate_synthetic_data.py
│   ├── generate_robustness_data.py
│   ├── generate_decision_anomaly_data.py
│   ├── evaluate_robustness.py
│   ├── evaluate_decision_quality.py
│   ├── decision_policy.py
│   ├── simulate_flying_shot.py
│   ├── demo_control_loop.py
│   ├── runtime_benchmark.py
│   └── ablation_study.py
├── visual_twin_dashboard.py
└── run_all.py
```

## 快速复现

```bash
python run_all.py
```

关键脚本：

- `python src/generate_synthetic_data.py`
- `python src/estimate_pose.py`
- `python src/generate_robustness_data.py`
- `python src/evaluate_robustness.py`
- `python src/generate_decision_anomaly_data.py`
- `python src/evaluate_decision_quality.py`
- `python src/simulate_flying_shot.py`
- `python src/demo_control_loop.py`
- `python src/runtime_benchmark.py`
- `python visual_twin_dashboard.py --build-only`
- `streamlit run visual_twin_dashboard.py`

## SafeVisionTwin

`SafeVisionTwin` 聚焦芯片封装固晶 / Flip-Chip 贴装前的 `VisionAlignmentStation`，不是整厂级仿真，也不是复杂 CAD 机械仿真。它复用现有视觉与决策链路，生成工位级数字孪生状态：

- `Vision Processor`: Mark 检测、三点评分、Pose 解码
- `Decision Engine`: calibrated 阈值、Q 评分、安全决策
- `Virtual Plant`: execute 时计算补偿前后 residual；recapture 和 alarm 不记为补偿失败
- `Twin State Logger`: `frame_log.csv`、`frame_state.json`、`frame_state_examples.json`
- `Digital Twin Dashboard`: 2.5D 工位示意图、检测叠加、Pose/Q/Decision、residual 曲线、baseline vs calibrated 摘要

准在线升级后新增：

- `scripts/run_twin_stream.py`: 准实时状态流，持续更新 `frame_state.json` 和 `frame_log.csv`
- `scripts/twin_state_server.py`: `FastAPI + WebSocket` 状态服务，提供 `/state/latest`、`/state/history` 和 `/ws`
- `safevision_twin/safety_fsm.py`: 多帧安全状态机，支持 `NORMAL / RECOVERING / RECATURE_REQUIRED / ALARM_LOCKED / MANUAL_CHECK_REQUIRED`
- `safevision_twin/plant_models.py`: `ideal / realistic` 两种 virtual plant 模式，支持增益偏差、轴耦合、延迟和饱和

数字孪生产物目录：

- `data/results/digital_twin/frame_state.json`
- `data/results/digital_twin/frame_log.csv`
- `data/results/digital_twin/frame_state_examples.json`
- `data/results/digital_twin/twin_state_schema.json`
- `data/results/digital_twin/visual_twin_report.png`
- `data/results/digital_twin/demo_frames/`

实时联调入口：

- `python scripts/run_twin_stream.py --source synthetic_demo --fps 2 --loop --plant-mode realistic`
- `python scripts/run_twin_demo_scenario.py --scenario normal_compensation --loop --plant-mode realistic`
- `python scripts/run_twin_stream.py --source real_images --image_dir path/to/images --plant-mode ideal`
- `python scripts/twin_state_server.py`
- `streamlit run visual_twin_dashboard.py`

React/Three.js 工位数字孪生大屏：

```bash
python scripts/twin_state_server.py
python scripts/run_twin_demo_scenario.py --scenario normal_compensation --loop --plant-mode realistic
cd twin_web
npm install
npm run dev
```

浏览器打开 `http://127.0.0.1:5173`。构建后可通过 `http://127.0.0.1:8765/twin/web` 访问。

## 当前结果口径

以下结果均来自仓库内现有脚本重跑后的真实输出，不包含人工写死的改善比例或旧版口径。

### 静态刚体精度

- `ΔX Mean Error`: `0.0033 mm`
- `ΔY Mean Error`: `0.0036 mm`
- `Δθ Mean Error`: `0.0051 deg`
- `Mark reprojection mean / P95`: `0.0789 px / 0.1326 px`

### 扰动鲁棒性

- `clean`: `ΔX=0.0048 mm`, `ΔY=0.0050 mm`, `Δθ=0.0054 deg`, `P95 position=0.0146 mm`
- `illumination`: `ΔX=0.0137 mm`, `ΔY=0.0140 mm`, `Δθ=0.0109 deg`, `P95 position=0.0810 mm`
- `noise`: `ΔX=0.0054 mm`, `ΔY=0.0052 mm`, `Δθ=0.0066 deg`, `P95 position=0.0161 mm`
- `blur`: `ΔX=0.0031 mm`, `ΔY=0.0023 mm`, `Δθ=0.0050 deg`, `P95 position=0.0096 mm`
- `occlusion`: `ΔX=0.0053 mm`, `ΔY=0.0042 mm`, `Δθ=0.0054 deg`, `P95 position=0.0139 mm`
- `perspective`: 仅报告非刚体场景 `Mark reprojection mean=0.0874 px`, `P95=0.1385 px`

### 飞拍补偿仿真

基于 `t_exp=2 ms`, `t_trigger=1 ms`, `t_process=50 ms`, `t_comm=5 ms`，并加入时序抖动、速度估计误差和静态测量误差：

- `20 mm/s`: 未补偿 `1.1433 mm`，补偿后均值残差 `0.0191 mm`，`P95=0.0467 mm`
- `50 mm/s`: 未补偿 `2.8533 mm`，补偿后均值残差 `0.0483 mm`，`P95=0.1176 mm`
- `100 mm/s`: 未补偿 `5.7033 mm`，补偿后均值残差 `0.0960 mm`，`P95=0.2329 mm`
- `150 mm/s`: 未补偿 `8.5533 mm`，补偿后均值残差 `0.1422 mm`，`P95=0.3490 mm`

### 运行时

预加载图像、排除磁盘 I/O 后：

- `detect_only`: `10.78 ms/frame`
- `pose_only`: `0.04 ms/frame`
- `end_to_end`: `10.93 ms/frame`
- `batch throughput`: `97.73 fps`
- runtime breakdown: candidate extraction `4.82 ms/frame`, mark scoring/refinement `0.32 ms/frame`, pose decoding `0.08 ms/frame`, Q scoring `0.001 ms/frame`, decision policy `0.003 ms/frame`

### 决策质量与阈值校准

基于 `clean / illumination / blur / occlusion` 的 800 张正常样本，以及 240 张合成异常样本：

- 固定阈值 baseline：`execute>=0.85`, `recapture>=0.65`
- 数据校准阈值：`execute>=0.955`, `recapture>=0.650`
- baseline 异常误执行数：`19`
- calibrated 异常误执行数：`0`
- calibrated 正常样本执行率：`50.88%`
- calibrated 异常阻断率：`100.0%`

新增展示实验：

- 阈值 Pareto：`execute>=0.955`, `recapture>=0.650` 是“异常误执行为 0”约束下推荐点。
- Q 消融：`template + geometry` 在当前合成异常中保留正常执行率最高；`full Q` 作为综合质量评分保留了清晰度和面积一致性，但执行阈值更保守。
- 异常类别阻断：`loading_shift_anomaly / rotation_anomaly / mark_damage_anomaly` 三类 calibrated 误执行均为 `0`，阻断率均为 `100%`。

控制闭环 demo 同时输出两套展示：

- `baseline`：证明允许执行补偿时能降低残差；执行样本均值 `2.2631 mm -> 0.0055 mm`，改善 `99.76%`。
- `calibrated`：证明安全策略会主动重拍/报警；当前 5 张 demo 样本执行数为 `0`，这是安全策略生效，不是补偿失败。

`calibrated` 默认读取 `data/results/decision_threshold_recommendation.json`。如果该文件不存在，则回退到固定阈值 baseline。

## Digital Twin Demo Modes

- `normal_compensation`: `Q >= 0.955` 且 pose 正常，状态灯绿色，virtual plant 执行 XYTheta 补偿，`residual_after < residual_before`
- `low_quality_recapture`: `0.650 <= Q < 0.955`，状态灯黄色，不执行补偿，显示减速重拍
- `anomaly_alarm`: `loading_shift_anomaly / rotation_anomaly / mark_damage_anomaly` 进入红灯报警，不执行补偿

## 海康 MVS 相机接入

当前适配器按 `MV-CS050-90GC`、GigE、BGR8 输出实现，默认仅使用连续取图调试模式，不会启用 PLC/PSO 外触发。

```powershell
# 只读枚举，不打开相机
python scripts/check_hikrobot_camera.py

# 枚举成功后获取并保存一帧
python scripts/check_hikrobot_camera.py --grab-one

# 指定序列号，避免多相机环境连错设备
python scripts/check_hikrobot_camera.py --serial <camera-serial> --grab-one
```

启动状态服务后，实时采集线程会自动重连相机，并提供：

- `/api/camera/status`：连接状态、帧率、序列号、IP、处理耗时和错误原因。
- `/api/camera/latest.jpg`：最新相机原图。
- `/api/camera/result.jpg`：最新算法标注结果图。
- `/api/twin/latest` 与 `/ws`：每次实时图像处理后更新的 TwinState。

最新原图、结果图和状态同时原子保存到 `data/results/camera_live/`。采集与算法之间使用容量为 1 的队列，只处理最新帧，防止延迟累积。

真实相机参数、图像质量门、仿射标定、帧追踪和NG归档的现场步骤见 `docs/real_camera_commissioning.md`。

投产前按以下顺序验收：

1. 相机使用 PoE 供电或独立 `12-24 VDC` 供电，并连接独立千兆网卡。
2. 在 MVS 客户端确认相机可见、IP 与网卡同网段、连续取图稳定。
3. 将枚举得到的序列号写入 `SAFEVISION_CAMERA_SERIAL`。
4. 先使用 `SAFEVISION_CAMERA_MODE=CONTINUOUS`，再验证 `SOFTWARE_TRIGGER`。
5. 只有完成 PLC/PSO 接线、极性和急停联锁验证后，才允许改为 `LINE0`。

## Janus 三轴只读遥测

当前 `EasyAutoSystem/Triton` 项目按只读方式接入，不替代原控制电脑，也不会发送运动、回零、伺服、复位、IO 或触发命令。设备编号由现场环境配置，轴反馈字段为：

- 推料轴：`data_10401`
- 流水线轴：`data_10402`
- 分料轴：`data_10403`

先在 MotionStudio/EasyAutoSystem 中把上述字段，以及对应 `100xx / 103xx / 105xx / 106xx` 字段配置为约 `200 ms` 周期反馈。控制电脑与数字孪生电脑需在同一局域网，并允许 Janus HTTP/WebSocket 端口通过防火墙。

```powershell
# 把地址替换为“运行 Janus 的控制电脑”IP，不是 GNC 控制器 IP。
python scripts/check_janus_telemetry.py --url ws://192.168.1.20/websocket
```

诊断结果必须同时满足 `connected=true`、`telemetry_fresh=true`、`telemetry_complete=true`，才会在前端标记为“Janus 实时”。配置入口见 `.env.janus-readonly.example` 和 `data/config/janus_telemetry.json`。

3D 模型采用离散工艺节点切换：五个真实总装分别对应吸取、抬起、拍照、良品放置和次品放置，不展示两个节点之间的推测运动，也不执行模型淡入淡出。现场确认 EasyAutoSystem 的实际工艺节点变量后，将其写入 `model_state_mapping.source_field` 并核对值映射；节点字段缺失、遥测过期或值未知时，模型保持当前状态，不猜测设备动作。

## 本机位置越点软件触发

真实联调采用“原控制电脑负责运动，本机只读 Janus 轴反馈并触发本机海康相机”的边界。后端已提供默认关闭的 `PositionTriggerCoordinator`：材料显式布防后，只有相机处于 `SOFTWARE_TRIGGER`、遥测在线且新鲜、指定轴按设定方向越过拍照点时才触发一次。触发前会绑定材料号、触发号、三轴位置和遥测时间，成功采集后的 `TwinState.trace.association_status` 为 `VERIFIED_SOFTWARE_TRIGGER`。

- `GET /api/flyshot/status`：查看配置、互锁、最近采样、最近触发和 P50/P95 延迟。
- `POST /api/flyshot/configure`：设置拍照轴、点位、方向、迟滞、遥测时效和提前量。
- `POST /api/flyshot/arm`：为单颗材料布防一次触发。
- `POST /api/flyshot/disarm`：取消布防。

默认参数位于 `data/config/local_position_trigger.json`，现场步骤见 `docs/local_software_flyshot.md`。首次联调必须保持 `enabled=false`，先低速确认轴单位、方向和拍照点；Janus 约 `200 ms` 的反馈周期只适合低速验证，高速飞拍需提升反馈频率或改用控制器 PSO 硬件触发。

## 结果文件

- `data/results/evaluation_results.csv`
- `data/results/robustness_results.csv`
- `data/results/robustness_summary.csv`
- `data/results/flying_shot_results.csv`
- `data/results/runtime_benchmark.csv`
- `data/results/runtime_breakdown.csv`
- `data/results/decision_quality_results.csv`
- `data/results/decision_quality_summary.csv`
- `data/results/decision_confusion_matrix.csv`
- `data/results/decision_threshold_pareto.csv`
- `data/results/q_score_ablation.csv`
- `data/results/q_score_threshold_ablation.csv`
- `data/results/anomaly_block_table.csv`
- `data/results/decision_threshold_recommendation.json`
- `data/results/decision_quality_report.png`
- `data/results/decision_threshold_pareto.png`
- `data/results/q_score_ablation.png`
- `data/results/anomaly_block_table.png`
- `data/results/control_command_example.json`
- `data/results/control_loop_demo/control_loop_summary.json`
- `data/results/control_loop_demo/baseline/control_loop_summary.json`
- `data/results/control_loop_demo/calibrated/control_loop_summary.json`
- `data/results/control_loop_demo/control_loop_policy_comparison.json`

## 边界说明

- `synthetic` 和 `robustness` 都是仿真数据，不代表真实工业现场误差上限。
- `perspective` 被视为非刚体场景，用于验证“检测与重投影稳定性”，不是刚体 pose 精度结论。
- 飞拍结果来自蒙特卡洛仿真，不是实拍线上测试数据。
