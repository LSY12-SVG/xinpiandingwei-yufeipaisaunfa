# TS-FlyAlign

视觉对位与飞拍补偿最小闭环原型，用于半导体封装载具的 Mark 检测、刚体位姿估计、飞拍补偿仿真和控制指令导出。

## 当前状态

- 检测主路径已改为“候选提取 + 三点几何评分 + 必要时模板回退”，并对模板回退点增加局部圆斑精化，不再依赖全图模板匹配作为唯一方案。
- 静态刚体评测、扰动鲁棒性评测、决策阈值校准、飞拍补偿仿真、闭环 demo、运行时 benchmark 已统一为可复现脚本。
- 质量评分 Q 保持 `0.4*template + 0.3*geometry + 0.2*clarity + 0.1*area`，并新增合成异常样本库用于校准安全阈值。
- `perspective` 子集不再错误地报告刚体 pose 误差，只报告非刚体场景下的 Mark 重投影误差。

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
│   └── vision_subsystem_design.md
├── src/
│   ├── alignment_common.py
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
