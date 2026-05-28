# TS-FlyAlign 飞拍视觉对位补偿子系统

## 1. 模块定位

TS-FlyAlign 面向半导体封装载具对位任务，负责：

- 检测 3 个 Mark 点
- 估计载具刚体偏差 `dx_mm / dy_mm / dtheta_deg`
- 输出质量评分、执行决策和控制指令
- 在飞拍模式下对时序延迟造成的位移误差做补偿仿真

当前仓库中的结果分为三类：

- `synthetic rigid evaluation`: 刚体静态精度
- `robustness evaluation`: 扰动鲁棒性，其中 `perspective` 只做非刚体重投影评测
- `decision quality evaluation`: 质量评分阈值校准与异常阻断验证
- `flying shot simulation`: 时序补偿蒙特卡洛仿真

## 2. 算法流程

### 2.1 Mark 检测

主路径：

```text
图像输入
→ 灰度化
→ 高阈值分割 + 形态学
→ 连通域/轮廓提取候选圆斑
→ 三点几何评分
→ 输出 3 个 Mark 坐标、质量分项和决策
```

回退路径：

```text
若候选不足或几何评分过低
→ 局部模板匹配补充候选
→ 对模板回退点做局部高阈值圆斑精化
→ 重新执行三点评分
```

检测输出包括：

- `marks`
- `quality_score`
- `scores.template_match`
- `scores.geometry`
- `scores.clarity`
- `scores.area_consistency`
- `decision`
- `status`

### 2.2 刚体位姿估计

对检测到的 3 个 Mark 点使用相似刚体模型求解：

```text
模板 Mark
→ estimateAffinePartial2D
→ 旋转角 dtheta
→ 反向解旋转后的平移 dx / dy
→ 刚体残差 rigid_residual_px
```

同时输出：

- `rigid_residual_px`
- `rigid_residual_mm`
- `mark_reprojection_error_px`
- `is_non_rigid`

当 `rigid_residual_px` 超过阈值时，样本标记为非刚体，不纳入刚体 pose 精度统计。

### 2.3 质量评分与安全决策

质量评分使用固定公式：

```text
Q = 0.4 * template_match
  + 0.3 * geometry
  + 0.2 * clarity
  + 0.1 * area_consistency
```

决策层分为两套口径：

- `baseline_policy`：固定阈值 `execute>=0.85`, `recapture>=0.65`
- `calibrated_policy`：根据正常/异常样本分布自动推荐阈值

安全规则优先于 Q 阈值：

- `|dx| > 3 mm` 或 `|dy| > 3 mm`：`alarm_loading_anomaly`
- `|dtheta| > 3 deg`：`alarm_rotation_anomaly`
- 未触发安全报警时，再按 Q 输出 `execute_compensation / slowdown_recapture / alarm_no_compensation`

### 2.4 飞拍补偿

名义补偿公式：

```text
t_center = t_exp / 2 + t_trigger + t_process + t_comm
compensation = dx_vision + vx * t_center / 1000
```

仿真中进一步加入：

- 触发抖动
- 处理时延抖动
- 速度估计误差
- 静态视觉测量误差

输出均值残差和 `P95 residual`，不再使用固定“改善 90%”或固定“补偿后 50 μm”之类的写死结论。

## 3. 数据与标签

### 3.1 synthetic

`data/synthetic/labels_gt.csv` 包含：

- 刚体 GT：`dx_gt_mm / dy_gt_mm / dtheta_gt_deg`
- 扰动元信息
- 最终 3 个 Mark 真值坐标
- `is_non_rigid_gt`

### 3.2 robustness

子集：

- `clean`
- `illumination`
- `noise`
- `blur`
- `occlusion`
- `perspective`

其中：

- 前五类按刚体 pose 误差统计
- `perspective` 只按非刚体 `mark_reprojection_error_px` 统计

### 3.3 decision_anomaly

`data/decision_anomaly/labels_decision_anomaly.csv` 包含三类安全异常：

- `loading_shift_anomaly`：上料平移超过安全范围
- `rotation_anomaly`：载具旋转超过安全范围
- `mark_damage_anomaly`：Mark 污染、缺角或强遮挡

每条标签额外包含：

- `anomaly_type`
- `expected_decision`
- `is_safe_to_execute`
- `reason`

## 4. 当前重跑结果

### 4.1 静态刚体精度

- `ΔX Mean Error = 0.0033 mm`
- `ΔY Mean Error = 0.0036 mm`
- `Δθ Mean Error = 0.0051 deg`
- `Mark reprojection mean / P95 = 0.0789 px / 0.1326 px`

### 4.2 扰动鲁棒性

| subset | detection_rate | ΔX mean (mm) | ΔY mean (mm) | Δθ mean (deg) | P95 position (mm) |
|---|---:|---:|---:|---:|---:|
| clean | 100% | 0.0048 | 0.0050 | 0.0054 | 0.0146 |
| illumination | 100% | 0.0137 | 0.0140 | 0.0109 | 0.0810 |
| noise | 100% | 0.0054 | 0.0052 | 0.0066 | 0.0161 |
| blur | 100% | 0.0031 | 0.0023 | 0.0050 | 0.0096 |
| occlusion | 100% | 0.0053 | 0.0042 | 0.0054 | 0.0139 |

`perspective`：

- `non_rigid_mark_reprojection_mean_px = 0.0874`
- `non_rigid_mark_reprojection_p95_px = 0.1385`
- `non_rigid_rigid_residual_mean_px = 2.8594`

### 4.3 飞拍补偿仿真

| velocity (mm/s) | uncompensated (mm) | compensated mean (mm) | compensated p95 (mm) |
|---|---:|---:|---:|
| 20 | 1.1433 | 0.0191 | 0.0467 |
| 50 | 2.8533 | 0.0483 | 0.1176 |
| 100 | 5.7033 | 0.0960 | 0.2329 |
| 150 | 8.5533 | 0.1422 | 0.3490 |

### 4.4 决策质量评估

评估样本：

- 正常样本：`clean / illumination / blur / occlusion`，共 800 张
- 异常样本：`loading_shift_anomaly / rotation_anomaly / mark_damage_anomaly`，共 240 张

| policy | execute threshold | recapture threshold | unsafe execute | normal execute rate | anomaly block rate |
|---|---:|---:|---:|---:|---:|
| baseline | 0.850 | 0.650 | 19 | 77.75% | 92.08% |
| calibrated | 0.955 | 0.650 | 0 | 50.88% | 100.00% |

当前闭环 demo 默认读取 `data/results/decision_threshold_recommendation.json`，使用 `calibrated_policy`。因此当样本未达到校准执行阈值时，系统会输出 `slowdown_recapture` 而不是盲目补偿。

闭环展示拆成两类口径：

- `baseline`：证明补偿链路有效。当前执行补偿的样本均值从 `2.2631 mm` 降到 `0.0055 mm`，改善 `99.76%`。
- `calibrated`：证明异常阻断有效。当前 demo 执行数为 `0`，原因是样本未达到安全执行阈值或触发上料异常，系统主动进入重拍/报警。

补充展示实验：

- 阈值 Pareto：`execute>=0.955`, `recapture>=0.650` 是异常误执行为 `0` 时的推荐安全阈值。
- Q 消融：`template + geometry` 在当前合成异常库中正常执行保留率最高；`full Q` 保留清晰度和面积一致性，作为更保守的综合质量评分。
- 异常类别阻断：三类异常 calibrated 误执行均为 `0`。

| anomaly type | samples | baseline unsafe execute | calibrated unsafe execute | calibrated block rate |
|---|---:|---:|---:|---:|
| loading_shift_anomaly | 80 | 0 | 0 | 100.00% |
| rotation_anomaly | 80 | 0 | 0 | 100.00% |
| mark_damage_anomaly | 80 | 19 | 0 | 100.00% |

### 4.5 运行时

预加载图像、排除磁盘 I/O 后：

- `detect_only = 10.78 ms/frame`
- `pose_only = 0.04 ms/frame`
- `end_to_end = 10.93 ms/frame`
- `batch throughput = 97.73 fps`

运行时拆解：

| stage | mean ms/frame | share |
|---|---:|---:|
| candidate_extraction | 4.8165 | 92.34% |
| mark_scoring_refinement | 0.3150 | 6.04% |
| pose_decoding | 0.0798 | 1.53% |
| q_scoring | 0.0011 | 0.02% |
| decision_policy | 0.0030 | 0.06% |
| virtual_control_update | 0.0006 | 0.01% |

## 5. 控制接口

当前示例见：

- `data/results/control_command_example.json`

关键字段：

- `quality_score`
- `decision`
- `status`
- `data.measurement`
- `data.residual_estimate`
- `data.rigid_residual_px`
- `data.mark_reprojection_error_px`
- `target_correction`
- `decision_policy.source`
- `decision_reason`

## 6. 约束与边界

- 当前仓库结果以仿真与合成数据为主，不等价于工业现场最终验收结果。
- `perspective` 是非刚体畸变检查，不再解释为“刚体姿态精度变差”。
- 飞拍结果是蒙特卡洛仿真，不是相机实拍回读残差。
- 若后续接入真实设备，应单独补充相机标定、时钟同步、编码器误差和控制器回读验证。
