# 最终评估

## 设置

- **种子**：4001–4012，此前任何实验都没有用过。所有配置在运行前固定，没有根据这批结果做任何调整。
- **计时**：固定计时，结果可逐位复现。
- **统计**：括号内为 Wilson 95% 置信区间，p 为与基线逐次配对的精确 McNemar 检验。
- **方法**：只用控制与优化方法，没有使用学习。

| 任务 | 基线 | 最终配置 |
| --- | --- | --- |
| 接球（60 g，直径 50 mm），无风 / 持续风 / 阵风 | 原风扰流程 `wind_catch.py`：`ls` 观测器 + 0.08 m 回退 + 接触后闭指 | `wind_rolling.py`：滚动 `track_reserve_edge` 流程 + 风估计（`WindTrack`）+ 尽力而为回退（0.08 m）+ 接触后闭指 |
| 不规则物体（长方体、圆柱、椭球、石块），旋转 2/5/10 rad/s | `shape_catch` 的 `support` + 接触后闭指 | `support` + 预测到达前 115 ms 闭指（`early_close`，现为默认） |

- **相机**：正常为 2 mm、20 ms；噪声大为 4 mm、40 ms。原风扰流程不支持噪声大的相机设置，所以接球在噪声大时只给出最终配置的结果。
- **判据**：抓稳要求物体被保持 2 s，且漂移不超过 25 mm；完全合规还要求关节速度 ≤ 1 rad/s、加速度 ≤ 4 rad/s²，以及关节余量和力限都满足。

## 接球

每格 96 球。

| 风况 | 相机 | 基线 抓稳 | 基线 合规 | 最终 抓稳 | 最终 合规 | p（合规） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 无风 | 正常 | 83 | 0 | 85 [0.81, 0.94] | **69** [0.62, 0.80] | <0.001 |
| 持续风 | 正常 | 53 | 0 | 54 [0.46, 0.66] | **34** [0.27, 0.45] | <0.001 |
| 阵风 | 正常 | 50 | 0 | 46 [0.38, 0.58] | **27** [0.20, 0.38] | <0.001 |
| 无风 | 噪声大 | — | — | 76 | 58 | — |
| 持续风 | 噪声大 | — | — | 55 | 25 | — |
| 阵风 | 噪声大 | — | — | 44 | 21 | — |

合计（正常相机，288 球）：

- **抓稳**：186 → 185（p=1.0），没有差别。
- **完全合规**：0 → 130/288（45%，p<0.001）。
- **有风部分**（192 球）：抓稳 103 → 100（p=0.81），完全合规 0 → 61。

## 不规则物体

每格 96 次投掷。

| 物体 | 相机 | 基线 抓稳 | 基线 合规 | 最终 抓稳 | 最终 合规 | p（抓稳） | p（合规） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 长方体 | 正常 | 69 | 54 | 76 | 55 | 0.17 | 1.0 |
| 圆柱 | 正常 | 73 | 59 | 76 | 58 | 0.68 | 1.0 |
| 椭球 | 正常 | 69 | 61 | 76 | 64 | 0.09 | 0.70 |
| 石块 | 正常 | 73 | 55 | 74 | 58 | 1.0 | 0.74 |
| **四种合计** | 正常 | 284 | 229 | **302** [0.74, 0.82] | 235 [0.56, 0.66] | 0.051 | 0.66 |
| 长方体 | 噪声大 | 69 | 45 | 80 | 44 | 0.013 | 1.0 |
| 圆柱 | 噪声大 | 61 | 35 | 74 | 39 | 0.029 | 0.61 |
| 椭球 | 噪声大 | 68 | 48 | 77 | 62 | 0.049 | 0.029 |
| 石块 | 噪声大 | 69 | 38 | 71 | 47 | 0.82 | 0.16 |
| **四种合计** | 噪声大 | 267 | 166 | **302** [0.74, 0.82] | **192** [0.45, 0.55] | <0.001 | 0.033 |

## 结论

1. **接球的完全合规从 0 提高到 45%。** 有风时为 61/192（32%），抓稳与基线没有差别。基线首次接触的关节加速度远超上限，一次合规都没有；最终配置靠接触预览和滚动更新接点，把首触加速度控制在上限附近；风估计和回退修正了风造成的接点偏移。
2. **阵风仍是接球最弱的情况。** 最终配置在阵风下完全合规 27/96、抓稳 46/96，置信区间都比无风低得多。剩余失败来自可达范围和加速度上限（[results/wind_rolling](../wind_rolling/README.md)）。
3. **不规则物体：提前闭指在噪声观测下显著更好**（抓稳 267 → 302，p<0.001；完全合规 166 → 192，p=0.033）。正常观测下抓稳提高处于边缘（284 → 302，p=0.051），完全合规不变。这比留出组上的提升（[results/cushion](../cushion/README.md)：完全合规 216 → 239，p=0.033）小，在报告中应以本表为准。
4. **观测噪声的影响。** 噪声大时，接球无风完全合规从 69 降到 58，有风从 61 降到 46；不规则物体用最终配置时从 235 降到 192。
5. **局限。**
   - 所有结果都基于默认的软接触仿真模型，接触更硬时结果会变差（[results/finger_model](../finger_model/README.md)）。
   - 部分模块使用仿真真值，见根目录 README 的“感知假设”。
   - 规划器的求解时间按固定计时处理：真实 CPU 时间的中位数约 12 ms，16 进程并行时少数求解超过 20 ms 的周期。

## 复现

```powershell
python -B -m experiments.wind_rolling --seeds 4001 --hands original --observers wind --fallback-tolerance .08 --output runs/final/ball_normal_4001.csv
python -B -m experiments.wind_rolling --seeds 4001 --hands original --observers wind --fallback-tolerance .08 --camera noisy --output runs/final/ball_noisy_4001.csv
python -B experiments/wind_catch.py --output-dir runs/final/ball_old_4001 --seeds 4001 --profiles calm steady gust --observers ls --fallback-tolerance .08 --timing fixed
python -B -m experiments.anti_slide_study --shape box --seeds 4001 4002 4003 --presets support support+lead115 --output runs/final/obj_normal_box_1.csv
python -B -m experiments.anti_slide_study --shape box --seeds 4001 4002 4003 --presets support support+lead115 --profile noisy --output runs/final/obj_noisy_box_1.csv
python -B -m experiments.final_summary --output results/final/summary.csv
```

数据文件：

- `summary.csv`：汇总表。
- `trials_ball_final.csv`：接球最终配置，576 次（正常和噪声大相机）。
- `trials_ball_baseline.csv`：接球基线，288 次。
- `trials_objects.csv`：不规则物体，1536 次。
