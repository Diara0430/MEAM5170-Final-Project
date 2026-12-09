# 与移动底座整合：交接说明

本文件写给负责移动底座的同学，说明手臂和灵巧手这一侧的最终控制器怎么调用、给底座的接口是什么、整合时要注意什么。所有方法都只用控制与优化，没有使用学习。

## 1. 用哪个控制器

统一入口：`experiments/final_catch.py`。

```powershell
python -m experiments.final_catch --task ball --wind steady --seed 4001 --cases 0 1
python -m experiments.final_catch --task scan_dog --seed 1301 --cases 0
```

在 Python 中调用：

```python
from experiments.final_catch import catch_ball, catch_object
row = catch_ball(model, seed, case, start, velocity, duration, wind="steady", setting="realizable")
row = catch_object(model, seed, case, start, velocity, shape="box", setting="realizable")
```

两种设置：

| `setting` | 含义 | 用途 |
| --- | --- | --- |
| `realizable`（默认） | 只用硬件能提供的信息：预测式接触、接触信号延迟 20 ms、手部不读接触力 | **整合和新的结论都用这个** |
| `upper_bound` | 接触后使用仿真真值（零延迟接触、物体真实状态、逐点接触力） | 只用来复现 `results/final` 的归档结果 |

两类任务分别对应的控制器：

- **接球（60 g，直径 50 mm）：** 滚动接点流程 `track_reserve_edge`，加风估计 `WindTrack`（多模型似然比检验）、尽力而为回退（0.08 m）、接触后闭指。
- **不规则物体（`box`、`cylinder`、`ellipsoid`、`rock`、16 个 `scan_*`）：** `support`（按欧拉方程预测翻滚姿态）加预测到达前 115 ms 提前闭指（`LeadClosure`）。

## 2. 给底座的接口（`controllers/base_interface.py`）

`base_request(estimate, home_center, radius=0.15)` 根据当前的飞行估计计算：

- `crossing_time`：物体下降经过掌心接球点高度的预测时刻。这就是底座必须到位的截止时间。
- `crossing_point`：该时刻物体的预测位置。
- `offset`：这个位置相对手臂原位接球点的水平偏差。
- `displacement`：要求底座做的水平移动，只取超出 `radius` 的那一部分；在半径以内时为 0。

`final_catch` 在飞行中每个相机帧都会记录一次请求，结果汇总在输出行的 `base_needed`、`base_first_request_s`、`base_final_displacement_mm`、`predicted_crossing_s` 中。

**15 cm 半径的来源：** 只用手臂时，持续风把接点推偏 5–15 cm 仍能接住；强风推偏 25–40 cm 则一次都接不住（`results/wind_catch`、`results/wind_rolling`）。这是只用手臂得到的经验边界，没有和底座一起验证过，整合后应重新标定。

示例（种子 4001，可实现配置）：无风时请求为 0；强风 `--wind strong` 时请求约 12–13 cm。

## 3. 整合时必须注意

1. **坐标系。** 本仿真的世界坐标系就是手臂基座坐标系，原点在手臂底座。控制器默认基座不动：观测器在世界系中拟合抛物线，规划器把接点当作相对基座的位置。底座移动时有两种做法：
   - **底座在飞行早期动完（推荐）。** 第一次估计大约在出手后 0.16 s 得到，`base_first_request_s` 给出时刻。底座先移动，到位后手臂控制器照常运行。相机测量必须换算到当时的基座坐标系，或者把基座位姿从预测接点中减去。
   - **底座与手臂同时运动。** 必须把每帧的物体测量换算成相对于当时基座的坐标；规划器里的球模型要扣除基座的速度和加速度。这需要改 `CatchingMPC` 中预测球位置的那一段（`point = p + v t + ½ a t²`），目前没有实现。
2. **接触前后的时序。** 接触后，手臂在**模型预测的接触时刻**制动，不等接触信号；闭指在检测到接触时触发（可实现配置中延迟 20 ms）。底座的运动最好在预测接触时刻之前结束，否则手臂滤波的单步模型里缺少底座运动，首触加速度会超限。
3. **合规判据。** 完全合规要求关节速度不超过 1 rad/s、加速度不超过 4 rad/s²。底座运动带来的额外加速度，需要计入手臂关节的检查，或者单独设定判据。

## 4. 前提假设（在报告中要写明）

| 假设 | 说明 | 文档 |
| --- | --- | --- |
| 软接触，相当于约 2 cm 厚的全手软垫 | 物体会陷进手掌 5–20 mm（动画中可见）；接触改硬后成功率下降 | `results/final`、`results/finger_model` |
| 已知物体模型 | 几何、质量、惯量已知 | `results/perception_audit` |
| 姿态测量 | 真值加 1°（噪声大时 2°）噪声和延迟，接近动作捕捉精度 | 同上 |
| 指令零延迟，或用已知队列做补偿 | 手臂指令晚 2 ms 生效时，完全合规几乎为 0 | `results/contact_delay_final` |
| 求解时间 | 按固定计时运行；真实 CPU 时间的中位数约 12 ms，周期为 20 ms | `results/wind_catch` |

## 5. 整合后用来对比的数字

种子 4001–4012，正常相机。“真值”指 `upper_bound` 设置，“可实现”指 `realizable` 设置。

| 任务 | 抓稳（真值） | 完全合规（真值） | 完全合规（可实现） |
| --- | ---: | ---: | ---: |
| 接球，无风（96 次） | 85 | 69 | 65 |
| 接球，持续风（96 次） | 54 | 34 | 28 |
| 接球，阵风（96 次） | 46 | 27 | 19 |
| 原四种不规则物体（384 次） | 302 | 235 | 151 |

16 个扫描物体（种子 1301–1306，可实现配置）：抓稳 540/768，完全合规 212/768。

**检查方法：** 整合后，把底座固定在原位、用相同种子运行，结果应与上表逐次一致（固定计时下结果可以逐位复现）。

## 6. 已知局限（接下来的改进方向）

- 阵风和强风的失败主要因为接点超出手臂的可达范围，这正是底座要解决的问题。
- 不规则物体的主要失败是接住后在保持阶段向掌根滑动。接前调整、接后手腕后倾加前推、柔和缓冲都试过，都没有在测试组上复现出提升（`results/scanned`）。
- 手臂受 1 rad/s 的关节速度上限约束，接触时手速只有物体速度的约 6%，无法做到文献中的速度匹配。底座在冲击方向上的运动也许可以弥补这一点，值得在整合后尝试。

## 7. 测试

```powershell
python -m unittest experiments.test_base_interface experiments.test_tactile_ablation experiments.test_scanned
```

完整的测试列表见 `README.md`。


## 8. 2026-12 优化更新

默认设置保留；不规则物体可通过 `--object-policy predictive_tight25` 选择已做独立
确认的候选方法。确认结果、保持阶段负面结果与新鲜种子最终评估分别见
[预测窗口](results/predictive_window/README.md)、[保持阶段](results/hold_compliance/README.md)
和 [最终评估](results/final_optimization/README.md)。

底座控制仍未证明针对每次更新后的接触截止时间都能实际停稳；15 cm 判据是经验
半径，不是精确可达集。下一步应做速度受限的到达/制动和不可行时弃权，并用新的
序列级实验验证。模型软接触、已知物体、观测姿态与固定计时等限制继续适用。
历史部分名为 CPU 的求解时间实际上为墙钟；新结果单独记录进程 CPU。


## 9. 底座截止保护：不采用

`--base-request --base-deadline-guard` 是一个默认关闭的实验性保护方案，检测到
旧计划晚于新截止时间时请求制动并放弃接取。独立确认显示弃权过多且 held 下降，
因此不采用；已生成停车参考不代表物理截止时间得到保证。详细数据、判据和
后续方向见 [底座保护实验](results/mobile_deadline_guard/README.md)。

## 9. 底座滚动重规划（2026-12-09，可选）

`python presentation/code/run.py mobile --wind-estimate --base-replan ...`：保留队友原版底座的目标和高度带，每个新相机估计都按**更新后的**截止时间重新规划停车轨迹；超出速度/加速度上限时缩短位移，不取消接球。新种子确认（144 次）：合规 59 → 82，抓稳 75 → 104，按序列符号检验 p = 0.0005；强风合规 1 → 13，无风不下降。默认未改，是否采用由底座负责人决定。详见 [滚动重规划](results/mobile_replan/README.md)。
