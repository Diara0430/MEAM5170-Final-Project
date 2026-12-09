# Robust Robotic Catching under Wind Disturbances (MEAM 5170)

MuJoCo 中 xArm7 + LEAP Hand 在带噪声、延迟的观测和飞行阶段风扰动下接取球与旋转长方体。
项目只使用控制与优化方法（滤波、QP/MPC、接触力学），不使用学习。

课程海报、可用于口头展示的图和连续录像、移动底座运行入口及配对数据见[展示材料](presentation/README.md)。

## 最终结果
整合与调用说明（包括给移动底座的接口）见 [HANDOFF.md](HANDOFF.md)，统一入口为 `python -m experiments.final_catch`。

在没有用过的新种子（4001–4012）上，用运行前固定的配置评估，详见 [results/final](results/final/README.md)。报告用图见 [results/figures](results/figures/README.md)，可用 `python -m experiments.make_figures` 从归档 CSV 重新生成。代表性投掷的动画见 [results/videos](results/videos/README.md)。抓稳 / 完全合规，接球每种风况 96 球，正常相机：

| 任务 | 基线 | 最终 |
|---|---:|---:|
| 接球，无风 | 83 / 0 | 85 / 69 |
| 接球，持续风 | 53 / 0 | 54 / 34 |
| 接球，阵风 | 50 / 0 | 46 / 27 |
| 不规则物体，4 种合计 384 次（正常 / 噪声大相机） | 284 / 229，267 / 166 | 302 / 235，302 / 192 |

- 接球的完全合规从 0 提高到 130/288（p<0.001），抓稳不变。
- 不规则物体在噪声大的相机下，抓稳和完全合规都显著提高（p<0.001，p=0.033）。
- **前提与可实现值：** 上表的完全合规依赖接触后的仿真真值，即零延迟得知接触、知道物体的真实状态，所以只是上限。把手臂改为**预测式接触**后：按相机估计和模型预测接触，在模型中积分物体，在预测的接触时刻制动。这样即使不用物体真值、不用触觉力、接触信号晚 20 ms，完全合规仍为：接球无风 65/96、有风 47/192，不规则物体 151/384。不用预测时几乎为 0。抓稳不受影响。报告应以这组数字作为可在硬件上实现的结果，见 [results/perception_audit](results/perception_audit/README.md)。

## 环境
```sh
python -m pip install -r scene_setup/requirements.txt   # mujoco 3.14.0, numpy, scipy, osqp, matplotlib
python scene_setup/scene.py --object box --gust --seed 1  # 场景演示，见 scene_setup/README.md
```
所有命令从仓库根目录运行。

## 测试
```sh
python -m unittest experiments.test_ball_observer experiments.test_disturbance_observer experiments.test_wind_profiles experiments.test_mpc_fallback experiments.test_rigid_rotation experiments.test_timing experiments.test_robust_contact_filter experiments.test_late_replanning experiments.test_palm_balance experiments.test_drop_timing experiments.test_catch_geometry experiments.test_finger_model experiments.test_lead_closure experiments.test_wind_track experiments.test_tactile_ablation experiments.test_scanned experiments.test_cradle experiments.test_base_interface
```
`test_disturbance_observer`、`test_wind_profiles` 只依赖 numpy，不需要 MuJoCo。

## 目录
| 目录 | 内容 |
|---|---|
| `scene_setup/` | MuJoCo 场景、模型、早期固定臂演示 |
| `controllers/` | 观测器、规划/MPC、抓持与接触控制 |
| `experiments/` | 实验脚本与 `test_*.py` 单元测试 |
| `results/` | 每个实验一个子目录（脚本输出、图、CSV） |
| `docs/` | 设计说明与参考文献 |

## 观测器
| 名称 | 文件 | 说明 |
|---|---|---|
| `ls`（默认） | `controllers/ball_observer.py` | 延迟 20 ms、噪声 2 mm 的相机，已知重力，16 帧滑窗最小二乘 |
| `gated` | `controllers/disturbance_observer.py` `WindGatedObserver` | 默认与 `ls` 完全相同；40 帧窗口上“重力”与“重力+常值风”两个模型做似然比检验（χ²(3) 99%），且最近 16 帧的风向一致时才改用带风模型 |
| `kf` | `controllers/disturbance_observer.py` `DisturbanceObserver` | 状态 [p, v, a_w] 的卡尔曼滤波，NIS 检测阵风，输出协方差 |
| `frozen` | `experiments/wind_profiles.py` `FrozenObserver` | 只用首个估计，作开环基线 |

`gated`/`kf` 返回的估计里 `gravity` 字段为 `g + a_w`，`at()`、`descending_crossing()`、`crossing_durations()` 无需改动。`CatchingMPC.ball_acceleration` 默认为 `None`（用重力，原行为不变），风扰动实验中设为观测器的 `g + a_w`。

合成数据（约 1 s 长抛，50 Hz，2 mm，20 ms 延迟，提前 200 ms 预测接点，60 个种子，平均位置误差）：

| 风况 | `ls` | `gated` | `kf` |
|---|---|---|---|
| 无风 | 2.9 mm | 2.9 mm | 6.2 mm |
| 持续风（接点偏移 5–15 cm） | 13.1 mm | 5.2 mm | 6.2 mm |
| 阵风（150–300 ms，已结束） | 11.1 mm | 10.2 mm | 40.3 mm |

`kf` 多估一个加速度：无风时方差翻倍，阵风结束后还会继续外推，所以只作对照。只有位置观测时，短阵风在结束前基本测不出来，这部分要靠重规划和接取余量来吸收。

## 计时模式
控制器的截止时间判断都通过 `controllers/timing.py`。默认 `measured` 按墙钟判断，结果会随机器负载变化；`--timing fixed`（或环境变量 `MEAM_TIMING=fixed`）冻结判断用的时钟，重复运行结果逐位相同，适合做配对比较。两种模式都会另外记录规划器的真实 CPU 时间。`wind_catch.py` 和 `shape_catch.py` 都支持 `--timing`。

## 风扰动接球实验
```sh
python experiments/wind_catch.py --output-dir results/wind_catch_smoke --smoke     # 1 个种子、2 次抛球、持续风
python experiments/wind_catch.py --output-dir results/wind_catch --seeds 950 951 952
python experiments/wind_catch.py --output-dir results/wind_reach --profiles strong --observers ls gated
```
- 控制器配置与 `observed_long_arc.py` 相同：七个高度候选，`DiscreteArmFilter`，`SphereCageClosure`，`CatchApproach(0.30)`。
- 同一次抛球在同一风况、同一相机噪声下依次运行 `frozen` / `ls` / `gated` / `kf`。
- 风由环境以外力施加在球上，控制器读不到。风的大小按“在名义接取时刻造成的落点偏移”来设：
  - `steady`/`gust` 偏移 5–15 cm，约合 3–6 m/s 侧风（60 g、50 mm 球的二次阻力）；
  - `strong` 偏移 25–40 cm，超出手臂单独的可达范围。
- 输出 `trials.csv`、`summary.csv`（Wilson 95% 置信区间）、`paired.csv`（配对 McNemar 精确检验）。
- `infeasible_ticks`、`no_contact` 用来判断失败是否来自可达范围不足。`strong` 风况下这类失败占多数时，再考虑加移动底座。
- `--fallback-tolerance .08`：没有满足 ±5 mm 终端约束的接点时，让掌心尽量靠近球，而不是继续执行旧计划。`reject_*` 列记录候选被拒绝的原因。
- 结果与计时问题（OSQP 后端探测、多线程 BLAS）见 [results/wind_catch](results/wind_catch/README.md)。
- `--hand early_close` 换用提前闭指，默认 `original`，与归档结果一致。

**换用最佳接球流程（`experiments/wind_rolling.py`）：** `wind_catch` 的旧配置首触加速度中位数约 23 rad/s²，所以完全合规始终为 0。把无风时最好的 `track_reserve_edge` 滚动流程放到同样的抛球和风下（种子 950–961，每种风况 96 球）：无风时完全合规 0 → 72/96，有风时 0 → 31/192，这是有风情况下第一次出现完全合规。但有风时抓稳从 110 降到 75，因为这个流程按纯重力外推，球偏离接点后从手边缘滑落。加上提前闭指，有风抓稳回到 106/192（p<0.001），完全合规为 25（与 31 相比不显著）。

**加入风估计（`controllers/wind_track.py`）：** 在滚动流程的观测上加入与 `gated` 相同的多模型检验。检出常值风后，接触预览、穿越时间和规划器都按 g + a_w 预测。新种子（962–973）确认：有风时完全合规 33 → 56/192（p=0.001），持续风 22 → 44/96，无风结果不变。推荐的接球配置是“滚动 + 风估计 + 接触后闭指”：无风 91 抓稳 / 81 合规，持续风 57 / 44，阵风 33 / 12（每种风况 96 球）。旧流程在所有风况下完全合规都是 0。提前闭指在接球上会让无风抓稳显著下降（91 → 75），所以接球不用它。阵风仍是主要缺口。

**阵风：尽力而为回退。** 阵风把球推偏后，在加速度上限内修正不了剩余偏差，规划器在接触前 0.2–0.4 s 起找不到可行解，手臂执行的是过时的计划。于是把旧风扰实验的软终端回退（容差 0.08 m，未重新调整）接入滚动流程（`controllers/wind_track.best_effort`）。新种子上有风抓稳 90 → 105/192（p=0.044），阵风合规 12 → 20/96（p=0.096；两批合并 22 → 39，p=0.005），无风不变。推荐配置更新为“滚动 + 风估计 + 回退 + 接触后闭指”，新种子结果：无风 90 / 81，持续风 62 / 45，阵风 43 / 20（抓稳 / 合规，每种风况 96 球）。阵风剩余的失败来自可达范围和加速度上限。见 [results/wind_rolling](results/wind_rolling/README.md)。

## 不规则物体接取
场景支持 `ball`、`box`、`cylinder`、`ellipsoid`、`rock`（`build_scene(shape)`），均为 60 g 单几何体。
```sh
python -m experiments.shape_catch --seed 1301 --profile normal --methods center pose euler support --shape rock --spins 2 5 10 --output-dir runs/rock_1301
```
`euler` 用已知惯量按欧拉方程（角动量守恒）预测翻滚姿态，`support` 再按预测姿态的支撑距离调整接点。固定计时下的最终结果（12 个种子，四种物体合计）：`support` 的完全合规数为 244/384，`pose` 为 221/384（p=0.03）。此前“长方体上变差”是计时引起的随机性，已修正。详见 [results/irregular_catch](results/irregular_catch/README.md)。

## 扫描物体泛化测试
加入 16 个真实扫描物品（Google Scanned Objects，凸包，`scan_<名字>`），预先分成开发组和测试组各 8 个。在可实现配置下，抓稳分别为 268/384 和 272/384。越薄的物体越容易落下；约一半的“落下”其实是物体停在靠掌根的位置、手指够不到。随厚度自适应的手指开口没有效果。把接球点按厚度向手指方向移动，在开发组上显著提高（抓稳 268 → 293，p=0.015），但在测试组上没有变化（272 → 272），原四种物体上反而变差，所以没有采用。按预测接触姿态移动落点，在开发组上也没有效果。诊断表明，物体大多是接住之后在保持阶段向掌根滑动，接触前的调整解决不了这个问题。接住后手腕后倾加手臂前推（`controllers/cradle.py`，6 种变体）也没有改善：接触后马上动作会使滑动加倍，推迟到手指合拢后再动作则与基线相同。参照 IMA-Catcher、CushionCatch、AthenaZero 的控制方式，又试了提高接触时的速度匹配和接后柔和缓冲。前者实际上做不到：受关节速度上限约束，接触时手速只有物体速度的 6%。后者让落地减少，但抓稳在测试组上下降（272 → 251），所以没有采用。见 [results/scanned](results/scanned/README.md)。

## 首触加速度超限
已接住但不合规的球，失败原因全部是首次接触那一步的关节加速度超过 4 rad/s²（85 % 在第 6 轴）。原因是首触时刻和接触点的估计误差，不是撞击强度。在固定计时下重测团队已有的撞击方法，没有一个比 `pose` 好；新的场景鲁棒滤波反而明显更差（完全合规 147 对 244/384）。依据文献（tube MPC、Wang & Kheddar）在首触附近把加速度上限收紧到 2.5，768 球完全合规 503 对 480（p=0.01，留出组单独 p=0.21），能把略超的情况减半。晚期重规划已排查：最后 200 ms 目标只移动约 1 mm，与超限无关。详见 [results/contact_accel](results/contact_accel/README.md)。

## 抓后掉落与抓后调姿
`support` 的 98 次评分失败中，只有 43 次物体真正落地，且全部是首次接触后约 0.2 s 内从手侧面滑出；其余 55 次到 2.3 s 记录结束时物体仍在手中（多为手指合拢把物体抬进拳心导致漂移超过 25 mm，或手指短暂离开），见 [results/drop_timing](results/drop_timing/README.md)。按测得的掌内位移做反馈来倾斜手掌（球板平衡式，`controllers/palm_balance.py`），在 384 次配对中没有任何参数优于 `support`，提前开始则显著更差，见 [results/palm_balance](results/palm_balance/README.md)。
针对真正的掉落（侧向滑出），在接触前移动接球点或抬高掌根，在 384 次配对中都没有优于 `support`：向掌心移动或倾斜手掌明显更差，向指根移 15 mm 持平，见 [results/anti_slide](results/anti_slide/README.md)。

**仿真真实度风险：** 保持阶段几十到几百牛的接触力来自物体撞手时嵌入手部网格 5–19 mm（MuJoCo 默认接触时间常数 0.02 s），不是手指电机。给手指加官方 LEAP 仿真的 0.95 N·m 力矩上限，结果不变；但把接触改硬到 0.008 s 或 0.004 s，同一控制器“仍在手中”从 341/384 降到 152 和 82，首触腕部加速度几乎全部超限。现有成功率依赖软接触的缓冲：按部位比较，相当于整只手掌侧包着约 20 mm 压入量（3 m/s 撞击时）的软垫；只软手掌和指尖（原装 LEAP 只有指尖软）基本接不住。真机需要加整手软垫或软手套并用落球实验标定，见 [results/finger_model](results/finger_model/README.md)。动画中可见的穿模（5–20 mm）就是这一软接触假设的表现，所有最终结果都在此假设下得到，见 [results/final](results/final/README.md#接触模型假设穿模)。

**提前闭指：** 在预测到达前 130 ms 开始闭指（`controllers/lead_closure.py`），留出组（种子 1331–1342）中默认模型抓稳 276 → 299（p=0.014），较硬接触（0.01 s）下 115 → 262，原装 LEAP（仅指尖软）下 62 → 170，噪声观测下同样显著；完全合规在默认模型上没有显著变化。提前到 160 ms 以上手指会提前合上挡住物体，急剧变差。见 [results/cushion](results/cushion/README.md)。

**默认手部控制器已改为提前闭指。** `shape_catch.simulate` 和 `shape_catch` 命令行的默认 `--grasp` 现在是 `early_close`（`LeadClosure`，提前 115 ms）。130 ms 在到达时间早 15 ms 时就会越过“手指先合上”的悬崖，115 ms 对 ±15 ms 随机误差不敏感，并在留出组上让完全合规也显著提高（216 → 239，p=0.033）；`--grasp original` 是接触后才闭指的原控制器。此前归档的不规则物体、抓后掉落、抓后调姿、防滑出和手指模型结果都用 `original` 得到，要复现须加 `--grasp original`（`anti_slide_study` 中不带 `+lead…` 的预设仍是 `original`）。其他较早的实验（风扰、球体等）直接指定 `SphereCageClosure`，不受影响。

## 感知假设
最终配置逐项审查见 [results/perception_audit](results/perception_audit/README.md)。

| 信息 | 来源 | 判定 |
|---|---|---|
| 球 / 物体位置 | 延迟、带噪相机（2 mm、20 ms；噪声大时 4 mm、40 ms） | 已建模 |
| 物体姿态 | 真值 + 1°（2°）噪声 + 延迟 | 已建模，偏乐观（相当于动作捕捉） |
| 风、摩擦系数 μ | 控制器不读取 | 无真值 |
| 物体几何、质量、惯量 | 模型参数 | 已知物体假设 |
| 首次接触时刻、接触后物体状态 | 仿真接触零延迟；接触后手臂滤波使用物体真实状态 | 理想化。换用预测式接触（`post_contact_object="predictive"`）后，接触信号晚 20 ms 也可以：完全合规接球 112/288、物体 151/384（真值为 130 和 235） |
| 逐点接触力、接触点位置、物体质心 | `mj_contactForce`，无噪声 | 不需要：手部不读接触力时结果相同 |
| 手臂指令延迟 | 零延迟 | 理想化；延迟 2 ms 时合规几乎为 0，可预测补偿（results/contact_delay_final） |


## 2026-12 最终优化与独立评估

新增可选的模型式接触前加速度裕量；默认控制器不变。独立确认中，留出扫描物体
qualified 从 100/384 提高到 128/384，原始形状 held 从 153/192 降至 148/192；
不显著下降不代表已证明无损失。详情见 [预测窗口控制](results/predictive_window/README.md)。

另一组新的最终评估中，可实现设置下原始物体 held 148/192、qualified 93/192；
留出扫描物体 263/384、142/384；固定底座强风球 0/48 接触。完整表格、英文图和
假设见 [最终优化评估](results/final_optimization/README.md)，示例回放见
[本地回放](results/final_optimization_videos/README.md)。这是仿真结果，不是实机概率。
柔顺及限力控制的负面结果见 [保持阶段实验](results/hold_compliance/README.md)，
软接触与步长敏感性见 [接触模型实验](results/contact_model_sensitivity/README.md)。
现有移动底座仍未保证每次能在修订后的截止时间前停稳，见 [底座结果](results/mobile_integration/README.md)。
旧代码中部分名为 `cpu_ms` 的字段实际使用墙钟计时；新的评估单独记录进程 CPU，
固定决策计时及平均耗时都不证明满足实时截止时间。


### 底座截止时间保护实验

新增默认关闭的制动与弃权实验方案；在 12 个独立确认种子中，无风 held 从
20/36 降至 7/36、强风从 5/36 降至 2/36，因此不采用。它不能证明底座总能在
截止前停稳或到达原目标。参见 [底座保护实验](results/mobile_deadline_guard/README.md)。
