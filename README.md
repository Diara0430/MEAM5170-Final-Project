# Robust Robotic Catching under Wind Disturbances (MEAM 5170)

MuJoCo 中 xArm7 + LEAP Hand 在带噪声、延迟的观测和飞行阶段风扰动下接取球与旋转长方体。
项目只使用控制与优化方法（滤波、QP/MPC、接触力学），不使用学习。

## 环境
```sh
python -m pip install -r scene_setup/requirements.txt   # mujoco 3.14.0, numpy, scipy, osqp, matplotlib
python scene_setup/scene.py --object box --gust --seed 1  # 场景演示，见 scene_setup/README.md
```
所有命令从仓库根目录运行。

## 测试
```sh
python -m unittest experiments.test_ball_observer experiments.test_disturbance_observer experiments.test_wind_profiles experiments.test_mpc_fallback experiments.test_rigid_rotation experiments.test_timing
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

## 不规则物体接取
场景支持 `ball`、`box`、`cylinder`、`ellipsoid`、`rock`（`build_scene(shape)`），均为 60 g 单几何体。
```sh
python -m experiments.shape_catch --seed 1301 --profile normal --methods center pose euler support --shape rock --spins 2 5 10 --output-dir runs/rock_1301
```
`euler` 用已知惯量按欧拉方程（角动量守恒）预测翻滚姿态，`support` 再按预测姿态的支撑距离调整接点。固定计时下的最终结果（12 个种子，四种物体合计）：`support` 的完全合规数为 244/384，`pose` 为 221/384（p=0.03）。此前“长方体上变差”是计时引起的随机性，已修正。详见 [results/irregular_catch](results/irregular_catch/README.md)。

## 感知假设
| 模块 | 使用的信息 | 状态 |
|---|---|---|
| 球轨迹估计 | 延迟、带噪相机位置 | 无真值 |
| 接取/抓持部分模块 | 仿真真值（物体位姿、μ、接触力） | 待逐项替换或在报告中明确标注 |
