# 风扰动接球：求解时限与“尽力而为”回退

种子 950–955，每个种子 8 球。每球在每种风况下用每个观测器各跑一次，相机噪声相同。判据为 `held`（物理保持两秒且有已生效的计划）。所有组的 `qualified` 都是 0，原因与 `observed_long_arc` 相同：触球后 20 ms 内关节加速度超过 4 rad/s²。

## 1. 先修计时：之前的结果主要反映 CPU 负载

MPC 每 20 ms 求解一次，用**实际墙钟时间**判断是否超时，超时的计划直接丢弃。本机（18 核）上原来的中位求解时间是 17–38 ms，大部分计划被丢掉，机械臂几乎不动。同一球、同一观测器能否接住，取决于当时机器忙不忙。有两个原因：

| 原因 | 修复 | 位置 |
|---|---|---|
| OSQP 1.x 每次 `osqp.OSQP()` 都尝试 import CUDA/MKL 后端，失败的 import 不缓存，每次约 1.1 ms；MPC 每个周期要新建约 6 个求解器 | 后端只解析一次（规则与 OSQP 相同），结果不变 | `controllers/qp.py`，7 个控制器改用 `new_solver()` |
| 多线程 BLAS 处理这些小矩阵反而更慢 | `wind_catch.py` 在导入 numpy 前设 `OPENBLAS/OMP/MKL_NUM_THREADS=1`（显式设置的环境变量优先） | `experiments/wind_catch.py` |

冒烟测试（种子 950，2 球 × 4 观测器）的中位求解时间从 17–38 ms 降到约 7 ms，超时从 33/39 降到 0，接住从 1/8 升到 7/8。下面所有结果都是修复后得到的。6 个种子并行跑，超时率不到 1%（表中“超时”列）。

## 2. 基线（修复计时后）

| 风况 | frozen | ls | gated | kf |
|---|---:|---:|---:|---:|
| calm | 34/48 | 40/48 | 41/48 | 43/48 |
| steady | 6/48 | 28/48 | 26/48 | 24/48 |
| gust | 5/48 | 27/48 | 27/48 | 21/48 |
| strong | 0/48 | 0/48 | 0/48 | 0/48 |

在 steady 风下，`gated` 的 200 ms 预测误差中位数为 3.7 mm，`ls` 为 14.7 mm。但 `gated` 触球前掌心离球最近时的中位距离反而更大（41.8 mm 对 15.5 mm）。拒绝原因统计（`reject_*` 列）解释了这一点：预测准了以后，真实接点偏移约 14 cm，在 3 rad/s² 规划加速度下，所有候选都过不了 ±5 mm 的终端约束（`qp_infeasible`），于是 MPC 不出计划，手臂继续执行风被识别之前的旧计划。`ls` 低估了风，要求的移动小，可行，反而离球更近。

## 3. 尽力而为回退（`CatchingMPC(fallback_tolerance=...)`，默认关闭）

所有候选都不可行时，把终端位置从硬约束改为代价项，限在 `fallback_tolerance` 内，只在最长的 3 个时域上重解，让掌心尽量靠近球。非线性复核改为检查线性化终点的误差（≤12 mm）。回退计划带 `fallback=True` 标记，计数记在 `reject_fallback_used`。

| 风况 | 观测器 | 基线 | 回退（全部候选） | 回退（最长 3 个） | 回退 3 对基线：增/减，McNemar p |
|---|---|---:|---:|---:|---|
| calm | ls | 40 | 42 | 45 | +6 / −1, 0.13 |
| calm | gated | 41 | 41 | 44 | +5 / −2, 0.45 |
| calm | kf | 43 | 46 | 46 | +3 / −0, 0.25 |
| steady | ls | 28 | 29 | 29 | +5 / −4, 1.00 |
| steady | gated | 26 | 31 | 30 | +6 / −2, 0.29 |
| steady | kf | 24 | 29 | 25 | +5 / −4, 1.00 |
| gust | ls | 27 | 28 | 28 | +3 / −2, 1.00 |
| gust | gated | 27 | 31 | 29 | +6 / −4, 0.75 |
| gust | kf | 21 | 27 | 25 | +6 / −2, 0.29 |

- 对全部候选重解会使求解时间翻倍，超时率升到 11–20%。只取最长 3 个时域后，超时率回到 1.4–2.4%。
- 有风时合并（steady+gust，96 球）：`gated` 从 53 升到 59（p=0.24），`ls` 从 55 升到 57，`kf` 从 45 升到 50。各项方向都不差于基线，但**没有一项在统计上显著**。由于墙钟计时，同一配置重跑也会有几球不同（见 calm 组的双向变化）。要下结论需要更多种子。
- strong 风（偏移 25–40 cm）在所有配置下都是 0/48：接点超出 `far_from_palm`（0.25 m）范围，掌心最近距离中位数约 280 mm。这正好支持暂不加移动底座、但在报告中说明手臂单独可达范围的上限。

## 复现

```sh
python experiments/wind_catch.py --output-dir runs/base_950 --seeds 950 --profiles calm steady gust strong
python experiments/wind_catch.py --output-dir runs/fb3_950 --seeds 950 --profiles calm steady gust --observers ls gated kf --fallback-tolerance .08
```

文件：`trials_baseline.csv`（768 次）、`trials_fallback_all.csv`（768 次，修改前的回退版本，对全部候选重解）、`trials_fallback3.csv`（432 次，当前代码）。
