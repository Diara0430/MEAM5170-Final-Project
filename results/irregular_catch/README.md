# 不规则物体接取：无力矩旋转预测与支撑函数瞄准

## 最终结果：固定计时（`--timing fixed`，`trials_fixed.csv`）

种子 1301–1312，每种物体 96 球 × 4 种方法，共 1536 次，重复运行结果逐位相同（见 `controllers/timing.py`）。规划器真实 CPU 时间：中位数 13.0 ms，P95 中位数 17.4 ms。

| 物体 | center | pose | euler | support |
|---|---|---|---|---|
| box | 73 / 1 | 77 / 57 | 76 / 57 | 74 / 64 |
| cylinder | 61 / 6 | 64 / 48 | 65 / 50 | 68 / 55 |
| ellipsoid | 62 / 3 | 62 / 55 | 62 / 55 | 71 / 63 |
| rock | 74 / 8 | 76 / 61 | 76 / 62 | 73 / 62 |

（每格为 held / qualified，n = 96）

| 比较（qualified，McNemar） | 四种物体合计（384） | 不规则三种（288） |
|---|---|---|
| pose 对 center | 221 对 18，p < 0.001 | 164 对 17，p < 0.001 |
| euler 对 pose | 224 对 221，p = 0.38 | 167 对 164，p = 0.25 |
| support 对 pose | **244 对 221，+63/−40，p = 0.03** | 180 对 164，p = 0.07 |

- 把估计姿态写进触球前预测（`pose`），是完全合规率提升的主要来源，四种物体都成立。
- 只换无力矩旋转预测（`euler`），接取结果不变。
- `support` 在四种物体上都不比 `pose` 差。合计提高 23 球（p = 0.03），主要来自 5 rad/s（不规则物体 48 → 60 / 96）；2 rad/s 为 57 → 62，10 rad/s 为 59 → 58。注意这组种子在墙钟计时的两轮里已经用过，所以这不是独立的留出检验。

下面几节是墙钟计时的早期结果和计时问题的排查过程。


只用模型与优化方法，不含学习。底座由队友负责，本轮只用固定基座手臂。

## 物体（`scene_setup/scene.py`）

均为单个几何体，质量 60 g，质心在物体原点。实验按名为 `projectile` 的几何体判定接触，所以每个物体只能是一个几何体。

| 名称 | 几何 | 主惯量 (×10⁻⁶ kg·m²) | 说明 |
|---|---|---|---|
| `box` | 64 × 42 × 34 mm 长方体 | 14.6 / 26.3 / 29.3 | 原有物体 |
| `cylinder` | 直径 42 mm、长 84 mm | 41.9 / 41.9 / 13.2 | 瓶状，轴对称 |
| `ellipsoid` | 半轴 38 / 26 / 18 mm | 12.0 / 21.2 / 25.4 | 三轴互不相同 |
| `rock` | 40 点随机凸多面体网格，约 70 × 50 × 38 mm | 19.4 / 16.1 / 9.8 | 主轴相对物体系有转角，质心已移到原点 |

`InterceptPlanner` 原来只接受球和长方体。对其他几何体，离地余量改用 MuJoCo 的包围球半径 `rbound`（对长方体等于原来的 `norm(size)`）。球和长方体的分支不变。

## 方法

- **`TorqueFreeTrack`**（`controllers/rigid_rotation.py`）：姿态观测和 7 帧角速度拟合与原 `RotationTrack` 完全相同，只是外推方式不同。自由飞行时重力对质心没有力矩，世界系角动量 L = R I ω 守恒。预测用中点指数映射积分 Ṙ = R[ω]×、ω = I⁻¹RᵀL，步长 10 ms（1 s 内积分误差约 0.3°，远小于拟合误差）。用到的惯量张量属于已知物体模型，与已知重力同理。
- **`SupportExtent`**：把 `BoxExtent` 推广到任意凸几何体。按接取时刻的预测姿态，计算物体朝向手掌那一面的支撑距离 h(−n)，把计划中心沿掌面法向移动 h − 25 mm。对长方体，它与 `BoxExtent` 的结果逐位相同（有单元测试）。
- `shape_catch` 的新方法：`euler` 等于 `pose` 换成 `TorqueFreeTrack`；`support` 等于 `euler` 再加 `SupportExtent`。新参数为 `--shape` 和 `--spins`。

## 实验 1：纯飞行姿态预测（`results/rotation_forecast`）

去掉手臂和接触，只让物体飞行。相机 50 Hz、延迟 20 ms、每轴 1° 噪声。3 个种子 × 10 次抛 × 3 档自旋，每组 840 个预测点。“表面误差”是物体表面上任一点的最大位移，也就是手掌实际会碰到的误差。

| 物体 | 自旋 | +200 ms 中位数（恒定角速度 → 无力矩） | +400 ms 中位数 | +400 ms P90 |
|---|---:|---:|---:|---:|
| box | 5 rad/s | 6.7 → 3.4 mm | 17.1 → 5.4 mm | 24.4 → 9.8 mm |
| box | 10 rad/s | 21.2 → 7.8 mm | 37.7 → 9.5 mm | 54.5 → 16.0 mm |
| cylinder | 5 rad/s | 10.3 → 4.6 mm | 26.8 → 6.9 mm | 37.2 → 12.1 mm |
| cylinder | 10 rad/s | 32.7 → 11.1 mm | 49.0 → 13.5 mm | 79.3 → 23.2 mm |
| ellipsoid | 10 rad/s | 19.1 → 6.8 mm | 32.0 → 7.6 mm | 45.8 → 13.3 mm |
| rock | 10 rad/s | 15.8 → 5.9 mm | 28.6 → 6.3 mm | 36.8 → 11.2 mm |

2 rad/s 时两者基本相同（例如 rock +400 ms：4.3 → 3.7 mm）。圆柱虽然轴对称，但自旋轴不在对称轴上时会进动，恒定角速度外推同样不对。剩余误差主要来自 7 帧窗口里“角速度恒定”的拟合假设，下一步可以改成按欧拉方程拟合初始角速度。

## 实验 2：完整接取（`trials.csv`，修正后的最终结果）

种子 1301–1312，每个种子 8 次长抛，标准观测（2 mm、20 ms、姿态 1°），自旋 2/5/10 rad/s 轮换。每种物体 96 次 × 3 种方法，共 1152 次。`held` 为物理保持两秒，`qualified` 另要求关节速度、加速度、位置、力矩全部合规。

| 物体 | pose | euler | support | 平均超时/球（pose / euler / support） |
|---|---|---|---|---|
| box | 77 / 53 | 77 / 53 | 72 / 57 | 0.02 / 0 / 0.07 |
| cylinder | 64 / 46 | 65 / 50 | 68 / 55 | 0 / 0 / 0.01 |
| ellipsoid | 65 / 53 | 62 / 48 | 69 / 61 | 0.11 / 0.06 / 0.36 |
| rock | 75 / 60 | 78 / 59 | 73 / 58 | 0.24 / 0.19 / 0.49 |

（每格为 held / qualified，n = 96）

配对比较（McNemar 精确检验，同一抛球，qualified）：

| 比较 | 长方体（96） | 不规则三种合计（288） |
|---|---|---|
| euler 对 pose | 53 对 53，p = 1.00 | 157 对 159，p = 0.82 |
| support 对 pose | 57 对 53，+22/−18，p = 0.64 | 174 对 159，+47/−32，p = 0.12 |
| support 对 euler | 57 对 53，p = 0.63 | 174 对 157，+51/−34，p = 0.08 |

另外，在种子 1301–1306 上，`pose` 对 `center` 的完全合规数为：不规则物体 83 对 9，长方体 34 对 1，两者都是 p < 0.001。这组数据来自修正前，但 `center` 和 `pose` 不受这次修正影响。

- 原有的 `pose` 流水线可以直接用于新物体。
- `euler` 降低了接触时 100 ms 的姿态预测误差（中位数约 5.5° → 4.5°；10 rad/s 时约 16–22° → 9–12°），但接取结果不变。
- `support` 在长方体上**不再变差**（57 对 53）。在不规则物体上完全合规数多 15 球，方向为正，但**不显著**（p = 0.12）。5 rad/s 时差异最大（pose 46 → support 58 / 96），2 和 10 rad/s 时基本持平。目前只能说是一个趋势。

## 排查：长方体上 `support` 为什么曾经变差

修正前的第一轮（种子 1301–1306，`trials_before_fix.csv`）里，`support` 的长方体完全合规数为 24/48，`pose` 为 34/48（p = 0.04）；不规则物体上为 99/144 对 83/144（p = 0.004）。两个结论都不成立，原因如下。

1. **失败都只差一点。** 多出来的长方体失败全是“触球首个物理步关节加速度 > 4 rad/s²”，多数在第 6 轴，很多只是略超（4.04、4.08、4.27、4.43），而抓稳球的中位峰值本来就是 3.79。在连续指标上，`support` 与 `euler` 没有差别（长方体中位差 +0.005 rad/s²，Wilcoxon p = 0.44），差异来自阈值两侧的小幅波动。
2. **留出种子上方向反转。** 种子 1307–1312 上，长方体 `support` 对 `pose` 变成 33 对 25（p = 0.08）；不规则物体为 85 对 77（p = 0.29）。
3. **重复运行同一配置，`support` 结果不稳定。** 同一批长方体抛球原样重跑，`pose`/`euler` 只有 1–2/48 球的结果改变，`support` 有 10/48 球改变（完全合规 24 → 30）。
4. **根本原因是墙钟计时。** `support` 在**计时的 MPC 求解里**调用无力矩预测；每来一个新估计（20 ms 一次），都要从头积分约 1 s，使超时从每球约 0.1 次升到约 1 次。哪一次求解超时取决于当时的 CPU 负载，于是触球时生效的计划、以及首触加速度峰值，每次运行都不一样。
5. **修正与验证。** `TorqueFreeTrack.sample` 在估计器收到新帧时（相机频率）就积分出未来 1.3 s 的姿态，与位置拟合一样不计入 MPC 的 20 ms 预算，MPC 只读缓存。修正后，同一配置重跑两次的结果完全一致（0/48 球改变），超时为 0，长方体 `support` 为 31/48、`euler` 为 32/48。

结论：长方体的“变差”是计时引起的随机性，不是几何问题。以后比较方法时，应先在同一配置上重跑一次，确认结果可重复，再做显著性检验。

- 局限：都是仿真，姿态直接来自模拟传感器；惯量假设已知；控制器仍按墙钟计时拒收迟到指令。

## 参考（均为非学习方法）

- Bäuml, Wimböck, Hirzinger, *Kinematically optimal catching a flying ball with a hand-arm-system*, IROS 2010：用约束非线性优化决定在哪里、何时、怎样接，接取率超过 80%。对应本项目的拦截 QP/MPC。
- Aghili, *A prediction and motion-planning scheme for visually guided robotic capturing of free-floating tumbling objects with uncertain dynamics*, IEEE T-RO 2012：用卡尔曼滤波估计翻滚物体的状态和惯量参数，做长时域预测再规划。这是 `TorqueFreeTrack` 的直接依据；把惯量比也纳入估计是下一步。
- Namiki, Ishikawa 等，高速视觉加多指手接下落的球和圆柱（ICRA 2004/2005）：基于模型的视觉反馈接取。
- Mirrazavi Salehian, Khoramshahi, Billard, *A dynamical system approach for softly catching a flying object*, T-RO 2016：只借用“手随物体运动一小段再减速”的思路；原文的 GMM 参数学习不用。
- 开源资源：[mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects)（Google Scanned Objects 的 MJCF，资产 CC-BY 4.0，XML 为 MIT），[obj2mjcf](https://github.com/kevinzakka/obj2mjcf)，[CoACD](https://github.com/SarahWeiii/CoACD)（凸分解）。接入真实扫描网格时，要先做凸包或凸分解，并处理“单个 projectile 几何体”的限制。

## 复现

```sh
python -m experiments.rotation_forecast --output-dir runs/rotation_forecast
python -m experiments.shape_catch --seed 1301 --profile normal --methods center pose euler support --shape rock --spins 2 5 10 --output-dir runs/rock_1301
python -m unittest experiments.test_rigid_rotation
```
