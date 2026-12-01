# 抓后掌面倾斜反馈（球板平衡式）：负结果

## 动机与方法

[掉落时序分析](../drop_timing/README.md)显示，`support` 的晚期失败（>400 ms）表现为物体在掌内缓慢移动。团队此前按静态重力力旋量评分选固定倾角（`hold_tilt_shadow`、`hold_live_pilot`），没有带来改善。这里改用反馈：参考球板平衡和滚动接触镇定（[Woodruff & Lynch, Robotic Contact Juggling](https://arxiv.org/abs/2102.10421)，LQR 镇定滚动；[Ryu, Ruggiero & Lynch](https://core.ac.uk/download/55119017.pdf)），按物体在掌面内相对保持起点的位移 e 和速度，令掌坐标系中重力的切向分量指回起点：

u = sat(kp·e + kd·ė)，g_palm,desired = g_palm,0 − [u, 0]

小角度下，把当前掌坐标重力 a 转到目标 b 的掌面转动为 δ = b × a。掌心接球点保持不动，用阻尼最小二乘把掌面运动旋量映射为关节速度，再按速度 0.5 rad/s、加速度 2 rad/s² 限幅，积分成手臂参考轨迹，交给原有的截止期滤波器跟踪。实现见 `controllers/palm_balance.py`，没有使用学习方法。影子模式只计算、不下发，其结果与 `support` 逐项相同。

## 结果

种子 1301–1312，四种物体，每种 96 次投掷，固定计时，与 `support` 配对（相同发射、自旋和首次接触）。`support` 重跑结果与 `results/irregular_catch/trials_fixed.csv` 逐项一致。

| 参数 | 起始 | 抓稳 | 增/减 | p | 完全合规 | 增/减 | p | 加速度超限 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `support` | — | 286 | — | — | 244 | — | — | 73 |
| b8soft：kp 4，kd 1，≤8° | 300 ms | 281 | 3/8 | 0.23 | 241 | 3/6 | 0.51 | 73 |
| b8：kp 7，kd 1.5，≤8° | 300 ms | 280 | 2/8 | 0.11 | 240 | 2/6 | 0.29 | 73 |
| b12：kp 10，kd 2，≤12° | 300 ms | 277 | 3/12 | 0.035 | 238 | 3/9 | 0.15 | 74 |
| b8early | 150 ms | 259 | 4/31 | <0.001 | 197 | 4/51 | <0.001 | 128 |
| b12early | 150 ms | 252 | 6/40 | <0.001 | 198 | 5/51 | <0.001 | 125 |

p 为配对精确 McNemar 检验。所有参数都是丢的多于救的；从 150 ms 开始倾斜会在手指还在合拢时扰动接触，明显更差，并增加关节加速度超限。在 `support` 失败且物体未飞出（漂移 <100 mm）的 53 次中，b8 的最大漂移中位数只变化了 −0.1 mm。没有任何参数在开发集上优于基线，所以没有运行留出组确认（已启动的留出运行在得出该结论后停止，未使用其结果）。`balance` 方法保留为可选项，不作为默认。

## 原因

1. **时机不对。** 真正掉落的 43 次都在约 0.2 s 内从手侧面滑出，手臂在 4 rad/s² 限制下 100 ms 只能转约 1°。晚期失败的 40 次物体到 2.3 s 仍在手中，见掉落时序分析中的渲染图。
2. **重力不是主导力。** 物体重 0.59 N，倾斜 8° 只提供约 0.08 N 切向分量；保持阶段的手指法向力在长方体例子中为 20–340 N（`results/hold_motion_force_timeline`）。掌内移动主要来自手指合拢把物体抬进拳心，而不是沿掌面下滑。
3. **手指模型过强。** LEAP 手指执行器 kp=20 N·m/rad，且没有力矩上限；真实 LEAP 手默认电流上限 300 mA（最高约 550 mA，[LEAP_Hand_API](https://github.com/leap-hand/LEAP_Hand_API)），对应关节力矩远小于 1 N·m。对 4 个晚期失败加 0.3/0.6/1.0 N·m 上限的冒烟测试中，只有一次由失败变为抓稳，漂移没有系统性改善；后续检查发现大接触力实际来自物体嵌入手部网格，见 [results/finger_model](../finger_model/README.md)。

## 复现

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.palm_balance_study --shape box --seeds 1301 1302 1303 1304 1305 1306 --output runs/palm_balance/dev_box_a.csv
python -B -m experiments.summarize_paired runs/palm_balance/dev_*.csv
python -B -m unittest experiments.test_palm_balance
```

`trials_dev.csv` 包含全部 2304 次运行，`balance_max_palm_tilt_deg` 是实际掌面相对起点的最大倾角。
