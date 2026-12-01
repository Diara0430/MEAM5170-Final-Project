# 代表性投掷动画

```powershell
python -B -m experiments.render_final --output results/videos
```

## 生成方式

- **配置：** 每段动画重新运行一次最终评估种子上的投掷，用的是**可实现配置**：预测式接触、接触信号延迟 20 ms、手部不读接触力。见 [results/perception_audit](../perception_audit/README.md)。渲染只读取运行中记录的状态，不影响运行结果。
- **时间窗与速度：** 从首次接触前 0.35 s 播放到接触后 0.6 s，以四分之一速度回放；每 10 ms 仿真一帧，每帧显示 40 ms。
- **画面：** 左边是全景，右下是手掌特写。
  - 橙色点：物体的真实轨迹。
  - 蓝色箭头：风力方向，只在风作用时显示。
  - 标题栏：距首次接触的时间和当前阶段。
  - 结束帧：显示结果。
- **格式：** 本机没有视频编码器，所以输出 GIF（约 1.5 MB）。另有 `*_sheet.png` 联系表，均匀取 6 帧，便于打印。

## 片段

| 文件 | 投掷 | 结果 |
| --- | --- | --- |
| `ball_calm_success` | 接球，无风（种子 4001，case 0） | 抓稳，完全合规 |
| `ball_steady_success` | 接球，持续侧风（4001，case 3） | 抓稳，完全合规 |
| `ball_gust_success` | 接球，阵风（4001，case 4） | 抓稳，完全合规 |
| `ball_gust_failure` | 接球，阵风（4001，case 1） | 未抓稳：球落在手的边缘后滑出 |
| `box_spinning_success` | 长方体，以 10 rad/s 旋转（4001，case 1） | 抓稳，完全合规 |
| `rock_success` | 石块（4002，case 1） | 抓稳，完全合规 |

两个阵风片段中，阵风在接触前约 0.5–0.7 s 就已结束（见标题栏），所以画面里看不到蓝色箭头。阵风造成的是之后的轨迹偏移。失败片段的接点偏差来自[阵风分析](../wind_rolling/README.md)中提到的可达范围限制。

每个片段的结果都与 `results/perception_audit/trials_predictive_contact.csv` 中 `pred_blind_d20` 变体的对应行一致。
