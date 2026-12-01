# 报告图

所有图都只从 `results/` 下已归档的 CSV 重新生成，不运行仿真：

```powershell
python -B -m experiments.make_figures --output results/figures
```

每张图都有 PNG（200 dpi）和 SVG 两种格式。配色用参考调色板的前三个类别色（蓝、橙、青），已通过色盲安全校验：相邻色在色盲视觉下的色差 ΔE 为 9.2，正常视觉下为 27.6。青色与背景的对比度低于 3:1，所以每根柱子都标了数值。

| 文件 | 内容 | 数据来源 |
| --- | --- | --- |
| `fig1_final_results` | 最终种子 4001–4012 上的完全合规率，三组对比：基线、最终配置（接触后使用仿真真值，作为上限）、可实现配置（预测式接触 + 接触信号延迟 20 ms + 无触觉）。误差线为 Wilson 95% 区间 | `final/trials_*.csv`、`perception_audit/trials_predictive_contact.csv` |
| `fig2_lead_sweep` | 提前闭指的提前量与抓稳率的关系（较硬的 0.01 s 手部接触，开发种子，每点 384 次）。图中标出默认值 115 ms；超过约 150 ms 时，手指在物体到达前就已合上，抓稳率骤降 | `cushion/trials_dev.csv` |
| `fig3_wind_stages` | 接球在三种风况下，完全合规数随流程逐步改动的变化：旧流程 → 滚动流程 → 加风估计 → 加尽力而为回退（新种子 962–973） | `wind_rolling/trials_confirm_*.csv`、`trials_fallback_confirm.csv` |
| `fig4_contact_ablation` | 不同接触感知设置下的完全合规率（最终种子）：接触信号延迟、无触觉、隐藏物体、预测式接触 | `final/`、`perception_audit/` |

图中文字为英文，便于直接放入报告。
