# 灵巧手动态接取：论文与代码参考

检索日期：2026-11-30。范围是动态拦截、接触缓冲、机械臂与多指协调、接触力分配及防滑；这不是对所有论文和代码的穷尽清单。项目约束为不使用机器学习：以下明确区分可以研究的解析/优化模块和各论文完整系统中可能存在的学习模块。下面是基于公开资料的阅读结论，不代表已安装、复现或验证外部仓库。

项目后续工作原则：遇到新的技术问题，先检索相关论文和开源实现，核查方法、适用前提与许可证，再结合本项目的力学、计算和控制需求设计与验证改进；不引入机器学习。

## 最值得先看的论文

### 1. CoorGrasp：接触建立与多指力协调

- [项目页](https://ada-grasp-ctrl.github.io/)；[论文](https://arxiv.org/abs/2607.03557)；[公开仓库](https://github.com/ada-grasp-ctrl/ada-grasp-ctrl)。
- ICRA 2026 工作。控制部分用接触信息、解析接触模型与预测优化，分为接近/建立接触和协调施力阶段，考虑手臂—手协同以及接触力的动态重分配。公开仓库包含 MuJoCo 控制评估，并列出 LEAP Tac3D、Allegro、Shadow。
- 对本项目的价值：目前我们的反馈方案曾在形成短暂对向支撑后失去支撑。可研究它如何判断多接触的力平衡、如何逐步施力，以及何时转换阶段。应把它用于**手与物体已经开始接触之后**的设计参考，不将桌面抓取结果等同于高速飞行接球效果。
- 约束：其完整数据与抓取生成流程有学习式组件，可用解析规划取代，不应引入训练模型；仓库说明目前没有项目级许可证，LEAP Tac3D 网格来源也未完全明确。公开可读不等于被许可复制、修改和再分发，复制具体代码/素材前须取得明确许可。
- 本地现状：`controllers/contact_phase_closure.py` 已有按接触调整的实验，`results/phase_loss_audit/README.md` 给出了失去支撑的案例。可以设计新的持续支撑判据并与现有实验比较，不应声称项目还没有接触反馈。

### 2. TacDexGrasp：LEAP 手的摩擦约束与力分配

- [2026 年论文](https://arxiv.org/abs/2603.07040)，使用 LEAP 手与触觉反馈。论文中的接触力分配采用二阶锥规划（SOCP），通过接触处切向力与法向力的关系控制滑移风险，也考虑旋转滑移。
- 适用部分：研究接触力约束、摩擦余量、力分配与重力/惯性估计。**完整系统的初始抓取姿态预测使用学习网络**；不应把这一部分带进课程项目，可用现有几何搜索代替。论文主要研究已建立抓取后的保持和搬运，不能直接证明可处理飞行碰撞。
- 本地已有 `controllers/friction_hold.py`，其中已探索摩擦风险、相对运动和接触力 QP；下一步应先比较其假设与实验结果，特别是球体半径、执行器映射、接触切换及长方体适配，而不是重复声称从零添加摩擦分析。
- 截至检索时未在论文页面确认公开实现仓库；没有验证可直接运行的代码。

### 3. Real-Time Force Regulation for Whole-Hand Dexterous Grasping

- [论文](https://arxiv.org/abs/2609.30082)；[项目页](https://sangminkim-99.github.io/reactive-grasp-whole-hand/)，2026 年预印本。
- 使用物体几何与关节姿态估计整个手部的接触，并反复求解考虑摩擦和执行器限制的接触力分配。适合参考多关节、多部位接触持续变化时的力学建模；论文实验并不等于我们当前带重力的高速接球。
- 其项目页在检索时标注“Code Soon”，未找到可直接运行的实现。控制建模思路可参考，不应假定完整视觉系统无需进一步筛查学习组件。

### 4. Catching Objects with a Robot Arm using MPC

- [Gold 等，ACC 2022 论文信息](https://cris.fau.de/publications/268557320/)；[作者说明](https://ralfroemer99.github.io/publication/2022-acc-catching-objects-with-a-robot-arm-using-model-predictive-control)。
- 将弹道、末端接触位姿和机械臂约束写进统一 MPC，7 自由度机械臂在仿真和实物上验证。适合参考可达性、落点和运动约束；其研究重点是机械臂拦截，并非完整 LEAP 手防滑。
- [GRAMPC 求解器](https://github.com/grampc/grampc)是通用非线性 MPC 工具，不代表论文完整接球工程。我们已有 `controllers/catching_mpc.py`，因此应针对预测误差、约束与计算时限做对照，而不是简单换求解器。

### 5. Impact-Friendly Object Catching at Non-Zero Velocity

- [论文](https://arxiv.org/abs/2209.12563)，IROS 2023。
- 可参考约束 QP 降低手物接触瞬间相对速度、并将接触后缓冲作为单独阶段。其完整方法还使用从人类示范学习得到的运动与可变刚度：课程项目只能借鉴非学习的速度匹配和手工设计阻抗/导纳部分。
- 该论文关注非抓持式接取；力学思想不能直接等同于多指闭合与长期防滑。

### 6. Finger Flow

- [DLR 论文与出版信息](https://elib.dlr.de/218609/)。它研究机械臂到达与多指抓取同时进行、根据物体和手指状态反应式调整运动。
- 可参考接近阶段的手臂—手协调和碰撞回避，但其移动抓取任务并不等同于高速抛接。本次未确认可用的官方开源实现。

## 公开代码与模型

| 资源 | 能参考什么 | 对我们的限制 |
| --- | --- | --- |
| [CoorGrasp 仓库](https://github.com/ada-grasp-ctrl/ada-grasp-ctrl) | README 指向 `src/ada_grasp_ctrl/utils/grasp_controller.py`，含优化控制；支持 MuJoCo 和 LEAP Tac3D | 无项目级代码许可证；维护环境为 Linux，完整流程有学习抓取生成；不能假定 Windows 可直接运行。 |
| [GraspQP](https://github.com/leggedrobotics/graspqp) | 接触几何、摩擦锥近似与力闭合 QP，用于生成抓取姿态 | MIT 主许可证，但依赖及机器人素材有各自条款；主要是抓取合成，默认 Linux/CUDA 与可选 Isaac Lab，不是 MuJoCo 接球控制器。优化/自动微分本身不等于训练，但需审查具体流程。 |
| [GraspIt!](https://github.com/graspit-simulator/graspit) | 抓取力空间、姿态质量、不同几何接触 | 独立仿真器，不是当前 MuJoCo 代码；GPL；官方文档称部分力优化代码较少测试或仍在开发。 |
| [MuJoCo Menagerie LEAP 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/main/leap_hand) | LEAP 的 MJCF 模型、关节与执行器定义 | 我们已有相应模型；模型本身不提供飞行接球或防滑策略。核对具体模型的许可证。 |
| [GRAMPC](https://github.com/grampc/grampc) | 带约束非线性 MPC 的通用实现 | 并非接球论文的完整工程；移植前评估平台、计算时限和许可证。 |
| [mj_manipulator](https://github.com/personalrobotics/mj_manipulator) | MuJoCo 机械臂 IK、轨迹规划、执行与接触相关接口 | 作者已归档并停止维护；不是多指动态接球器。查阅其后继项目和许可证再使用。 |

## 明确排除或仅作场景参考

- [DexCatch](https://dexcatch.github.io/)直接研究多种物体的灵巧手接取，但核心策略为强化学习，不能用于本项目控制器；可以查看任务设定与评估指标。
- [Dynamic Handover](https://binghao-huang.github.io/dynamic_handover/)包含双灵巧手抛接，但系统采用多智能体强化学习及学习式预测；只参考任务分解和失败类型。
- [Whole-Hand 2026 项目页](https://sangminkim-99.github.io/reactive-grasp-whole-hand/)标注代码待发布；不能把它描述为现成开源实现。
- [TacDexGrasp](https://arxiv.org/html/2603.07040)的触觉 SOCP 是可研究的非学习部分，但完整系统的姿态预测是学习式模块。

## 对当前代码建议的下一步

1. 在已有 `results/phase_loss_audit` 的固定首触案例上，先离线记录每个有效接触的法向、摩擦锥余量、位置和力矩臂，统计支撑持续性及接触消失；区分尚未接触与检测到接触但没有负载。
2. 在现有 `controllers/friction_hold.py` 的基础上检查是否适用于旋转长方体、近掌和掌面接触；不要假设力闭合或一个摩擦比能保证动态抓稳。
3. 借鉴 CoorGrasp 的阶段与力平衡思路，实现**仅用于离线评分或影子模式**的接触集合/力分配可行性诊断。先记录解算是否可行、力矩限幅、质量/摩擦不确定性与计算时间，确保实际执行器能够实现所求力。
4. 在首触状态匹配条件下比较原控制、影子和有限幅候选；统计落地、完整保持窗口、相对位移和转角、对向支撑持续时间、接触力、接触点运动、关节力矩和截止时间。再用新种子、球体及不同长方体姿态评估，未接触/不可达情况保留在总分母。
5. 若以后做实机，需要用实际可获得的触觉/视觉量替换仿真的理想接触和物体质心信息；接触估计误差、传感器延迟和仿真物理参数要单独验证。
