# Paper 3 — 从校准数字孪生到机制级路由故障：跨源激发、最小触发与反事实归因

> 对应国家自然科学基金申报书**研究内容三**。本目录是独立工作：论文不依赖、不引用其他两篇论文的方法或结果。
> 论文中的“故障”指**机制级故障**（可配置机制偏离参考值），不是源代码缺陷。

## 1. 问题与方法

黑盒距离矢量协议的机制级故障只有在逻辑事件、物理退化与语义事件以罕见顺序组合时才显现。本工作把由部分观测校准出的**多源数字孪生**变成离线搜索介质：

1. **行为校准**：协议无关的探测运动（每条链路 down→up→tamper→jam→unjam，每个节点 reset→reload）在 24 个机制假设上重放；只观测 $\rho=0.6$ 的节点路由表，按一致率打分，平局偏向默认配置。
2. **独立隐藏参考**：`hidden.py` 是另行编写的距离矢量引擎，与孪生不共享决策代码；差异在异步调度流、绝对迟滞带 `cand > cur - hyst*4` 等低层实现选择。迁移率因此是可测量值，而非“同一程序换参数”的恒等式。
3. **跨源扰动搜索**：动作空间 $6m+2n$（逻辑 down/up/tamper、物理 jam/unjam、语义 reset/reload）。PPO（2 层 tanh，折扣 0.95，60×6 回合，2,880 步）与覆盖引导模糊测试（同预算）在同一空间搜索；另有随机、单步贪心及三种单源 PPO 对照。
4. **缺陷特异成功准则**：同一序列在孪生中出现持续异常、在修复副本（默认配置）中不出现，才算成功；避免把通用扰动当成故障。
5. **极小触发与归因**：贪心删除得到 1-极小序列与原语模式；逐一修复四个机制并反事实重放，得到故障预测与“扰动→机制→异常”传播链。另设直接读出、症状启发式与未校准孪生三个基线。

四类植入故障：`timer`（hold=8）、`zeroadv`（零代价通告）、`nosplit`（关闭水平分割）、`metric`（丢包权重为 0）。库外故障：`hold5`（H=5）、`w07`（丢包权重 0.7），均不在校准库内。

## 2. 主要结果（6 拓扑 × 4 故障，全部脚本可复现）

| 指标 | 结果 |
|---|---|
| 精确机制恢复 | 16/24（66.7%）；跨实现留出保真度 0.978，默认副本 0.810 |
| 激发成功率 | 模糊测试 0.740；单步贪心 0.708；全源 PPO 0.708；仅语义 PPO 0.719；仅逻辑 PPO 0.542；仅物理 PPO 0.000；随机 0.214 |
| 显著性 | 模糊测试领先贪心 3.1 个百分点，95% bootstrap CI [-9.4, 14.6]，Wilcoxon P=0.53（不显著） |
| 可辨识实例条件成功率 | 模糊测试 / 仅语义 PPO / 全源 PPO 0.797；贪心 0.750；随机 0.242（16 实例） |
| 触发复现与迁移 | 106 条候选中 104 条在孪生上复现；其中 81.7% 迁移到独立隐藏实现，可辨识实例 93.5%、不可辨识实例 48.1% |
| 极小触发 | 2.99 → 2.75 个动作（缩减 8.0%），46 种原语模式 |
| 归因 top-1 | 直接读出 0.971 > 反事实 0.904 > 症状 0.625 > 未校准 0.346 |
| 校准消融 | 全知 0.562；完整校准 0.583；稀疏校准（30% 节点 / 20% 运动）0.333 |
| 覆盖桶数（2,880 步） | 模糊测试低于随机搜索（zeroadv 103.8 对 133.8；metric 137.2 对 161.7）——负面结果 |
| 覆盖反馈消融 | 有覆盖 0.667（72.2 条成功序列）对仅成功 0.250（198.2 条） |
| 库外故障 | hold5 激发 0.917 / 迁移 0.833；w07 激发 0.208 / 迁移 0 |
| 跨缺陷策略迁移 | 72 格均值 0.295，迁入 metric 最高 0.042 |
| 训练种子 | timer / zeroadv 三个种子成功率均为 1.000（仅这两个容易类别） |
| 开销 | 校准 1.1 s（最差 2.7 s）；搜索 5--10 s（最差 29.4 s） |

## 3. 工程结构

```
paper3_twin_fuzzing/
  src/
    world.py          # 拓扑、机制配置、异步 DV 世界模型、动作空间、异常判定（孪生）
    hidden.py         # 独立编写的隐藏参考 DV 实现（与孪生不共享决策代码）
    twin.py           # 24 候选机制库、协议无关探测运动、保真度
    env.py            # TwinEnv（缺陷特异成功、覆盖桶、观测向量）
    agents.py         # ActorCritic/PPO、随机/贪心基线、覆盖引导模糊测试（含反馈消融）
    minimize.py       # 1-极小化与原语模式
    attribution.py    # 四类修复、反事实重放、直接读出与症状基线
    experiments.py    # E1--E12 全量实验
    plotting.py       # 中英双语图（set_lang("zh")）
  scripts/
    run_experiments.py  # 全量实验入口
    summarize.py        # 汇总所有引用的统计量（含条件成功率与显著性检验）
    make_tables.py      # 由 CSV 生成论文表格
  data/               # 18 个 GraphML 拓扑（使用其中 6 个）
  results/tables/     # e1_calibration ... e12_seeds 共 12 张 CSV
  results/summary.txt # 汇总输出
  results/paper_tables.txt # 论文表格
```

复现命令（在项目根目录的 Python 环境中）：

```bash
python scripts/run_experiments.py --iters 60 --episodes 6 --budget 2880
python scripts/summarize.py > results/summary.txt
python scripts/make_tables.py
python src/plotting.py
```

`../papers/paper3_twin_fuzzing.md` 与 `paper3_twin_fuzzing_zh.md` 为双语稿件（含图 `figures_p3/`、`figures_p3_zh/`），由 `../papers/build_docx.py` 生成带 Word 原生公式的 `.docx`。

## 4. 依赖与使用条件

依赖 `numpy`、`scipy`、`networkx`、`pandas`、`torch`、`matplotlib`。方法假设拓扑已知、协议在距离矢量族内、机制在 24 候选库内、每实例至多一个故障，并把默认配置视为正确参考行为；重放限于不超过 8 个动作、10--12 节点子图。库外故障会返回最近的库内配置，此时不能照字面解读校准结果。

## 5. 目标期刊

Computer Networks / Computers & Security / IEEE Transactions on Network and Service Management。

## English summary

A calibrated multi-source digital twin of a black-box distance-vector protocol is used as an offline search medium for **mechanism-level faults** (configurable mechanisms deviating from their reference values, not source-code bugs). Protocol-agnostic probes calibrate a 24-configuration mechanism library from partial route tables; an independently written reference implementation makes transfer a measured quantity rather than an identity. PPO and a coverage-guided fuzzer search a $6m+2n$ cross-source perturbation space under a defect-specific success criterion; successful sequences are reduced to 1-minimal triggers and attributed by counterfactual repair, against a direct-read baseline. On six topologies and four planted faults, exact recovery is 16/24, fuzzing and all-source PPO reach 0.740 and 0.708 success (random 0.214), 81.7% of reproducible triggers transfer, and direct-read attribution reaches 0.971 top-1 accuracy versus 0.904 for counterfactual repair. Negative results (structural non-identifiability, a hard loss-blind metric, physical-only failure, lower fuzzer coverage, weak cross-defect transfer, out-of-library faults) are reported in the paper.
