# Paper 3 — 校准数字孪生作为黑盒路由协议的试验床：校准保真度、迁移与孪生搜索的局限

> 对应国家自然科学基金申报书**研究内容三**。本目录是独立工作：论文不依赖、不引用其他两篇论文的方法或结果。
> 论文中的“故障”指**机制级故障**（可配置机制偏离参考值），不是源代码缺陷。

## 1. 问题与方法

黑盒距离矢量协议的机制级故障只有在逻辑事件、物理退化与语义事件以罕见顺序组合时才显现。本工作把由部分路由表观测校准出的**三层数字孪生**变成离线搜索介质：

1. **行为校准**：故障无关但依赖机制库的探测运动（每条链路 down→up→tamper→jam→unjam，每个节点 reset→reload）在 24 个机制假设上重放；只观测 $\rho=0.6$ 的节点路由表，按一致率打分，平局偏向默认配置。
2. **独立隐藏参考**：`hidden.py` 是另行编写的距离矢量引擎，与孪生不共享决策代码；在相同调度与立即更新下，差异落在绝对迟滞带 `cand > cur - hyst*4.0`（孪生为相对迟滞带）。迁移率因此是可测量值，而非“同一程序换参数”的恒等式。
3. **跨源扰动搜索**：动作空间 $5m+2n$（逻辑 down/up/tamper、物理 jam/unjam、语义 reset/reload）。PPO（2 层 tanh，折扣 0.95，60×6 回合，每训练种子 2,880 步，5 个训练种子）与覆盖引导模糊测试（同预算、5 个搜索种子）在同一空间搜索；另有**等预算随机搜索**（2,880 步×5）、单步贪心及三种单源 PPO 对照。
4. **故障特异成功与已验证评估准则**：同一序列在孪生中出现持续异常、在修复副本（默认配置）中不出现，才算孪生成功；**已验证激发**还要求该异常在独立隐藏实现上同样出现。主口径为 $K=1$ 单条触发协议（取一次搜索发现的最短候选触发在留出种子上重放，适用于 E2/E12）；另报 $K\leq200$ 语料选择协议（随机/模糊测试从语料中取最短触发，逐条在隐藏实现上验证），两者回答不同问题，不可直接横比。
5. **极小触发与归因**：贪心删除得到 1-极小序列与原语模式；逐一修复四个机制并反事实重放，得到故障预测与“扰动→机制→异常”传播链。另设直接读出、症状启发式与未校准孪生三个基线。

四类植入故障 `timer`（hold=8）、`zeroadv`（零代价通告）、`nosplit`（关闭水平分割）、`metric`（丢包权重为 0）**全部**属于 24 候选校准库，是相对默认配置的单维机制偏离；库外故障为 `hold5`（H=5）、`w07`（丢包权重 0.7）。

## 2. 主要结果（6 拓扑 × 4 故障，全部脚本可复现）

| 指标 | 结果 |
|---|---|
| 精确机制恢复 | 16/24（66.7%，95% Wilson CI [0.467, 0.820]）；跨实现留出保真度 0.978，默认副本 0.810 |
| 已验证单条触发成功率（$K=1$） | 全源 PPO 0.565（95% cluster CI [0.446, 0.696]）> 仅语义 PPO 0.542 > 贪心 0.521 > 仅逻辑 PPO 0.471 > 随机 0.469 > 模糊测试 0.412 > 仅物理 PPO 0.000 |
| 语料选择协议（$K\leq200$，隐藏实现上验证） | 随机 0.875、模糊测试 0.785；与 $K=1$ 是不同协议，排序随触发选择协议而变 |
| 显著性（9 项报告比较） | 全源 PPO − 随机 +9.6 pp（cluster CI [+4.8,+14.8]，Wilcoxon P=0.0467，Holm W P=0.234，置换 P=0.060，Holm 置换 P=0.419）；全源 PPO − 模糊测试 +15.2 pp（Holm W P=0.032，Holm 置换 P=0.272）；六个 cluster 置换下限 0.031，cluster 层无统计显著排序，仅报实例层提示性结论 |
| 精确/误校准分层（已验证单条） | 精确 16 实例：0.569（fuzz）–0.709（ppo-all）；误校准 8 实例：0.100–0.275 |
| 触发复现与迁移（统一协议前语料） | 98 条候选（60 通用 PPO + 38 模糊测试，未按动作平面区分）中 96 条在孪生上复现；其中 83.3%（95% CI [0.745, 0.896]）迁移到独立隐藏实现，精确校准实例 93.0%、误校准实例 56.0% |
| 校准置信度（负面结果） | AUROC(间隔→精确)=0.418、AUROC(−熵→精确)=0.461；二值“全部迁移”标签 AUROC(间隔)=0.128、AUROC(−熵)=0.564；Spearman ρ(间隔, 连续迁移率)=−0.661（P=0.0020）、ρ(−熵)=+0.129（P=0.599）；12/24 实例间隔为 0（9/12 精确），其余 12 个中 7/12 精确 |
| 极小触发 | 3.07 → 2.78 个动作（缩减 9.5%），44 种原语模式 |
| 归因 top-1 | 直接读出 0.969 > 反事实 0.906（McNemar 精确 P=1.0，差异不显著）> 症状 0.615 > 未校准 0.375 |
| 校准消融（2×2） | 全知 0.546；完整校准 0.546（配对 Wilcoxon P=1.0）；obs30 0.429；motion20 0.446；稀疏 0.329 |
| 覆盖桶数（2,880 步） | 模糊测试低于随机搜索（zeroadv 103.8 对 133.8；metric 137.2 对 161.7）——负面结果 |
| 覆盖反馈消融 | 有覆盖 0.667（72.2 条成功序列）对仅成功 0.250（198.2 条） |
| 库外故障 | hold5 激发 0.917 / 迁移 18/22=0.818（拓扑均值 0.833）；w07 激发 0.208 / 迁移 0/5；直接读出 $\hat\theta$ 取值级 0/12、类别级 8/12 |
| 跨故障策略迁移 | 72 格均值 0.226，迁入 metric 最高 0.167 |
| 训练种子（E12，已验证 $K=1$，5 种子两层标准差） | timer 1.000（种子 sd 0.000 / 实例 sd 0.000）；zeroadv 0.625（0.102 / 0.463）；nosplit 0.558（0.048 / 0.375）；metric 0.075（0.104 / 0.256）；五个种子总均值 [0.5104,0.625,0.5729,0.5625,0.5521]，总体 sd 0.041 |
| 开销（与表 V 同源） | 校准 2.00 s（范围 0.73--3.65 s）；搜索 4.6--13.1 s（实例均值最大 20.6 s，最坏单次 30.6 s）；加校准后单实例最坏单次 32.6 s |

## 3. 工程结构

```
paper3_twin_fuzzing/
  src/
    world.py          # 拓扑、机制配置、异步 DV 世界模型、动作空间、异常判定（孪生）
    hidden.py         # 独立编写的隐藏参考 DV 实现（与孪生不共享决策代码）
    twin.py           # 24 候选机制库、故障无关探测运动、保真度
    env.py            # TwinEnv（故障特异成功、覆盖桶、观测向量）
    agents.py         # ActorCritic/PPO、等预算随机/贪心基线、覆盖引导模糊测试（含反馈消融）
    minimize.py       # 1-极小化与原语模式
    attribution.py    # 四类修复、反事实重放、直接读出与症状基线
    experiments.py    # E1--E12 全量实验（支持 --topo/--out 并行拆分）
    eval_protocol.py  # 统一单条触发 + 已验证激发评估（5 搜索种子，支持 --topo）
    plotting.py       # 中英双语图（set_lang("zh")）
  scripts/
    run_experiments.py  # 全量实验入口
    merge_split.py      # 合并按拓扑并行运行的结果 CSV
    merge_protocol.py   # 合并统一协议 CSV 并计算配对比较与敏感性分析
    paired_stats.py     # 九项配对比较（含 Holm 校正置换 P），输出 e2_protocol_pairs.csv
    summarize.py        # 汇总所有引用的统计量（Wilson CI、cluster bootstrap、Holm、McNemar、AUROC、Spearman）
    make_tables.py      # 由 CSV 生成论文表格
  data/               # 18 个 GraphML 拓扑（使用其中 6 个）
  results/tables/     # e1_calibration ... e12_seeds 与 e2_protocol*.csv
  results/summary.txt / results/protocol_full.txt # 统计量汇总
  results/paper_tables.txt # 论文表格
```

复现命令（在项目根目录的 Python 环境中）：

```bash
python scripts/run_experiments.py --iters 60 --episodes 6 --budget 2880
python scripts/summarize.py > results/summary.txt
python scripts/make_tables.py > results/paper_tables.txt
python src/plotting.py
```

复现统一协议（表 V、图 3、附录表 B.I）：

```bash
for tp in AttMpls Cernet Cesnet1993 Geant2012 Ibm Internetmci; do
  python src/eval_protocol.py --topo $tp &
done
wait
python scripts/merge_protocol.py > results/protocol_full.txt
python scripts/paired_stats.py
python scripts/make_tables.py > results/paper_tables.txt
python src/plotting.py
```

`../papers/paper3_twin_fuzzing.md` 与 `paper3_twin_fuzzing_zh.md` 为双语稿件（含图 `figures_p3/`、`figures_p3_zh/`），由 `../papers/build_docx.py` 生成带 Word 原生公式的 `.docx`。

## 4. 依赖与使用条件

依赖 `numpy`、`scipy`、`networkx`、`pandas`、`torch`、`matplotlib`。方法假设拓扑已知、协议在距离矢量族内、机制在 24 候选库内、每实例至多一个故障，并把默认配置视为正确参考行为；重放限于不超过 8 个动作、10--12 节点子图。库外故障会返回最近的库内配置，此时不能照字面解读校准结果；三个结构性不可解实例（Cernet/metric、Cesnet1993/nosplit、Cesnet1993/metric）因校准回退默认配置而无法激发，任何选择协议下已验证评分上限均为 21/24 = 0.875：单条触发下误校准实例仍可能在孪生上通过，而语料选择并经验证时随机搜索达到该上界。训练 episode 种子偏移为 `seed*100000 + 50000 + it*100 + ep`，与所有评估种子不相交；fuzzer 与随机搜索、E5/E11 统一按长度排序后取最短触发。

## 5. 目标期刊

Computer Networks / Computers & Security / IEEE Transactions on Network and Service Management。

## English summary

A route-table-calibrated three-layer digital twin of a black-box distance-vector protocol is used as an offline search medium for **mechanism-level faults** (configurable mechanisms deviating from their reference values, not source-code bugs). Fault-agnostic but library-dependent probes calibrate a 24-configuration mechanism library from partial route tables; an independently written reference implementation makes transfer a measured quantity rather than an identity. PPO and a coverage-guided fuzzer search a $5m+2n$ cross-source perturbation space under a fault-specific success criterion, against equal-budget random search and one-step greedy look-ahead; successful sequences are reduced to 1-minimal triggers and attributed by counterfactual repair, against a direct-read baseline. All methods are evaluated under one verified $K=1$ single-trigger protocol (E2/E12) requiring the fault-specific anomaly on both the twin and the hidden implementation, with a separate $K\leq200$ corpus-selection setting. On six topologies and four planted faults, exact recovery is 16/24; all-source PPO leads at $K=1$ (0.565, $+9.6$ pp over random search, Holm Wilcoxon $P=0.234$, Holm cluster permutation $P=0.419$), while at $K\leq200$ random and the fuzzer reach 0.875 and 0.785, showing that the ranking depends on the trigger-selection protocol; on the pre-unified-protocol corpus 81.7% of reproducible triggers transfer, and direct-read attribution reaches 0.969 top-1 accuracy versus 0.906 for counterfactual repair (McNemar P=1.0, no significant difference). Negative results (structural non-identifiability, a hard loss-blind metric, physical-only failure, lower fuzzer coverage, uninformative calibration confidence, weak cross-fault transfer, small PPO seed variance versus large cross-instance heterogeneity, and out-of-library faults) are reported in the paper.
