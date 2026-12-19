# Paper 2 — 受限观测下路由机制的行为等价反演（决策一致性符号回归与等效模拟器）

> 对应申报书 **研究内容二**：双重受限约束下私有协议核心机制的多模态融合反演方法
> （结构模态度量函数反演 + 传播机制反演 + 物理/语义模态辅助 + 等效决策模型）
>
> 论文定位（第 2 轮修订后）：**方法学论文**——从受限观测反演路由机制的行为等价模型，
> 不预设协议为私有，也不宣称真实管理面数据上的验证（列为未来工作）。

论文稿件见 `../papers/paper2_inversion.md`（英文）与 `../papers/paper2_inversion_zh.md`（中文），
Word 版为同名 `.docx`，参考文献表为 `../papers/refs_paper2_inversion*.md`。

## 1. 问题定义

已知：拓扑 $G=(V,E)$、链路特征 $X\in\mathbb{R}^{m\times d}$（时延、丢包、利用率、SNR）、
以及**部分**观测到的转发表 $\mathrm{RT}^{\mathrm{obs}}\subseteq V\times D\times N(v)$
（只在部分有序对上可读，且含报告错误）。

未知：度量函数 $f_\theta$ 的形式与参数、选路规则（最短路 / ECMP / 本地偏好 / 跳数优先 / 策略禁边）、
传播机制（洪泛 / 距离矢量 / 受限范围）与计时器（每跳时延、更新周期、传播半径）。

目标：输出**可解释的符号表达式** $\hat f$ 与规则，使由它们装配的模拟器在未观测的 $(v,d)$ 上仍然准确。

## 2. 方法（已实现）

1. **决策一致性适应度**（`src/inversion.py`）：`F = c - w*s - lam_p*p_phys - lam_s*p_sem`，其中
   `c` 为路径一致率（观测下一跳是否落在最短路，相对容差 1e-7），`s` 为归一化最短路松弛
   （三角不等式保证非负且为零当且仅当全部观测一致）。
2. **模板库种子 + 常数精调的遗传编程**（`src/gp.py`）：312 个低复杂度模板（加性/乘积/单特征）
   → 随机常数打分取前 14 → Nelder–Mead 精调；演化用精英、锦标赛、子树交叉、点变异、根包裹、
   去重与随机移民，一致率到 1 早停，输出"最优分数 0.005 内最小复杂度"的简约解。
3. **多源观测约束**：物理读数进入截断二次残差，语义阈值标签进入序关系 hinge。
4. **选路规则与策略例外**（`src/policy.py`）：九个候选特征上的深度 3 决策树 / 100 树随机森林，
   以"有效集"评估；检出规则为 `cons < 0.98 或 森林 - 符号 > 0.05`；禁边由贪心投票辨识（至多 15 轮）。
5. **传播机制与计时器**（`src/propagation.py`）：覆盖判定截断 + BIC 判别洪泛/距离矢量，
   网格搜索 δ 与 T。
6. **等效模拟器**（`src/simulator.py`）：事件驱动快照，按机制计算各节点学习时刻并重算转发表。

与设计稿的差异：设计稿中的"不变性因果特征筛选"未单独实现，改为在 E1 中以**活跃变量恢复率**
直接评价表达式选出的特征集；DSR/PySR 未引入 Julia 依赖，改用**逐点符号回归**（同一 GP 引擎，
目标为物理读数上的相对 RMSE）作为基线；GATv2 作为黑盒基线，实测为负结果。

## 3. 工程结构

```
paper2_inversion/
  src/
    data.py          拓扑加载、特征合成（9 个非树拓扑 × light/moderate/heavy）、度量族、观测采样
    routing.py       all_pairs（scipy dijkstra）、consistency、valid_under
    gp.py            表达式树、变异/交叉、模板种子、常数精调、GP 主循环
    inversion.py     RoutingProblem（适应度/约束/模板库）、fit_linear、pointwise_gp、metric_error
    gat.py           GATv2（目标条件化、scatter 注意力、输入梯度归因）
    policy.py        选路变体、有效集、候选特征、树/森林蒸馏、贪心例外学习
    propagation.py   三种传播机制、BIC 推断
    simulator.py     事件驱动快照、轨迹准确率
    experiments.py   E1–E9（含 e1_rep、E7/E8/E9 多随机种子）
    plotting.py      7 张中英双语图（results/figures, results/figures_zh）
  scripts/
    run_experiments.py   --only e1,e1rep,e2,... | --quick
    summarize.py         打印论文表格所需的统计量
    stats_repeats.py     重复实验的均值±标准差与配对 Wilcoxon 检验
    slack_stats.py       随机表达式与模板种子的归一化松弛 s 的量级
  data/             18 个 GraphML（与 paper1 共用来源）
  results/tables/   e1_benchmark, e1_repeats, e2_identifiability, e3_multimodal, e4_policy,
                    e5_propagation, e6_simulator, e7_weight, e7_slack, e8_ablation,
                    e8_vanilla_full, e9_robustness
  results/figures*/ 7 张图的 PDF/PNG
```

依赖：numpy、scipy、pandas、scikit-learn、torch（CPU）、networkx、matplotlib。

## 4. 复现

```bash
cd paper2_inversion
../.venv/Scripts/python.exe scripts/run_experiments.py                 # 全量 E1–E9（单核约 50 分钟）
../.venv/Scripts/python.exe scripts/run_experiments.py --only e4,e5   # 指定子集
../.venv/Scripts/python.exe scripts/run_experiments.py --quick         # 快速自检
../.venv/Scripts/python.exe scripts/summarize.py                       # 打印各表统计
../.venv/Scripts/python.exe scripts/stats_repeats.py                   # 重复实验：均值±标准差、配对 Wilcoxon p
../.venv/Scripts/python.exe scripts/slack_stats.py                      # 松弛 s 的分布（第IV-A、VI-H节）
../.venv/Scripts/python.exe -c "import sys; sys.path.insert(0,'.'); from src import plotting as P; [ (P.set_lang(l), P.make_figures('results')) for l in ('en','zh') ]"
```

## 5. 实验清单

| 编号 | 内容 | 规模 | 表/图 |
|---|---|---|---|
| E1 | 度量恢复基准：hop / linear-additive / GATv2 / ours | 9 拓扑 × 4 族 × 2 种子 = 72 | 表 III / 图 1、图 7 |
| E1r | 搜索重复性：同 72 实例 × 5 个搜索种子 | 72 × 5 = 360 | 表 IX 旁正文（第VI-B节） |
| E2 | 观测率 ρ ∈ {.10,.25,.50,1.00} 与错误率 ε ∈ {0,.05,.10} | 4 拓扑 × 2 族 × 6 配置 | 表 IV / 图 2 |
| E3 | 观测源消融（结构/物理/语义/合并）+ 逐点符号回归 | 4 拓扑 × 2 种子 × 2 观测率 | 表 V / 图 3 |
| E4 | 选路变体（sp/ecmp/lp_snr/hop/avoid）、规则蒸馏、例外学习 | 4 拓扑 × 2 种子 × 5 变体 | 表 VI / 图 4 |
| E5 | 传播机制识别与计时器估计 | 9 拓扑 × 3 机制 × 2 噪声 × 2 观测比例 × 8 = 864 | 表 VII / 图 5 |
| E6 | 等效模拟器与误差分解（inferred/true-metric/true-timers/oracle/static） | 4 拓扑 × 3 族 | 表 VIII / 图 6 |
| E7 | 约束权重 λ ∈ [0,3.0] 六档的敏感性（4 种子）；E7b 松弛权重 w ∈ {0.1,0.3,1,3} | 2 拓扑 × 4 种子 × 2 观测率 × 6 λ × 2 变体（192 行）；8 实例 × 4 w | 表 X / 正文 |
| E8 | 模板种子/常数精调 2×2 消融（4 种子）；无模板 GP（PySR 风格）全量基线 | 4 拓扑 × 2 族 × 4 种子 × 4 单元（128 行）；72 实例 | 表 IX / 正文 |
| E9 | 族外度量（√l 语法内、exp 语法外）；10% 误报读数（带/不带截断），4 种子 | 4 拓扑 × 4 种子 × 5 设置（80 行） | 表 XI / 第VI-I节 |

## 6. 主要结果（与稿件一致）

- E1：ours acc 0.992 / acc_dec 0.981 / err 中位 0.040；linear-additive 0.912 / 0.670 / 0.127；
  GATv2 0.608 / 0.538；hop-count 0.757 / 0.000。精确恢复 0.208，活跃变量恢复 0.389。
- E1r（5 搜索种子）：逐实例均值 acc_dec 0.977 ± 0.047，best-of-5 0.995，实例内种子间标准差均值 0.025，
  err 中位 0.042，精确恢复 0.217；配对 Wilcoxon 对 hop-count p=1.0e-13、linear-additive p=6.5e-9、GATv2 p=1.7e-13。
- E2：ρ 从 0.10 到 1.00，acc_dec 0.959→0.987；ε=0.10（ρ=0.25）acc_dec 0.907、一致率 0.886。
- E3：仅结构 0.933（ρ=0.10）→ 0.994（ρ=0.25）；逐点回归 0.640（低于跳数 0.750）。
- E4：sp/ecmp 符号解 1.000/0.999；lp_snr 森林 1.000 对符号 0.680（检出 1.0）；
  hop 检出 0.5；avoid 例外 F1 0.318。
- E5：机制识别 0.900（全观测无噪 0.958–1.000）；T 精确 82.4%，R 精确 92.7%。
- E6：inferred 0.988/0.982/0.987，static 0.965/0.931/0.931，误差几乎全部来自度量。
- E7（4 种子，192 行）：λ=0/.05/.10/.30/1.0/3.0 的 acc_dec 0.962/0.958/0.953/0.957/0.948/0.916，
  一致率 0.994/0.989/0.973/0.969/0.813/0.726；相对 λ=0.10 的配对 p 为 0.47/0.49/—/0.84/0.84/0.011，
  即 8 行/档时的 λ=0.10 "骤降"是抽样噪声，只有 λ=3.0 显著更差。E7b 四个 w 给出逐实例相同结果（0.989 / 0.029）。
- E8（4 种子）：template+refine 0.977±0.033 / 0.027 / 精确 0.438；template-only 0.966±0.041 / 0.093 / 0.156（p=0.077）；
  random+refine 0.926±0.082 / 0.100 / 0.062（p=9.8e-4）；vanilla-gp 0.921±0.095 / 0.101 / 0.062（p=1.7e-3）；
  全 72 实例 vanilla-gp acc 0.982、acc_dec 0.940、err 0.090、精确 0.042。
- E9（4 种子）：out-of-family 0.995±0.009 / 0.020 / 0.998；out-of-grammar 0.996±0.009 / 0.026 / 0.998；
  clean 0.971±0.043 / 0.038 / 0.935；outlier10-truncated 0.953±0.103 / 0.027 / 0.956（p=0.88 vs clean）；
  notrunc 0.671±0.404 / 0.057 / 0.000（p=3.0e-3 vs clean）。

## 7. 目标期刊

Computer Networks (Elsevier) / Journal of Network and Systems Management /
IEEE Transactions on Network and Service Management。
