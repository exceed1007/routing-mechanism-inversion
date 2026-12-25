"""Publication-quality figures for the twin-based elicitation paper.

Both language editions are rendered from the same CSV tables: ``set_lang("zh")``
switches every label through ``_t`` and redirects the output to ``figures_zh``
so the two editions never overwrite each other.  No numeric quantity depends on
the language, which keeps the two documents numerically identical.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
})

_LANG = "en"

DEF_ZH = {"timer": "定时器", "zeroadv": "零代价通告", "nosplit": "无水平分割",
          "metric": "度量"}
DEF_COLOR = {"timer": "#4C72B0", "zeroadv": "#DD8452", "nosplit": "#55A868",
             "metric": "#8172B3"}
METH_ZH = {"random": "随机", "greedy": "贪心", "ppo-L": "PPO-L", "ppo-P": "PPO-P",
           "ppo-S": "PPO-S", "ppo-all": "PPO-全", "fuzz": "模糊测试"}
METH_COLOR = {"random": "#8C8C8C", "greedy": "#DD8452", "ppo-L": "#4C72B0",
              "ppo-P": "#55A868", "ppo-S": "#8172B3", "ppo-all": "#C44E52",
              "fuzz": "#937860"}
VAR_ZH = {"oracle": "全知孪生", "calibrated": "校准孪生", "obs30": "观测30%",
          "motion20": "运动20%", "sparse": "稀疏（双重）"}
ATT_ZH = {"counterfactual": "反事实归因", "direct": "直接读出",
          "nominal": "未校准归因", "symptom": "症状启发式"}


def set_lang(lang: str) -> None:
    """Switch the figure language between ``en`` and ``zh``."""
    global _LANG
    _LANG = lang
    if lang == "zh":
        plt.rcParams["font.family"] = ["Times New Roman", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
        plt.rcParams["axes.unicode_minus"] = True


def _t(en: str, zh: str) -> str:
    return zh if _LANG == "zh" else en


def _fdir(res: str) -> str:
    d = os.path.join(res, "figures_zh" if _LANG == "zh" else "figures")
    os.makedirs(d, exist_ok=True)
    return d


def _save(fig, path: str) -> None:
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)


def _tab(res: str, name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(res, "tables", name + ".csv"))


def _bool(s) -> pd.Series:
    return s.astype(str).str.lower().isin(("true", "1"))


def _wilson(k, n, z=1.96):
    """Wilson score 95% confidence interval (matches the text and tables)."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


# --------------------------------------------------------------------------- #
# Fig. 1  framework overview
# --------------------------------------------------------------------------- #
def fig_framework(res: str):
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, txt, fc="#EDF2FA", ec="#3C5A8A"):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                           fc=fc, ec=ec, lw=0.9)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.2,
                linespacing=1.35)
        return (x, y, w, h)

    def arrow(x1, y1, x2, y2, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=8, lw=0.8, color="#4A4A4A",
                                     linestyle=ls,
                                     connectionstyle="arc3,rad=0.0"))

    box(1, 24, 20, 13,
        _t("hidden implementation\n$\\mathcal{T}^\\star=(G,\\theta^\\star)$\n"
           "(black box)", "隐藏实现\n$\\mathcal{T}^\\star=(G,\\theta^\\star)$\n（黑盒）"),
        fc="#FDECEC", ec="#A34A4A")
    box(26, 24, 21, 13,
        _t("partial observations\nroute tables ($\\rho$)\nlink quality, logs",
           "部分观测\n路由表（比例 ρ）\n链路质量、日志"))
    box(52, 24, 22, 13,
        _t("behavioural calibration\nprobe campaign over $\\Theta$\nOccam tie-break",
           "行为校准\n在假设库 Θ 上回放探测\n默认配置优先"))
    box(79, 24, 20, 13,
        _t("calibrated twin\n$\\hat{\\mathcal{T}}=(G,\\hat{\\theta})$\n"
           "+ repaired copy", "校准孪生\n$\\hat{\\mathcal{T}}=(G,\\hat{\\theta})$\n"
           "＋修复副本"), fc="#EAF4EA", ec="#4A7A4A")

    box(52, 3, 22, 13,
        _t("cross-source search\nPPO agent | coverage\nfuzzer | random, greedy",
           "跨源搜索\nPPO 智能体｜覆盖引导\n模糊测试｜随机、贪心"))
    box(26, 3, 21, 13,
        _t("minimal trigger\nablation to 1-minimal\nprimitive pattern",
           "最小触发序列\n消融至 1-极小\n原语模式"))
    box(1, 3, 20, 13,
        _t("counterfactual\nattribution\nrepair $\\to$ replay $\\to$ class",
           "反事实归因\n修复→重放→故障类"), fc="#FDF4E6", ec="#9A6B2F")

    arrow(21.7, 30.5, 25.4, 30.5)
    arrow(47.7, 30.5, 51.4, 30.5)
    arrow(74.7, 30.5, 78.4, 30.5)
    arrow(89, 23.4, 65.5, 16.9)
    arrow(51.4, 9.5, 47.7, 9.5)
    arrow(25.4, 9.5, 21.7, 9.5)
    # replay arrow back to the hidden implementation
    ax.add_patch(FancyArrowPatch((11, 16.9), (11, 23.4), arrowstyle="-|>",
                                 mutation_scale=8, lw=0.8, color="#4A4A4A",
                                 linestyle="--"))
    ax.text(12.4, 20.0, _t("replay minimal triggers", "重放最小触发序列"),
            fontsize=6.4, color="#4A4A4A", rotation=90, va="center", ha="left")
    _save(fig, os.path.join(_fdir(res), "fig_framework.pdf"))


# --------------------------------------------------------------------------- #
# Fig. 2  calibration
# --------------------------------------------------------------------------- #
def fig_calibration(res: str):
    df = _tab(res, "e1_calibration")
    df["exact"] = _bool(df["exact"])
    defects = ["timer", "zeroadv", "nosplit", "metric"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    fig.subplots_adjust(wspace=0.42)

    # (a) exact recovery rate
    vals = [df.loc[df["defect"] == d, "exact"].mean() for d in defects]
    cnt = [df.loc[df["defect"] == d, "exact"].sum() for d in defects]
    tot = [len(df[df["defect"] == d]) for d in defects]
    bars = ax[0].bar(np.arange(4), vals, width=0.6,
                     color=[DEF_COLOR[d] for d in defects],
                     edgecolor="0.25", lw=0.5)
    for i, (v, c, t) in enumerate(zip(vals, cnt, tot)):
        ax[0].text(i, v + 0.03, f"{int(c)}/{t}", ha="center", fontsize=6.8)
    ax[0].set_xticks(np.arange(4))
    ax[0].set_xticklabels([_t(d, DEF_ZH[d]) for d in defects], rotation=14)
    ax[0].set_ylim(0, 1.18)
    ax[0].set_ylabel(_t("exact recovery rate", "机制精确恢复率"))
    ax[0].set_title(_t("(a) mechanism recovery", "(a) 机制恢复"))

    # (b) fidelity calibrated vs nominal
    w = 0.34
    for k, (col, lab) in enumerate((("fid_cal", _t("calibrated twin", "校准孪生")),
                                    ("fid_nom", _t("uncalibrated", "未校准")))):
        vals = [df.loc[df["defect"] == d, col].mean() for d in defects]
        ax[1].bar(np.arange(4) + (k - 0.5) * w, vals, width=w,
                  color=("#4C72B0", "#B0B0B0")[k], edgecolor="0.25", lw=0.4,
                  label=lab)
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels([_t(d, DEF_ZH[d]) for d in defects], rotation=14)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel(_t("route-table fidelity", "路由表保真度"))
    ax[1].set_title(_t("(b) fidelity on held-out traces", "(b) 留出轨迹保真度"))
    ax[1].legend(fontsize=5.8, loc="lower left", framealpha=0.94, edgecolor="0.75")

    # (c) calibration time vs number of edges
    for d in defects:
        s = df[df["defect"] == d]
        ax[2].scatter(s["cal_time"], s["fid_cal"], s=10, color=DEF_COLOR[d],
                      edgecolor="none", alpha=0.85, label=_t(d, DEF_ZH[d]))
    ax[2].set_xlabel(_t("calibration time (s)", "校准耗时（s）"))
    ax[2].set_ylabel(_t("fidelity", "保真度"))
    ax[2].set_ylim(0, 1.05)
    ax[2].set_title(_t("(c) cost vs. fidelity", "(c) 耗时与保真度"))
    ax[2].legend(fontsize=5.4, ncol=2, loc="lower left", framealpha=0.94,
                 edgecolor="0.75", handlelength=1.0, columnspacing=0.7,
                 borderpad=0.3, labelspacing=0.22)
    _save(fig, os.path.join(_fdir(res), "fig_calibration.pdf"))


# --------------------------------------------------------------------------- #
# Fig. 3  elicitation benchmark
# --------------------------------------------------------------------------- #
def fig_elicitation(res: str):
    df = _tab(res, "e2_protocol_instances")
    methods = ["random", "greedy", "ppo-L", "ppo-P", "ppo-S", "ppo-all", "fuzz"]
    defects = ["timer", "zeroadv", "nosplit", "metric"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.55))
    fig.subplots_adjust(wspace=0.34)

    # (a) verified single-trigger success by method; topology-cluster
    #     bootstrap 95% CI (identical to Table V and the text)
    g = df.groupby("method")["single_verified"].mean().reindex(methods)
    ci_tab = _tab(res, "e2_protocol_summary").set_index("method")
    ci = []
    for m in methods:
        lo, hi = (float(x) for x in ci_tab.loc[m, "single_verified_ci"]
                  .strip("[]").split(","))
        mu = float(g.loc[m])
        ci.append((max(0.0, mu - lo), max(0.0, hi - mu)))
    err = np.array(ci).T
    x = np.arange(len(methods))
    ax[0].bar(x, g.values, yerr=err, width=0.62, capsize=2.0,
              color=[METH_COLOR[m] for m in methods], edgecolor="0.25", lw=0.5,
              error_kw=dict(lw=0.7))
    for i, v in enumerate(g.values):
        ax[0].text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=6.2)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([_t(m, METH_ZH[m]) for m in methods], rotation=24)
    ax[0].set_ylim(0, 1.12)
    ax[0].set_ylabel(_t("verified elicitation", "已验证激发成功率"))
    ax[0].set_title(_t("(a) all instances, cluster 95% CI", "(a) 全部实例，cluster 95% 置信区间"))

    # (b) verified success by fault for four representative methods
    methods_b = ["random", "greedy", "ppo-all", "fuzz"]
    w = 0.19
    for k, m in enumerate(methods_b):
        vals = [df.loc[(df["method"] == m) & (df["defect"] == d),
                       "single_verified"].mean() for d in defects]
        ax[1].bar(np.arange(4) + (k - 1.5) * w, vals, width=w,
                  color=METH_COLOR[m], edgecolor="0.25", lw=0.4,
                  label=_t(m, METH_ZH[m]))
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels([_t(d, DEF_ZH[d]) for d in defects], rotation=14)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel(_t("verified elicitation", "已验证激发成功率"))
    ax[1].set_title(_t("(b) by fault class", "(b) 按故障类"))
    ax[1].legend(fontsize=5.6, ncol=2, loc="lower left", framealpha=0.94,
                 edgecolor="0.75", handlelength=1.0, columnspacing=0.7,
                 borderpad=0.3, labelspacing=0.22)
    _save(fig, os.path.join(_fdir(res), "fig_elicitation.pdf"))


# --------------------------------------------------------------------------- #
# Fig. 4  transfer and minimal triggers
# --------------------------------------------------------------------------- #
def fig_trigger(res: str):
    tr = _tab(res, "e3_transfer")
    tr["twin_success"] = _bool(tr["twin_success"])
    tr["true_success"] = _bool(tr["true_success"])
    # transfer is conditional on the trigger reproducing on the frozen
    # evaluation seed; the four non-reproducible sequences are reported in
    # the text rather than counted as failed transfers.
    tr = tr[tr["twin_success"]]
    mn = _tab(res, "e4_minimal")
    mn["still_success"] = _bool(mn["still_success"])
    defects = ["timer", "zeroadv", "nosplit", "metric"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55))
    fig.subplots_adjust(wspace=0.40)

    # (a) twin-to-reality transfer by method
    for k, m in enumerate(["ppo", "fuzz"]):
        vals = []
        for d in defects:
            s = tr[(tr["defect"] == d) & (tr["method"] == m)]
            vals.append(s["true_success"].mean() if len(s) else np.nan)
        ax[0].bar(np.arange(4) + (k - 0.5) * 0.36, vals, width=0.33,
                  color=("#4C72B0", "#DD8452")[k], edgecolor="0.25", lw=0.4,
                  label=_t(m, {"ppo": "PPO", "fuzz": "模糊测试"}[m]))
    ax[0].set_xticks(np.arange(4))
    ax[0].set_xticklabels([_t(d, DEF_ZH[d]) for d in defects], rotation=14)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel(_t("transfer to hidden implementation", "向隐藏实现的迁移率"))
    ax[0].set_title(_t("(a) replay on the hidden implementation", "(a) 在隐藏实现上重放"))
    ax[0].legend(fontsize=5.8, loc="lower left", framealpha=0.94, edgecolor="0.75")

    # (b) original vs minimised length by defect
    w = 0.34
    for k, (col, lab) in enumerate((("len_orig", _t("before minimisation", "最小化前")),
                                    ("len_min", _t("1-minimal", "1-极小")))):
        vals = [mn.loc[mn["defect"] == d, col].mean() for d in defects]
        ax[1].bar(np.arange(4) + (k - 0.5) * w, vals, width=w,
                  color=("#9AA7BC", "#C44E52")[k], edgecolor="0.25", lw=0.4,
                  label=lab)
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels([_t(d, DEF_ZH[d]) for d in defects], rotation=14)
    ax[1].set_ylabel(_t("trigger length (actions)", "触发序列长度（动作）"))
    ax[1].set_title(_t("(b) ablation to 1-minimal", "(b) 消融至 1-极小"))
    ax[1].legend(fontsize=5.8, loc="upper left", framealpha=0.94, edgecolor="0.75")

    # (c) distribution of minimal lengths
    vc = mn["len_min"].value_counts().sort_index()
    ax[2].bar(vc.index, vc.values, width=0.62, color="#55A868",
              edgecolor="0.25", lw=0.5)
    ax[2].set_xlabel(_t("minimal length", "最小长度"))
    ax[2].set_ylabel(_t("triggers", "触发序列数"))
    ax[2].set_title(_t("(c) length of minimal triggers", "(c) 最小触发长度分布"))
    _save(fig, os.path.join(_fdir(res), "fig_trigger.pdf"))


# --------------------------------------------------------------------------- #
# Fig. 5  coverage curves
# --------------------------------------------------------------------------- #
def fig_coverage(res: str):
    df = _tab(res, "e5_coverage")
    defects = [d for d in ("zeroadv", "metric") if d in set(df["defect"])]
    if not defects:
        return
    fig, axes = plt.subplots(1, len(defects), figsize=(7.2, 2.5))
    if len(defects) == 1:
        axes = [axes]
    fig.subplots_adjust(wspace=0.34)
    for ax, d in zip(axes, defects):
        sub = df[df["defect"] == d].copy()
        # The fuzzer logs one point per 240-step window, sometimes several
        # inside the same sequence; snap points to their window and keep the
        # last (largest) value per run so averaging across topologies does
        # not create artificial dips.
        sub["step_bin"] = np.clip((sub["steps"] / 240).round().astype(int) * 240,
                                  240, 2880)
        sub = sub.groupby(["method", "topo", "step_bin"], as_index=False)["cov"].max()
        g = sub.groupby(["method", "step_bin"])["cov"].agg(["mean", "sem"]).reset_index()
        g = g.rename(columns={"step_bin": "steps"})
        for m, col in (("random", "#8C8C8C"), ("fuzz", "#C44E52")):
            s = g[g["method"] == m].sort_values("steps")
            ax.plot(s["steps"], s["mean"], color=col, lw=1.1,
                    marker="o" if m == "fuzz" else "s", ms=2.6,
                    label=_t({"random": "random search", "fuzz": "coverage-guided fuzzer"}[m],
                             {"random": "随机搜索", "fuzz": "覆盖引导模糊测试"}[m]))
            ax.fill_between(s["steps"], s["mean"] - 1.96 * s["sem"],
                            s["mean"] + 1.96 * s["sem"], color=col, alpha=0.15, lw=0)
        ax.set_xlabel(_t("environment steps", "环境步数"))
        ax.set_ylabel(_t("covered bins", "累计覆盖桶"))
        ax.set_title("(" + ("a" if d == defects[0] else "b") + ") "
                     + _t(DEF_ZH_EN[d], DEF_ZH[d]))
        ax.legend(fontsize=5.8, loc="upper left", framealpha=0.94, edgecolor="0.75")
    _save(fig, os.path.join(_fdir(res), "fig_coverage.pdf"))


DEF_ZH_EN = {"timer": "timer", "zeroadv": "zero-cost advertisement",
             "nosplit": "no split horizon", "metric": "loss-blind metric"}


# --------------------------------------------------------------------------- #
# Fig. 6  attribution and calibration ablation
# --------------------------------------------------------------------------- #
def fig_attribution(res: str):
    df = _tab(res, "e6_attribution")
    df["correct"] = _bool(df["correct"])
    ab = _tab(res, "e7_ablation")
    defects = ["timer", "zeroadv", "nosplit", "metric"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.55))
    fig.subplots_adjust(wspace=0.34)

    # (a) attribution accuracy by method
    methods = ["counterfactual", "direct", "symptom", "nominal"]
    w = 0.20
    colors = ("#4C72B0", "#55A868", "#DD8452", "#9AA7BC")
    for k, m in enumerate(methods):
        vals = [df.loc[(df["method"] == m) & (df["defect"] == d), "correct"].mean()
                if len(df[(df["method"] == m) & (df["defect"] == d)]) else np.nan
                for d in defects]
        ax[0].bar(np.arange(4) + (k - 1.5) * w, vals, width=w * 0.9,
                  color=colors[k],
                  edgecolor="0.25", lw=0.4, label=_t(m, ATT_ZH[m]))
    ax[0].set_xticks(np.arange(4))
    ax[0].set_xticklabels([_t(d, DEF_ZH[d]) for d in defects], rotation=14)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel(_t("top-1 attribution accuracy", "归因 top-1 准确率"))
    ax[0].set_title(_t("(a) counterfactual vs. baselines", "(a) 反事实与基线对比"))
    ax[0].legend(fontsize=5.8, loc="lower left", framealpha=0.94, edgecolor="0.75")

    # (b) calibration ablation on zeroadv and metric
    variants = ["oracle", "calibrated", "obs30", "motion20", "sparse"]
    sub = ab[ab["defect"].isin(["zeroadv", "metric"])]
    w = 0.17
    for k, v in enumerate(variants):
        vals = [sub.loc[(sub["variant"] == v) & (sub["defect"] == d), "success"].mean()
                if len(sub[(sub["variant"] == v) & (sub["defect"] == d)]) else np.nan
                for d in ["zeroadv", "metric"]]
        ax[1].bar(np.arange(2) + (k - 2) * w, vals, width=w * 0.92,
                  color=("#4C72B0", "#55A868", "#DD8452", "#8172B3", "#937860")[k],
                  edgecolor="0.25", lw=0.4, label=_t(v, VAR_ZH[v]))
    ax[1].set_xticks(np.arange(2))
    ax[1].set_xticklabels([_t(d, DEF_ZH[d]) for d in ["zeroadv", "metric"]])
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel(_t("PPO success", "PPO 成功率"))
    ax[1].set_title(_t("(b) calibration ablation", "(b) 校准消融"))
    ax[1].legend(fontsize=5.8, loc="lower left", framealpha=0.94, edgecolor="0.75")
    _save(fig, os.path.join(_fdir(res), "fig_attribution.pdf"))


# --------------------------------------------------------------------------- #
# Fig. 7  cost and cross-defect transfer
# --------------------------------------------------------------------------- #
def fig_cost(res: str):
    df = _tab(res, "e2_protocol_instances")
    cal = _tab(res, "e1_calibration")
    xs = _tab(res, "e9_crossdefect")
    defects = ["timer", "zeroadv", "nosplit", "metric"]
    methods = ["random", "greedy", "ppo-L", "ppo-P", "ppo-S", "ppo-all", "fuzz"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.75))
    fig.subplots_adjust(wspace=0.40)

    # (a) wall-clock cost by method: same source and ordering as Table XI
    g = df.groupby("method")["time"].agg(["mean", "sem"]).reindex(methods)
    names = [_t(m, METH_ZH[m]) for m in methods] + [_t("calibration", "校准")]
    colors = [METH_COLOR[m] for m in methods] + ["#8C8C8C"]
    vals = list(g["mean"]) + [cal["cal_time"].mean()]
    errs = list(1.96 * g["sem"]) + [1.96 * cal["cal_time"].sem()]
    x = np.arange(len(names))
    ax[0].bar(x, vals, yerr=errs, width=0.62, capsize=2.0,
              color=colors, edgecolor="0.25", lw=0.5,
              error_kw=dict(lw=0.7))
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names, rotation=24)
    ax[0].set_ylabel(_t("training / search time (s)", "训练／搜索耗时（s）"))
    ax[0].set_title(_t("(a) per-instance cost, 95% CI", "(a) 单实例耗时，95% 置信区间"))

    # (b) cross-defect transfer matrix (mean over topologies)
    M = np.full((4, 4), np.nan)
    for i, da in enumerate(defects):
        for j, db in enumerate(defects):
            if da == db:
                continue
            s = xs[(xs["train_defect"] == da) & (xs["test_defect"] == db)]
            if len(s):
                M[i, j] = s["success"].mean()
    im = ax[1].imshow(M, cmap="cividis", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(4):
            if i == j:
                ax[1].text(j, i, "—", ha="center", va="center", fontsize=7, color="0.9")
            elif not np.isnan(M[i, j]):
                ax[1].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.6,
                           color=("black" if M[i, j] > 0.45 else "white"))
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels([_t(d, DEF_ZH[d]) for d in defects], rotation=14)
    ax[1].set_yticks(range(4))
    ax[1].set_yticklabels([_t(d, DEF_ZH[d]) for d in defects])
    ax[1].set_xlabel(_t("tested fault", "测试故障"))
    ax[1].set_ylabel(_t("trained fault", "训练故障"))
    ax[1].set_title(_t("(b) cross-fault policy transfer", "(b) 跨故障策略迁移"))
    ax[1].grid(False)
    cb = fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label(_t("success", "成功率"), fontsize=7)
    _save(fig, os.path.join(_fdir(res), "fig_cost.pdf"))


def make_figures(res: str) -> None:
    os.makedirs(os.path.join(res, "figures"), exist_ok=True)
    for f in (fig_framework, fig_calibration, fig_elicitation, fig_trigger,
              fig_coverage, fig_attribution, fig_cost):
        try:
            f(res)
        except FileNotFoundError as exc:
            print(f"skip {f.__name__}: {exc}")
        except Exception as exc:                      # pragma: no cover
            print(f"failed {f.__name__}: {exc}")


if __name__ == "__main__":
    import sys
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    res = os.path.abspath(res)
    for lang in ("en", "zh"):
        set_lang(lang)
        make_figures(res)
        print("rendered", lang)
