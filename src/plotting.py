"""Publication-quality figures for the protocol-inversion paper.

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

FAM_ZH = {"additive-linear": "加性线性", "log-affine": "对数仿射",
          "composite-utilisation": "复合利用率", "power-law": "幂律"}
FAM_COLOR = {"additive-linear": "#4C72B0", "log-affine": "#C44E52",
             "composite-utilisation": "#55A868", "power-law": "#8172B3"}
METH_ZH = {"hop-count": "跳数", "linear-additive": "线性加性", "gatv2": "GATv2",
           "ours": "本文"}
METH_COLOR = {"hop-count": "#8C8C8C", "linear-additive": "#DD8452",
              "gatv2": "#55A868", "ours": "#4C72B0"}
VAR_ZH = {"sp": "最短路径", "ecmp": "等价多路径", "lp_snr": "本地偏好",
          "hop": "跳数优先", "avoid": "策略禁边",
          "struct": "结构", "phys": "物理", "sem": "语义", "both": "结构+物理+语义",
          "pointwise-sr": "逐点符号回归"}
MECH_ZH = {"flood": "洪泛", "dv": "距离矢量", "limited": "受限范围"}
MODEL_ZH = {"inferred": "推断模型", "true-metric": "真实度量", "true-timers": "真实计时器",
            "oracle": "全知", "static": "静态路由表"}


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


def _save(fig, path):
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# E1  inversion benchmark
# --------------------------------------------------------------------------- #
def fig_benchmark(res: str):
    """(a) overall path accuracy per method; (b) accuracy on decision pairs by
    metric family; (c) metric-recovery error for the two parametric fits."""
    df = pd.read_csv(os.path.join(res, "tables", "e1_benchmark.csv"))
    df = df[df["acc"].notna()]
    methods = ["hop-count", "linear-additive", "gatv2", "ours"]
    fams = [f for f in FAM_ZH if f in set(df["family"])]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55))
    fig.subplots_adjust(wspace=0.42)

    # (a) overall accuracy
    g = df.groupby("method")["acc"].agg(["mean", "sem"]).reindex(methods)
    x = np.arange(len(methods))
    ax[0].bar(x, g["mean"], yerr=1.96 * g["sem"], width=0.6, capsize=2.2,
              color=[METH_COLOR[m] for m in methods], edgecolor="0.25", lw=0.5,
              error_kw=dict(lw=0.7))
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([_t(m, METH_ZH[m]) for m in methods], rotation=18)
    ax[0].set_ylim(0.0, 1.05)
    ax[0].set_ylabel(_t("path accuracy", "路径准确率"))
    ax[0].set_title(_t("(a) all origin-destination pairs", "(a) 全部起点-终点对"))

    # (b) decision-pair accuracy by family
    w = 0.19
    for k, m in enumerate(methods):
        sub = df[df["method"] == m]
        vals, errs = [], []
        for f in fams:
            v = sub.loc[sub["family"] == f, "acc_dec"]
            vals.append(v.mean())
            errs.append(1.96 * v.std(ddof=1) / np.sqrt(max(len(v), 1)))
        ax[1].bar(np.arange(len(fams)) + (k - 1.5) * w, vals, width=w,
                  yerr=errs, capsize=1.5, color=METH_COLOR[m],
                  edgecolor="0.25", lw=0.4, label=_t(m, METH_ZH[m]),
                  error_kw=dict(lw=0.6))
    ax[1].set_xticks(np.arange(len(fams)))
    ax[1].set_xticklabels([_t(f.split("-")[0], FAM_ZH[f]) for f in fams], rotation=18)
    ax[1].set_ylim(0.0, 1.05)
    ax[1].set_ylabel(_t("accuracy on decision pairs", "决策对准确率"))
    ax[1].set_title(_t("(b) pairs where the metric deviates\nfrom hop count",
                       "(b) 度量偏离跳数的决策对"))
    ax[1].legend(fontsize=5.8, ncol=2, loc="upper left", framealpha=0.94,
                 edgecolor="0.75", handlelength=1.2, columnspacing=0.8,
                 borderpad=0.3, labelspacing=0.25)

    # (c) metric error: ECDF over all instances
    for m, col in (("linear-additive", "#DD8452"), ("ours", "#4C72B0")):
        v = df.loc[df["method"] == m, "err"].dropna().to_numpy()
        v = np.sort(v)
        ax[2].step(v, np.arange(1, len(v) + 1) / len(v), where="post",
                   color=col, lw=1.1, label=_t(m, METH_ZH[m]))
    ax[2].set_xscale("log")
    ax[2].set_xlim(1e-3, 2.0)
    ax[2].set_ylim(0.0, 1.02)
    ax[2].set_xlabel(_t("relative metric error", "度量相对误差"))
    ax[2].set_ylabel(_t("ECDF", "累积分布"))
    ax[2].set_title(_t("(c) recovered metric vs. ground truth", "(c) 恢复度量与真值"))
    ax[2].legend(fontsize=6.2, loc="lower right", framealpha=0.94, edgecolor="0.75")
    _save(fig, os.path.join(_fdir(res), "fig_benchmark.pdf"))


# --------------------------------------------------------------------------- #
# E2  observation rate and reporting errors
# --------------------------------------------------------------------------- #
def fig_observability(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e2_identifiability.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.45))
    fig.subplots_adjust(wspace=0.42)

    # (a) accuracy vs observation rate (error-free)
    d0 = df[df["error"] == 0.0]
    for f in sorted(d0["family"].unique()):
        g = d0[d0["family"] == f].groupby("rate")[["acc_dec", "err"]].mean()
        ax[0].plot(g.index, g["acc_dec"], marker="o", ms=3.2, lw=1.0,
                   color=FAM_COLOR.get(f, "#333333"), label=_t(f, FAM_ZH[f]))
    ax[0].set_xlabel(_t("observation rate $\\rho$", "观测率 ρ"))
    ax[0].set_ylabel(_t("accuracy on decision pairs", "决策对准确率"))
    ax[0].set_ylim(0.0, 1.02)
    ax[0].set_title(_t("(a) accuracy vs. observation rate", "(a) 准确率随观测率变化"))
    ax[0].legend(fontsize=6.2, loc="lower right", framealpha=0.94, edgecolor="0.75")

    # (b) metric error vs observation rate
    for f in sorted(d0["family"].unique()):
        g = d0[d0["family"] == f].groupby("rate")[["acc_dec", "err"]].mean()
        ax[1].plot(g.index, g["err"], marker="s", ms=3.2, lw=1.0,
                   color=FAM_COLOR.get(f, "#333333"), label=_t(f, FAM_ZH[f]))
    ax[1].set_xlabel(_t("observation rate $\\rho$", "观测率 ρ"))
    ax[1].set_ylabel(_t("relative metric error", "度量相对误差"))
    ax[1].set_yscale("log")
    ax[1].set_title(_t("(b) metric error vs. observation rate", "(b) 度量误差随观测率变化"))
    ax[1].legend(fontsize=6.2, loc="upper right", framealpha=0.94, edgecolor="0.75")

    # (c) robustness to erroneous next-hop reports at rate 0.25
    d1 = df[df["rate"] == 0.25]
    for f in sorted(d1["family"].unique()):
        g = d1[d1["family"] == f].groupby("error")[["acc_dec", "err"]].mean()
        ax[2].plot(g.index, g["acc_dec"], marker="^", ms=3.4, lw=1.0,
                   color=FAM_COLOR.get(f, "#333333"), label=_t(f, FAM_ZH[f]))
    ax[2].set_xlabel(_t("report error rate $\\epsilon$", "错误上报率 ε"))
    ax[2].set_ylabel(_t("accuracy on decision pairs", "决策对准确率"))
    ax[2].set_ylim(0.0, 1.02)
    ax[2].set_title(_t("(c) erroneous reports ($\\rho=0.25$)", "(c) 错误上报的影响（ρ=0.25）"))
    ax[2].legend(fontsize=6.2, loc="lower left", framealpha=0.94, edgecolor="0.75")
    _save(fig, os.path.join(_fdir(res), "fig_observability.pdf"))


# --------------------------------------------------------------------------- #
# E3  multimodal constraints
# --------------------------------------------------------------------------- #
def fig_modality(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e3_multimodal.csv"))
    variants = ["struct", "phys", "sem", "both", "pointwise-sr"]
    variants = [v for v in variants if v in set(df["variant"])]
    rates = sorted(df["rate"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.55))
    fig.subplots_adjust(wspace=0.36)
    w = 0.8 / max(len(rates), 1)
    for k, r in enumerate(rates):
        sub = df[df["rate"] == r]
        for j, metric, axis, scale in ((0, "acc_dec", ax[0], 1.0), (1, "err", ax[1], 1.0)):
            vals, errs = [], []
            for v in variants:
                s = sub.loc[sub["variant"] == v, metric]
                vals.append(s.mean())
                errs.append(1.96 * s.std(ddof=1) / np.sqrt(max(len(s), 1)))
            xs = np.arange(len(variants)) + (k - (len(rates) - 1) / 2) * w
            axis.bar(xs, vals, width=w * 0.92, yerr=errs, capsize=1.5,
                     color=("#4C72B0" if k == 0 else "#DD8452"),
                     edgecolor="0.25", lw=0.4,
                     label=_t(f"observation rate {r}", f"观测率 {r}"),
                     error_kw=dict(lw=0.6))
            axis.set_xticks(np.arange(len(variants)))
            axis.set_xticklabels([_t(v, VAR_ZH.get(v, v)) for v in variants],
                                 rotation=20)
    ax[0].set_ylim(0.0, 1.05)
    ax[0].set_ylabel(_t("accuracy on decision pairs", "决策对准确率"))
    ax[0].set_title(_t("(a) routing consistency", "(a) 选路一致性"))
    ax[0].legend(fontsize=6.0, loc="upper left", framealpha=0.94, edgecolor="0.75")
    ax[1].set_ylabel(_t("relative metric error", "度量相对误差"))
    ax[1].set_title(_t("(b) metric error", "(b) 度量误差"))
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=6.0, loc="upper left", framealpha=0.94, edgecolor="0.75")
    _save(fig, os.path.join(_fdir(res), "fig_modality.pdf"))


# --------------------------------------------------------------------------- #
# E4  selection-strategy variants
# --------------------------------------------------------------------------- #
def fig_policy(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e4_policy.csv"))
    variants = ["sp", "ecmp", "lp_snr", "hop", "avoid"]
    variants = [v for v in variants if v in set(df["variant"])]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    fig.subplots_adjust(wspace=0.42)

    # (a) symbolic vs forest accuracy per variant
    w = 0.36
    for k, (col, colr, lab) in enumerate((("acc_sym", "#4C72B0",
                                           _t("ours (symbolic)", "本文（符号）")),
                                          ("acc_rf", "#DD8452",
                                           _t("random forest", "随机森林")))):
        vals, errs = [], []
        for v in variants:
            s = df.loc[df["variant"] == v, col]
            vals.append(s.mean())
            errs.append(1.96 * s.std(ddof=1) / np.sqrt(max(len(s), 1)))
        ax[0].bar(np.arange(len(variants)) + (k - 0.5) * w, vals, width=w * 0.92,
                  yerr=errs, capsize=1.5, color=colr, edgecolor="0.25", lw=0.4,
                  label=lab, error_kw=dict(lw=0.6))
    ax[0].set_xticks(np.arange(len(variants)))
    ax[0].set_xticklabels([_t(v, VAR_ZH[v]) for v in variants], rotation=18)
    ax[0].set_ylim(0.0, 1.05)
    ax[0].set_ylabel(_t("accuracy under the validity mask", "有效集下的准确率"))
    ax[0].set_title(_t("(a) policy-conformant accuracy", "(a) 符合策略的准确率"))
    ax[0].legend(fontsize=6.0, loc="lower left", framealpha=0.94, edgecolor="0.75")

    # (b) detection rate of non-metric selection
    det = df.groupby("variant")["detected"].mean().reindex(variants)
    ax[1].bar(np.arange(len(variants)), det.to_numpy(), width=0.6,
              color="#55A868", edgecolor="0.25", lw=0.5)
    ax[1].set_xticks(np.arange(len(variants)))
    ax[1].set_xticklabels([_t(v, VAR_ZH[v]) for v in variants], rotation=18)
    ax[1].set_ylim(0.0, 1.05)
    ax[1].set_ylabel(_t("detection rate", "检测率"))
    ax[1].set_title(_t("(b) non-metric selection detected", "(b) 非度量选路的检出"))

    # (c) exception learning precision/recall for the avoid variant
    sub = df[df["variant"] == "avoid"].dropna(subset=["exc_f1"])
    if len(sub):
        means = [sub["exc_precision"].mean(), sub["exc_recall"].mean(), sub["exc_f1"].mean()]
        stds = [1.96 * sub[c].std(ddof=1) / np.sqrt(len(sub))
                for c in ("exc_precision", "exc_recall", "exc_f1")]
        ax[2].bar(np.arange(3), means, yerr=stds, width=0.6, capsize=2.0,
                  color=["#4C72B0", "#DD8452", "#8172B3"], edgecolor="0.25", lw=0.5,
                  error_kw=dict(lw=0.7))
        ax[2].set_xticks(np.arange(3))
        ax[2].set_xticklabels([_t("precision", "精确率"), _t("recall", "召回率"), "F1"])
        ax[2].set_ylim(0.0, 1.05)
        ax[2].set_ylabel(_t("score", "得分"))
        ax[2].set_title(_t("(c) learned policy exceptions", "(c) 学到的策略例外"))
    else:
        ax[2].axis("off")
    _save(fig, os.path.join(_fdir(res), "fig_policy.pdf"))


# --------------------------------------------------------------------------- #
# E5  propagation mechanism and timers
# --------------------------------------------------------------------------- #
def fig_propagation(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e5_propagation.csv"))
    mechs = ["flood", "dv", "limited"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    fig.subplots_adjust(wspace=0.42)

    # (a) identification accuracy by mechanism, noise and observation fraction
    settings = sorted(df.groupby(["noise", "obs_frac"]).size().index)
    w = 0.8 / max(len(settings), 1)
    for k, (noise, frac) in enumerate(settings):
        sub = df[(df["noise"] == noise) & (df["obs_frac"] == frac)]
        vals = [sub.loc[sub["mechanism"] == m, "correct"].mean() for m in mechs]
        ax[0].bar(np.arange(len(mechs)) + (k - (len(settings) - 1) / 2) * w, vals,
                  width=w * 0.9, color=("#4C72B0", "#DD8452", "#55A868", "#8172B3")[k % 4],
                  edgecolor="0.25", lw=0.4,
                  label=_t(f"$\\sigma$={noise:g}, $f$={frac:g}", f"σ={noise:g}, f={frac:g}"))
    ax[0].set_xticks(np.arange(len(mechs)))
    ax[0].set_xticklabels([_t(m, MECH_ZH[m]) for m in mechs])
    ax[0].set_ylim(0.0, 1.05)
    ax[0].set_ylabel(_t("identification accuracy", "机制识别准确率"))
    ax[0].set_title(_t("(a) mechanism identification", "(a) 机制识别"))
    ax[0].legend(fontsize=5.4, ncol=2, loc="lower left", framealpha=0.94,
                 edgecolor="0.75", handlelength=1.0, columnspacing=0.7,
                 borderpad=0.28, labelspacing=0.22)

    # (b) delta estimation error (absolute) by mechanism and noise
    for k, noise in enumerate(sorted(df["noise"].unique())):
        sub = df[df["noise"] == noise]
        vals, errs = [], []
        for m in mechs:
            e = (sub.loc[sub["mechanism"] == m, "delta_hat"] -
                 sub.loc[sub["mechanism"] == m, "delta"]).abs().dropna()
            vals.append(e.mean())
            errs.append(1.96 * e.std(ddof=1) / np.sqrt(max(len(e), 1)))
        ax[1].bar(np.arange(len(mechs)) + (k - 0.5) * 0.36, vals, width=0.33,
                  yerr=errs, capsize=1.5, color=("#4C72B0", "#DD8452")[k],
                  edgecolor="0.25", lw=0.4,
                  label=_t(f"$\\sigma$={noise:g}", f"σ={noise:g}"), error_kw=dict(lw=0.6))
    ax[1].set_xticks(np.arange(len(mechs)))
    ax[1].set_xticklabels([_t(m, MECH_ZH[m]) for m in mechs])
    ax[1].set_ylabel(_t("mean |$\\hat{\\delta}-\\delta$|", "平均 |δ̂−δ|"))
    ax[1].set_title(_t("(b) per-hop delay error", "(b) 每跳时延误差"))
    ax[1].legend(fontsize=6.0, loc="upper left", framealpha=0.94, edgecolor="0.75")

    # (c) timer error for dv (update interval T) and limited (radius R)
    dv = df[(df["mechanism"] == "dv") & df["T_hat"].notna()].copy()
    dv["terr"] = (dv["T_hat"] - dv["T"]).abs() / dv["T"]
    if len(dv):
        for k, noise in enumerate(sorted(dv["noise"].unique())):
            e = dv.loc[dv["noise"] == noise, "terr"]
            ax[2].bar(k, e.mean(), yerr=1.96 * e.std(ddof=1) / np.sqrt(max(len(e), 1)),
                      width=0.5, capsize=2.0, color=("#4C72B0", "#DD8452")[k],
                      edgecolor="0.25", lw=0.4,
                      label=_t(f"$\\sigma$={noise:g}", f"σ={noise:g}"),
                      error_kw=dict(lw=0.7))
        ax[2].set_xticks(range(len(sorted(dv["noise"].unique()))))
        ax[2].set_xticklabels([_t(f"$\\sigma$={n:g}", f"σ={n:g}")
                               for n in sorted(dv["noise"].unique())])
        ax[2].set_ylabel(_t("relative error of $\\hat{T}$", "T̂ 相对误差"))
        ax[2].set_title(_t("(c) distance-vector update timer", "(c) 距离矢量更新周期"))
        ax[2].legend(fontsize=6.0, loc="upper left", framealpha=0.94, edgecolor="0.75")
    else:
        ax[2].axis("off")
    _save(fig, os.path.join(_fdir(res), "fig_propagation.pdf"))


# --------------------------------------------------------------------------- #
# E6  equivalent simulator
# --------------------------------------------------------------------------- #
def fig_simulator(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e6_simulator.csv"))
    models = ["inferred", "true-metric", "true-timers", "oracle", "static"]
    models = [m for m in models if m in set(df["model"])]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    fig.subplots_adjust(wspace=0.36)

    # (a) trajectory accuracy by model
    w = 0.8 / max(len(models), 1)
    for k, m in enumerate(models):
        sub = df[df["model"] == m]
        vals = [sub[c].mean() for c in ("acc_mean", "acc_min", "acc_end")]
        xs = np.arange(3) + (k - (len(models) - 1) / 2) * w
        ax[0].bar(xs, vals, width=w * 0.9,
                  color=plt.cm.viridis(0.15 + 0.7 * k / max(len(models) - 1, 1)),
                  edgecolor="0.25", lw=0.4, label=_t(m, MODEL_ZH[m]))
    ax[0].set_xticks(np.arange(3))
    ax[0].set_xticklabels([_t("mean", "均值"), _t("worst", "最差"),
                           _t("final", "末时刻")])
    ax[0].set_ylim(0.0, 1.05)
    ax[0].set_ylabel(_t("routing-table accuracy", "路由表准确率"))
    ax[0].set_title(_t("(a) snapshot accuracy over the event trace",
                       "(a) 事件轨迹上的快照准确率"))
    ax[0].legend(fontsize=5.8, loc="lower left", framealpha=0.94, edgecolor="0.75",
                 ncol=2, handlelength=1.1, columnspacing=0.8, borderpad=0.28,
                 labelspacing=0.22)

    # (b) accuracy by metric family, inferred vs oracle
    fams = [f for f in FAM_ZH if f in set(df["family"])]
    w = 0.36
    for k, m in enumerate(["inferred", "oracle"]):
        if m not in set(df["model"]):
            continue
        sub = df[df["model"] == m]
        vals, errs = [], []
        for f in fams:
            s = sub.loc[sub["family"] == f, "acc_mean"]
            vals.append(s.mean())
            errs.append(1.96 * s.std(ddof=1) / np.sqrt(max(len(s), 1)))
        ax[1].bar(np.arange(len(fams)) + (k - 0.5) * w, vals, width=w * 0.92,
                  yerr=errs, capsize=1.5, color=("#4C72B0", "#55A868")[k],
                  edgecolor="0.25", lw=0.4, label=_t(m, MODEL_ZH[m]),
                  error_kw=dict(lw=0.6))
    ax[1].set_xticks(np.arange(len(fams)))
    ax[1].set_xticklabels([_t(f.split("-")[0], FAM_ZH[f]) for f in fams], rotation=18)
    ax[1].set_ylim(0.0, 1.05)
    ax[1].set_ylabel(_t("mean snapshot accuracy", "平均快照准确率"))
    ax[1].set_title(_t("(b) end-to-end error propagation by family",
                       "(b) 按度量族的端到端误差传播"))
    ax[1].legend(fontsize=6.0, loc="lower left", framealpha=0.94, edgecolor="0.75")
    _save(fig, os.path.join(_fdir(res), "fig_simulator.pdf"))


# --------------------------------------------------------------------------- #
# scalability / cost
# --------------------------------------------------------------------------- #
def fig_cost(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e1_benchmark.csv"))
    df = df[df["method"] == "ours"].copy()
    if not len(df):
        return
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.45))
    fig.subplots_adjust(wspace=0.36)
    for f in sorted(df["family"].unique()):
        sub = df[df["family"] == f].groupby("n")[["time", "size"]].median()
        ax[0].plot(sub.index, sub["time"], marker="o", ms=3.0, lw=1.0,
                   color=FAM_COLOR.get(f, "#333333"), label=_t(f, FAM_ZH[f]))
        ax[1].plot(sub.index, sub["size"], marker="s", ms=3.0, lw=1.0,
                   color=FAM_COLOR.get(f, "#333333"), label=_t(f, FAM_ZH[f]))
    ax[0].set_xlabel(_t("number of nodes $n$", "节点数 n"))
    ax[0].set_ylabel(_t("inversion time (s)", "反演耗时（s）"))
    ax[0].set_title(_t("(a) wall-clock cost", "(a) 运行时间"))
    ax[0].legend(fontsize=6.0, loc="upper left", framealpha=0.94, edgecolor="0.75")
    ax[1].set_xlabel(_t("number of nodes $n$", "节点数 n"))
    ax[1].set_ylabel(_t("nodes in selected expression", "所选表达式的节点数"))
    ax[1].set_title(_t("(b) parsimony of the selected expression",
                       "(b) 所选表达式的简洁度"))
    ax[1].legend(fontsize=6.0, loc="upper left", framealpha=0.94, edgecolor="0.75")
    _save(fig, os.path.join(_fdir(res), "fig_cost.pdf"))


def make_figures(res: str) -> None:
    os.makedirs(os.path.join(res, "figures"), exist_ok=True)
    for f in (fig_benchmark, fig_observability, fig_modality, fig_policy,
              fig_propagation, fig_simulator, fig_cost):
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
