"""Publication-style architecture diagram for Figure 1 (Section IV).

Standalone re-drawing of ``fig_framework``: layered phase panels, structured
sub-modules, explicit semantic line coding and section cross-references.
Nothing outside the figure is touched.  Run with the project venv::

    .venv/Scripts/python.exe paper3_twin_fuzzing/src/plot_fig1.py
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import matplotlib.patheffects as pe

plt.rcParams.update({
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "figure.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPERS = os.path.join(ROOT, "papers")

# --------------------------------------------------------------------------- #
# Palette: restrained academic tones, colour encodes entity role
# --------------------------------------------------------------------------- #
C = {
    "panel": "#F6F8FC",   "panel_ec": "#C9D6E8",
    "hidden_fc": "#FCECEB", "hidden_ec": "#B34C4C",
    "obs_fc": "#EAF1FA",    "obs_ec": "#3F6899",
    "twin_fc": "#EAF5EC",   "twin_ec": "#4A8B5C",
    "search_fc": "#F1EEF9", "search_ec": "#6C5B96",
    "anom_fc": "#FDF2E4",   "anom_ec": "#B8792B",
    "attr_fc": "#E9F5F6",   "attr_ec": "#2F7E8B",
    "logic": "#4C72B0", "phys": "#D9824B", "sem": "#55A868",
    "ink": "#1D2733", "muted": "#546170", "arrow": "#45505E",
    "band1": "#244A78", "band2": "#5B4A85", "band3": "#8A5A22",
}

ZH = {
    "cal_title": "行为校准", "cal_sub": "§IV-A",
    "hid_t": "隐藏实现（独立黑盒）", "hid_n": "与孪生不共享决策代码",
    "hid_o": "观测路由表（比例 ρ）", "hid_o2": "链路质量、日志",
    "probe_t": "探测序列", "probe_1": "与故障无关的通用激励",
    "probe_2": "每候选执行一轮 $5m+2n$ 动作", "probe_3": "在相同拓扑与随机种子上回放",
    "lib_t": "机制假设库 $\\Theta$（24 个候选）",
    "lib_1": "水平分割 · 抑制计时器 ∈ {1,2,8}", "lib_2": "零代价通告 · 丢包权重 $w_2$",
    "lib_3": "观测项一致率评分；平局取默认配置（Occam）",
    "twin_t": "校准孪生", "twin_n": "+ 默认配置修复副本",
    "twin_e": "独立引擎 ⇒ 逐位一致率 $\\varepsilon>0$",
    "s1": "校准", "s2": "跨源搜索与故障激发", "s3": "最小触发与隐藏重放验证",
    "s4": "反事实归因",
    "act_t": "跨源动作空间 $\\mathcal{A}$", "act_n": "$5m+2n = 3m + 2m + 2n$",
    "act_l": "逻辑 $3m$", "act_l2": "down · up · tamper",
    "act_p": "物理 $2m$", "act_p2": "jam · unjam",
    "act_s": "语义 $2n$", "act_s2": "reset · reload",
    "act_f": "动作 = (源, 原语, 索引)",
    "str_t": "搜索策略（预算 2,880 步）",
    "ppo_t": "PPO 智能体", "ppo_1": "64×64 tanh 策略/价值网络", "ppo_2": "5 个训练种子 · 熵正则",
    "fuz_t": "覆盖引导模糊测试", "fuz_1": "覆盖桶 · 序列变异 · 语料库",
    "fuz_2": "基线：随机搜索 · 贪心",
    "env_t": "孪生环境 $\\mathcal{E}(\\hat{\\mathcal{T}})$",
    "env_1": "状态：链路 / 节点 / 全局向量", "env_2": "每动作 2 轮路由；回合 $\\leq 8$",
    "env_3": "奖励：故障特异异常出现为 $1$", "env_4": "否则 $0.1(S_{\\mathrm{twin}}-S_{\\mathrm{repair}})-0.02$",
    "anom_t": "故障特异异常", "anom_1": "在校准孪生 $\\hat{\\mathcal{T}}$ 上出现",
    "anom_2": "在修复副本上消失", "anom_3": "（同时排除普遍性破坏）",
    "min_t": "最小触发约简", "min_1": "贪心删除（delta debugging）",
    "min_2": "同种子在孪生上重放", "min_3": "1-极小序列 + 原语模式",
    "ver_t": "隐藏实现重放验证", "ver_1": "最短候选触发序列 → $\\mathcal{T}^\\star$",
    "ver_2": "两个独立引擎出现同一故障特异异常", "ver_3": "⇒ 已验证激发（verified elicitation）",
    "att_t": "反事实修复 → 故障类别",
    "att_1": "对校准孪生逐类把机制 $c$ 恢复默认值并重放",
    "att_2": "Timer $h{=}1$ · Zeroadv 关闭 · Nosplit 开启 · Metric $w_2{=}1.5$",
    "att_3": "消除异常者为该故障类；并列时取异常分数降幅最大者",
    "att_4": "输出：故障类 + 扰动→机制→症状传播链",
    "leg1": "主数据流", "leg2": "在独立隐藏实现上重放 / 验证",
    "leg3": "校准孪生 → 搜索环境",
    "replay": "重放最小触发序列",
    "twin_arrow": "校准孪生 + 修复副本",
    "succ": "成功序列",
}


def _t(en: str, zh: str, lang: str) -> str:
    return zh if lang == "zh" else en


def draw(lang: str = "en", out_dir: str | None = None) -> tuple[str, str]:
    if lang == "zh":
        plt.rcParams["font.family"] = ["Microsoft YaHei", "Times New Roman"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = "Times New Roman"
        plt.rcParams["axes.unicode_minus"] = True

    fig, ax = plt.subplots(figsize=(7.4, 4.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 57.2)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, fc="#FFFFFF", ec="#9AA8B8", lw=0.8, rad=0.9, z=3):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0,rounding_size={rad}",
                           fc=fc, ec=ec, lw=lw, zorder=z)
        ax.add_patch(p)
        return p

    def txt(x, y, s, size=6.6, color=None, bold=False, italic=False,
            ha="center", va="center", rotation=0, bbox=None, halo=False, z=6):
        if lang == "zh":
            size *= 0.92
            if isinstance(s, str):
                s = s.replace("⇒", r"$\Rightarrow$")
        t = ax.text(x, y, s, ha=ha, va=va, fontsize=size, rotation=rotation,
                    rotation_mode="anchor",
                    color=color or C["ink"],
                    fontweight="bold" if bold else "normal",
                    fontstyle="italic" if italic else "normal",
                    linespacing=1.3, bbox=bbox, zorder=z)
        if halo:
            t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
        return t

    def arrow(x1, y1, x2, y2, ls="-", lw=1.0, color=None, ms=8, rad=0.0, z=5):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=ms, lw=lw,
                                     color=color or C["arrow"],
                                     linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=0, shrinkB=0, zorder=z))

    def polyline(pts, ls="-", lw=1.0, color=None, ms=8, z=5, arrow_end=True):
        if arrow_end:
            arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1],
                  ls=ls, lw=lw, color=color, ms=ms, z=z)
            seg = pts[:-1]
        else:
            seg = pts
        for (x1, y1), (x2, y2) in zip(seg[:-1], seg[1:]):
            ax.plot([x1, x2], [y1, y2], color=color or C["arrow"],
                    lw=lw, ls=ls, solid_capstyle="round", zorder=z)

    def phase_band(y, h, num, title, sub, accent):
        box(1.0, y, 98.0, h, fc=C["panel"], ec=C["panel_ec"], lw=0.7, rad=1.1, z=1)
        # header strip
        ax.add_patch(Rectangle((1.0, y + h - 3.3), 98.0, 3.3,
                               fc="#EAF0F8", ec="none", zorder=2))
        ax.plot([1.0, 99.0], [y + h - 3.3, y + h - 3.3],
                color=C["panel_ec"], lw=0.5, zorder=2)
        ax.add_patch(Circle((3.3, y + h - 1.65), 1.18, fc=accent, ec="none", zorder=4))
        txt(3.3, y + h - 1.62, str(num), size=6.8, color="white", bold=True, z=5)
        txt(5.3, y + h - 1.65, title, size=7.5, color=accent, bold=True,
            ha="left", halo=True, z=7)
        if sub:
            txt(97.2, y + h - 1.65, sub, size=6.3, color=C["muted"],
                ha="right", halo=True, z=7)

    def module(x, y, w, h, title, fc, ec, title_size=7.0, title_y=None,
               left=False, z=3):
        box(x, y, w, h, fc=fc, ec=ec, lw=0.95, rad=0.9, z=z)
        ax.add_patch(Rectangle((x + 0.35, y + h - 2.5), w - 0.7, 2.3,
                               fc=ec, ec="none", alpha=0.13, zorder=z + 0.1))
        txt(x + (1.2 if left else w / 2),
            title_y if title_y is not None else y + h - 1.35,
            title, size=title_size, color=ec, bold=True,
            ha="left" if left else "center", z=6)

    # ======================================================================= #
    # PHASE 1 — BEHAVIOURAL CALIBRATION  (§IV-A)
    # ======================================================================= #
    phase_band(39.8, 16.4, 1,
               _t("BEHAVIOURAL CALIBRATION", "行为校准", lang),
               _t("§IV-A", "§IV-A", lang), C["band1"])

    # M1 hidden implementation
    module(3.0, 41.0, 19.5, 10.6,
           _t("Hidden implementation", "隐藏实现（独立黑盒）", lang),
           C["hidden_fc"], C["hidden_ec"], title_size=6.9)
    txt(12.75, 47.9, r"$\mathcal{T}^\star=(G,\theta^\star)$", size=9.0, z=6)
    txt(12.75, 45.5, _t("separately written black box", "与孪生不共享决策代码", lang),
        size=6.0, color=C["muted"], italic=(lang == "en"), z=6)
    txt(12.75, 43.7, _t("observed route tables ($\\rho$)", "观测路由表（比例 ρ）", lang),
        size=6.0, z=6)
    txt(12.75, 42.0, _t("link quality, logs", "链路质量、日志", lang),
        size=6.0, color=C["muted"], z=6)

    # M2 probe campaign
    module(26.0, 41.0, 19.5, 10.6,
           _t("Probe campaign", "探测序列", lang),
           C["obs_fc"], C["obs_ec"], title_size=6.9)
    txt(35.75, 47.7, _t("fault-agnostic generic stimuli", "与故障无关的通用激励", lang),
        size=6.3, z=6)
    txt(35.75, 45.4, _t("one pass of $5m+2n$ actions", "每候选 $5m+2n$ 动作", lang),
        size=6.3, z=6)
    txt(35.75, 43.0, _t("same campaign & seed", "在相同拓扑与随机种子上回放", lang),
        size=6.0, color=C["muted"], z=6)

    # M3 hypothesis library
    module(49.0, 41.0, 22.0, 10.6,
           _t("Hypothesis library  $\\Theta$  (24)", "机制假设库 $\\Theta$（24 个候选）", lang),
           C["obs_fc"], C["obs_ec"], title_size=6.9)
    txt(60.0, 47.8, _t("split horizon · hold-down $\\in\\{1,2,8\\}$",
                       "水平分割 · 抑制计时器 ∈ {1,2,8}", lang), size=6.0, z=6)
    txt(60.0, 45.7, _t("zero-cost adv. · loss weight $w_2$",
                       "零代价通告 · 丢包权重 $w_2$", lang), size=6.0, z=6)
    txt(60.0, 43.1, _t("agreement score; Occam tie-break",
                       "一致率评分；平局取默认（Occam）", lang),
        size=6.1, color=C["muted"], z=6)

    # M4 calibrated twin
    module(74.5, 41.0, 22.5, 10.6,
           _t("Calibrated twin", "校准孪生", lang),
           C["twin_fc"], C["twin_ec"], title_size=6.9)
    txt(85.75, 47.9, r"$\hat{\mathcal{T}}=(G,\hat{\theta})$", size=9.0, z=6)
    txt(85.75, 45.5,
        _t("+ repaired default copy", "+ 默认配置修复副本", lang),
        size=6.2, z=6)
    txt(85.75, 43.0,
        _t("independent engine $\\Rightarrow\\ \\varepsilon>0$",
           "独立引擎 $\\Rightarrow\\ \\varepsilon>0$", lang),
        size=6.1, color=C["muted"], z=6)

    # arrows inside phase 1
    arrow(22.7, 46.2, 25.8, 46.2, lw=1.05)
    arrow(45.7, 46.2, 48.8, 46.2, lw=1.05)
    arrow(71.2, 46.2, 74.3, 46.2, lw=1.05)
    txt(24.25, 47.9, r"$\rho$", size=6.8, color=C["muted"],
        bbox=None, z=6)

    # ======================================================================= #
    # PHASE 2 — CROSS-SOURCE SEARCH & ELICITATION  (§IV-B–D)
    # ======================================================================= #
    phase_band(19.0, 18.8, 2,
               _t("CROSS-SOURCE SEARCH & ELICITATION", "跨源搜索与故障激发", lang),
               _t("§IV-B–D  ·  2,880 steps / run", "§IV-B–D  ·  每次 2,880 步", lang),
               C["band2"])

    # N1 action space with 3 colour-coded sub-bars
    module(3.0, 20.5, 22.0, 12.4,
           _t("Cross-source action space  $\\mathcal{A}$", "跨源动作空间 $\\mathcal{A}$", lang),
           C["search_fc"], C["search_ec"], title_size=6.7)
    txt(14.0, 30.0, r"$5m+2n=3m+2m+2n$", size=7.0, z=6)
    for yy, col, lab, items in (
        (26.7, C["logic"], _t("Logical $3m$", "逻辑 $3m$", lang), "down · up · tamper"),
        (24.0, C["phys"], _t("Physical $2m$", "物理 $2m$", lang), "jam · unjam"),
        (21.3, C["sem"], _t("Semantic $2n$", "语义 $2n$", lang), "reset · reload"),
    ):
        box(4.0, yy - 1.05, 20.0, 2.1, fc="white", ec=col, lw=0.6, rad=0.45, z=4)
        ax.add_patch(Rectangle((4.0, yy - 1.05), 6.8, 2.1, fc=col, ec="none", zorder=5))
        txt(7.4, yy, lab, size=5.2, color="white", bold=True, z=6)
        txt(17.5, yy, items, size=5.7, z=6)

    # N2 search strategies
    module(28.0, 20.5, 22.0, 12.4,
           _t("Search strategies", "搜索策略", lang),
           C["search_fc"], C["search_ec"], title_size=6.9)
    box(29.0, 27.7, 20.0, 3.4, fc="white", ec="#8A7BB5", lw=0.65, rad=0.5, z=4)
    txt(39.0, 29.9, _t("PPO agent", "PPO 智能体", lang),
        size=6.6, color=C["search_ec"], bold=True, z=6)
    txt(39.0, 28.4, _t("64×64 tanh · 5 training seeds", "64×64 tanh · 5 个训练种子", lang),
        size=5.9, z=6)
    box(29.0, 21.5, 20.0, 5.3, fc="white", ec="#8A7BB5", lw=0.65, rad=0.5, z=4)
    txt(39.0, 25.5, _t("Coverage-guided fuzzer", "覆盖引导模糊测试", lang),
        size=6.6, color=C["search_ec"], bold=True, z=6)
    txt(39.0, 23.8, _t("coverage bins · mutation · corpus",
                       "覆盖桶 · 变异 · 语料库", lang), size=5.9, z=6)
    txt(39.0, 22.3, _t("baselines: random · greedy",
                       "基线：随机搜索 · 贪心", lang), size=5.8, color=C["muted"], z=6)

    # N3 twin environment
    module(53.5, 20.5, 22.5, 12.4,
           _t("Twin environment  $\\mathcal{E}(\\hat{\\mathcal{T}})$", "孪生环境 $\\mathcal{E}(\\hat{\\mathcal{T}})$", lang),
           C["twin_fc"], C["twin_ec"], title_size=6.7)
    txt(64.75, 29.9, _t("state: link / node / global vector",
                        "状态：链路 / 节点 / 全局", lang), size=6.0, z=6)
    txt(64.75, 28.0, _t("2 routing rounds/step; episode $\\leq 8$",
                        "每动作 2 轮路由；回合 $\\leq 8$", lang), size=6.0, z=6)
    ax.plot([55.0, 74.5], [26.7, 26.7], color=C["twin_ec"], lw=0.45, alpha=0.45, zorder=4)
    txt(64.75, 25.0, _t("$r=1$ on fault-specific anomaly",
                        "奖励：故障特异异常为 $1$", lang), size=6.0, z=6)
    txt(64.75, 22.5,
        r"else $0.1(S_{\mathrm{twin}}-S_{\mathrm{repair}})-0.02$"
        if lang == "en" else r"否则 $0.1(S_{\mathrm{twin}}-S_{\mathrm{repair}})-0.02$",
        size=6.2, z=6)

    # N4 fault-specific anomaly
    module(79.5, 20.5, 17.5, 12.4,
           _t("Fault-specific anomaly", "故障特异异常", lang),
           C["anom_fc"], C["anom_ec"], title_size=6.7)
    txt(88.25, 29.6, _t("present on $\\hat{\\mathcal{T}}$", "在校准孪生 $\\hat{\\mathcal{T}}$ 上出现", lang),
        size=6.3, z=6)
    txt(88.25, 27.2, _t("absent on repaired copy", "在修复副本上消失", lang),
        size=6.3, z=6)
    txt(88.25, 24.2,
        _t("excludes generic disruption", "（同时排除普遍性破坏）", lang),
        size=5.9, color=C["muted"], italic=(lang == "en"), z=6)

    # arrows inside phase 2
    arrow(25.2, 26.5, 27.8, 26.5, lw=1.05)
    arrow(50.2, 26.5, 53.3, 26.5, lw=1.05)
    arrow(76.2, 26.5, 79.3, 26.5, lw=1.05)

    # calibrated twin feeds the search environment (curved link through free header area)
    arrow(82.0, 40.8, 65.5, 33.2, lw=1.05, ms=9, rad=-0.12, color=C["twin_ec"])
    txt(76.5, 38.1, _t("twin + repaired copy", "校准孪生 + 修复副本", lang),
        size=6.1, color=C["twin_ec"], bold=True, halo=True, z=6)

    # ======================================================================= #
    # PHASE 3 & 4 — MINIMISATION, VERIFICATION, ATTRIBUTION  (§IV-E–F)
    # ======================================================================= #
    phase_band(2.2, 14.8, 3,
               _t("MINIMAL TRIGGER & VERIFICATION", "最小触发与隐藏重放验证", lang),
               "", C["band3"])
    txt(57.2, 15.35, "§IV-E", size=6.3, color=C["muted"], ha="right", halo=True, z=7)
    # second phase header badge inside the same band
    ax.add_patch(Circle((62.0, 15.35), 1.18, fc=C["attr_ec"], ec="none", zorder=4))
    txt(62.0, 15.38, "4", size=6.8, color="white", bold=True, z=5)
    txt(64.0, 15.35, _t("COUNTERFACTUAL ATTRIBUTION", "反事实归因", lang),
        size=6.9, color=C["attr_ec"], bold=True, ha="left", halo=True, z=7)
    txt(98.0, 15.35, "§IV-F", size=6.3, color=C["muted"], ha="right", halo=True, z=7)
    ax.plot([58.5, 58.5], [13.7, 17.0], color=C["panel_ec"], lw=0.7, ls="-", zorder=2)

    # P1 minimal trigger extraction
    module(3.0, 3.3, 25.0, 9.2,
           _t("Minimal trigger extraction", "最小触发约简", lang),
           C["anom_fc"], C["anom_ec"], title_size=6.8)
    txt(15.5, 9.3, _t("greedy deletion (delta debugging)", "贪心删除（delta debugging）", lang),
        size=5.9, z=6)
    txt(15.5, 7.2, _t("replay on twin with the same seed", "同种子在孪生上重放", lang),
        size=5.9, z=6)
    txt(15.5, 5.1, _t("1-minimal sequence + primitive pattern",
                      "1-极小序列 + 原语模式", lang), size=5.9, bold=True, z=6)

    # P2 verified elicitation on hidden implementation
    module(31.5, 3.3, 27.0, 9.2,
           _t("Replay on hidden implementation", "隐藏实现重放验证", lang),
           C["hidden_fc"], C["hidden_ec"], title_size=6.8)
    txt(45.0, 9.3, _t("shortest candidate trigger $\\rightarrow\\ \\mathcal{T}^\\star$",
                      "最短候选触发序列 → $\\mathcal{T}^\\star$", lang), size=5.9, z=6)
    txt(45.0, 7.2,
        _t("same fault-specific anomaly on both engines",
           "两个独立引擎出现同一故障特异异常", lang), size=5.9, z=6)
    txt(45.0, 5.1,
        _t("$\\Rightarrow$ verified elicitation", "⇒ 已验证激发（verified elicitation）", lang),
        size=5.9, color=C["hidden_ec"], bold=True, z=6)

    # P3 counterfactual attribution
    module(62.0, 3.3, 35.0, 9.2,
           _t("Counterfactual repair on $\\hat{\\mathcal{T}}$ $\\rightarrow$ fault class",
              "反事实修复校准孪生 → 故障类别", lang),
           C["attr_fc"], C["attr_ec"], title_size=6.8)
    txt(79.5, 9.5,
        _t("revert mechanism $c$ to default; replay the minimal trigger",
           "对校准孪生逐类把机制 $c$ 恢复默认值并重放", lang), size=5.9, z=6)
    txt(79.5, 7.2,
        "Timer $h{=}1$ · Zeroadv off · Nosplit on · Metric $w_2{=}1.5$"
        if lang == "en" else
        "Timer $h{=}1$ · Zeroadv 关 · Nosplit 开 · Metric $w_2{=}1.5$",
        size=5.9, z=6)
    txt(79.5, 4.9,
        _t("unique clean repair wins; tie-break by anomaly-score drop",
           "消除异常者胜出；并列取异常分数降幅最大", lang),
        size=5.9, z=6)

    arrow(28.2, 7.9, 31.3, 7.9, lw=1.05)
    arrow(58.7, 7.9, 61.8, 7.9, lw=1.05)

    # phase 2 -> phase 3 routed through the inter-band gutter
    polyline([(88.25, 20.3), (88.25, 18.05), (15.5, 18.05), (15.5, 12.7)],
             lw=1.05, ms=9, z=3.5)
    txt(51.5, 18.55, _t("successful sequence", "成功序列", lang),
        size=5.9, color=C["arrow"],
        bbox=dict(fc="white", ec="none", pad=0.15), z=6)

    # dashed feedback: replay minimal triggers on the independent hidden implementation
    polyline([(3.0, 7.9), (0.55, 7.9), (0.55, 46.2), (2.8, 46.2)],
             ls=(0, (3.0, 2.0)), lw=1.0, ms=9, color=C["hidden_ec"], z=3.5)
    txt(1.6, 26.5,
        _t("replay on $\\mathcal{T}^\\star$", "在隐藏实现上重放", lang),
        size=5.5, color=C["hidden_ec"], bold=True, rotation=90, halo=True, z=6)

    # ======================================================================= #
    # Legend
    # ======================================================================= #
    ly = 0.65
    arrow(3.0, ly, 7.2, ly, lw=1.0)
    txt(8.2, ly, _t("primary data flow", "主数据流", lang),
        size=5.9, ha="left", color=C["muted"])
    arrow(27.0, ly, 31.2, ly, ls=(0, (3.0, 2.0)), lw=1.0, color=C["hidden_ec"])
    txt(32.2, ly,
        _t("replay / verification on the hidden implementation",
           "在独立隐藏实现上重放 / 验证", lang),
        size=5.9, ha="left", color=C["muted"])
    arrow(69.5, ly, 73.7, ly, lw=1.0, color=C["twin_ec"])
    txt(74.7, ly,
        _t("calibrated twin $\\rightarrow$ search env.",
           "校准孪生 → 搜索环境", lang),
        size=5.8, ha="left", color=C["muted"])

    if out_dir is None:
        out_dir = os.path.join(PAPERS, "figures_p3" if lang == "en" else "figures_p3_zh")
    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, "fig_framework_v2.pdf")
    png = os.path.join(out_dir, "fig_framework_v2.png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    return pdf, png


if __name__ == "__main__":
    langs = sys.argv[1:] or ["en", "zh"]
    for lg in langs:
        p, q = draw(lg)
        print(f"[{lg}] {p}\n[{lg}] {q}")
