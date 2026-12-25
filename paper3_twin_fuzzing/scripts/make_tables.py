"""Render every result table of the paper as Markdown (English and Chinese).

The script reads ``results/tables/*.csv`` and prints pipe tables that are
pasted verbatim into the two manuscripts, so the numbers in the text and in
the tables come from one place.  Usage::

    python scripts/make_tables.py > results/paper_tables.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TAB = os.path.join(ROOT, "results", "tables")
sys.path.insert(0, os.path.join(ROOT, "src"))

DEFECTS = ["timer", "zeroadv", "nosplit", "metric"]
METHODS = ["random", "greedy", "ppo-L", "ppo-P", "ppo-S", "ppo-all", "fuzz"]
ATT = ["counterfactual", "direct", "symptom", "nominal"]
TOPOS = ["AttMpls", "Cernet", "Cesnet1993", "Geant2012", "Ibm", "Internetmci"]


def b(s):
    return s.astype(str).str.lower().isin(("true", "1"))


def load(name):
    return pd.read_csv(os.path.join(TAB, name + ".csv"))


def fmt(x, nd=3):
    if pd.isna(x):
        return "--"
    return f"{x:.{nd}f}"


def wilson(k, n, z=1.96):
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def table(headers, rows, align=None):
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def t_topos():
    from world import load_topologies
    from experiments import target_of
    topos = load_topologies(os.path.join(ROOT, "data"), names=TOPOS, seed=0)
    rows = []
    for tp in topos:
        s, d = target_of(tp)
        rows.append([tp.name, tp.n, tp.m, f"{2*tp.m/tp.n:.2f}", tp.m - tp.n + 1,
                     f"({s},{d})", f"{tp.delay0.mean():.1f}",
                     f"{tp.loss0.mean():.3f}"])
    return table(["Topology", "$n$", "$m$", "mean deg.", "cycles", "target $(s,x)$",
                  "delay (ms)", "loss"], rows)


def t_e1():
    e = load("e1_calibration")
    e["exact"] = b(e["exact"])
    rows = []
    for d in DEFECTS + ["all"]:
        s = e if d == "all" else e[e.defect == d]
        rows.append([d if d != "all" else "mean", f"{int(s.exact.sum())}/{len(s)}",
                     fmt(s.fid_cal.mean()), fmt(s.fid_cal.min()),
                     fmt(s.fid_nom.mean()), fmt(s.cal_time.mean(), 1),
                     fmt(s.margin.mean(), 4), fmt(s.entropy.mean(), 3)])
    return table(["Fault", "exact", "fid$_{\\mathrm{cal}}$", "min",
                  "fid$_{\\mathrm{nom}}$", "time (s)", "margin", "entropy"], rows)


def t_e2():
    e = load("e2_elicitation")
    budget = {"random": "2,880", "greedy": "$8|A|$", "ppo-L": "2,880$\\times$5",
              "ppo-P": "2,880$\\times$5", "ppo-S": "2,880$\\times$5",
              "ppo-all": "2,880$\\times$5", "fuzz": "2,880"}
    seeds = {"random": "1", "greedy": "4 eval", "ppo-L": "5 train",
             "ppo-P": "5 train", "ppo-S": "5 train", "ppo-all": "5 train",
             "fuzz": "1"}
    rows = []
    for m in METHODS:
        s = e[e.method == m]
        sol = s[s.success > 0.5]
        rows.append([m, budget[m], seeds[m], fmt(s.success.mean()),
                     fmt(s.success.std()),
                     fmt(sol['steps'].mean(), 1) if len(sol) else "--",
                     fmt(s.time.mean(), 1)] +
                    [fmt(s[s.defect == d].success.mean()) for d in DEFECTS])
    return table(["Method", "budget", "seeds", "succ.", "s.d.", "steps",
                  "time (s)", "timer", "zeroadv", "nosplit", "metric"], rows)


def t_e3():
    e = load("e3_transfer")
    e["twin_success"] = b(e["twin_success"])
    e["true_success"] = b(e["true_success"])
    r = e[e.twin_success]
    rows = []
    for d in DEFECTS + ["all"]:
        s = r if d == "all" else r[r.defect == d]
        rows.append([d if d != "all" else "all", len(s),
                     fmt(s[s.method == "ppo"].true_success.mean()),
                     fmt(s[s.method == "fuzz"].true_success.mean()),
                     fmt(s.true_success.mean())])
    return table(["Fault", "$n$", "PPO", "fuzzer", "all"], rows)


def t_e4():
    e = load("e4_minimal")
    e["still_success"] = b(e["still_success"])
    rows = []
    for d in DEFECTS + ["all"]:
        s = e if d == "all" else e[e.defect == d]
        top = s.pattern.value_counts().head(2)
        pat = "; ".join(f"{k} ({v})" for k, v in top.items())
        rows.append([d if d != "all" else "all", len(s), fmt(s.len_orig.mean(), 2),
                     fmt(s.len_min.mean(), 2),
                     fmt(1 - s.len_min.sum() / s.len_orig.sum()), pat])
    return table(["Fault", "$n$", "$L$ orig", "$L$ min", "cut",
                  "top patterns"], rows)


def t_e6():
    e = load("e6_attribution")
    e["correct"] = b(e["correct"])
    rows = []
    for m in ATT:
        s = e[e.method == m]
        k, n = int(s.correct.sum()), len(s)
        lo, hi = wilson(k, n)
        rows.append([m, n, fmt(s.correct.mean()), f"[{lo:.3f}, {hi:.3f}]"] +
                    [fmt(s[s.defect == d].correct.mean()) for d in DEFECTS])
    return table(["Attribution", "$n$", "acc.", "95% CI", "timer", "zeroadv",
                  "nosplit", "metric"], rows)


def t_e7():
    e = load("e7_ablation")
    rows = []
    for v in ["oracle", "calibrated", "obs30", "motion20", "sparse"]:
        s = e[e.variant == v]
        rows.append([v, fmt(s.success.mean()), fmt(s.exact.mean()),
                     fmt(s.fid.mean(), 3)] +
                    [fmt(s[s.defect == d].success.mean()) for d in DEFECTS if d in set(s.defect)])
    cols = ["Variant", "succ.", "exact", "fid"] + [d for d in DEFECTS
                                                   if d in set(e.defect)]
    return table(cols, rows)


def t_e8():
    """Table XI: wall-clock cost, from the same unified protocol as Table V."""
    e = load("e2_protocol_instances")
    rows = []
    for m in METHODS:
        s = e[e.method == m]
        rows.append([m, fmt(s.time.mean(), 1), fmt(s.time.max(), 1),
                     fmt(s[s.topo == "Ibm"].time.mean(), 1),
                     fmt(s[s.topo == "AttMpls"].time.mean(), 1)])
    e1 = load("e1_calibration")
    cal = e1["cal_time"]
    rows.append(["calibration", fmt(cal.mean(), 1), fmt(cal.max(), 1),
                 fmt(cal[e1.topo == "Ibm"].mean(), 1),
                 fmt(cal[e1.topo == "AttMpls"].mean(), 1)])
    return table(["Method", "mean (s)", "max (s)", "Ibm", "AttMpls"], rows)


def t_e9():
    e = load("e9_crossdefect")
    p = e.pivot_table(index="train_defect", columns="test_defect", values="success")
    rows = []
    for a in DEFECTS:
        rows.append([a] + [fmt(p.loc[a, c]) if a != c else "--" for c in DEFECTS])
    return table(["train $\\backslash$ test"] + DEFECTS, rows)


def t_coverage():
    e = load("e5_coverage")
    rows = []
    for d in sorted(e.defect.unique()):
        s = e[e.defect == d]
        last = s['steps'].max()
        fin = s[s['steps'] == last].groupby("method")["cov"].mean()
        rows.append([d, fmt(fin.get("fuzz", np.nan), 1),
                     fmt(fin.get("random", np.nan), 1)])
    return table(["Fault", "fuzz bins", "random bins"], rows)


def t_e10():
    """Table XIII: full calibrated configuration and trigger-level transfer.

    ``transfer`` is the ratio of transferred triggers to reproduced triggers
    (18/22 = 0.818 for hold5), matching the caption; the topology-level mean
    (0.833) is reported separately in the text and never mixed with the count.
    """
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from world import load_topologies, defect_config, Config
    from experiments import target_of
    from twin import calibrate
    e = load("e10_outoflib")
    e["exact"] = b(e["exact"])
    e["default_est"] = b(e["default_est"])
    full = load_topologies(os.path.join(ROOT, "data"), names=TOPOS, seed=0)
    cfg_map = {}
    for ti, tp in enumerate(full):
        target = target_of(tp)
        for oi, odef in enumerate(["hold5", "w07"]):
            ob = 1000 * ti + 500 + oi
            est, _, _, _ = calibrate(tp, defect_config(odef), target, seed=ob)
            cfg_map[(tp.name, odef)] = (
                int(est.split_horizon), int(est.hold), round(float(est.w[1]), 1),
                bool(est == Config()))
    rows = []
    for f in ["hold5", "w07"]:
        s = e[e.fault == f]
        ntr = int(round(s.transfer.mean() * s.n_repro.sum()))
        nrep = int(s.n_repro.sum())
        rows.append([f, "all", "0/6", fmt(s.fid.mean()), fmt(s.elicit.mean()),
                     f"{fmt(ntr / nrep) if nrep else '--'} ({ntr}/{nrep})", nrep])
        for key, sub in s.groupby(["est_hold", "est_w2", "default_est"]):
            c = cfg_map[(sub.topo.iloc[0], f)]
            tag = f"sh={c[0]}, H={c[1]}, $w_2$={c[2]:.1f}" + (
                " (default)" if c[3] else "")
            rr = int(sub.n_repro.sum())
            nn = int(round(sub.transfer.mean() * rr))
            rows.append(["", tag, f"{int(sub.exact.sum())}/{len(sub)}",
                         fmt(sub.fid.mean()), fmt(sub.elicit.mean()),
                         f"{fmt(nn / rr) if rr else '--'} ({nn}/{rr})", rr])
    return table(["Fault", "nearest $\\hat\\theta$", "exact", "fid", "elicit",
                  "transfer", "$n_{\\mathrm{repro}}$"], rows)


def t_e11():
    e = load("e11_fuzzablation")
    rows = []
    for v in ["coverage", "success-only"]:
        s = e[e.variant == v]
        rows.append([v, fmt(s.success.mean()), fmt(s.n_success.mean(), 1),
                     fmt(s.n_bins.mean(), 1)])
    return table(["Variant", "success", "# success seq.", "# bins"], rows)


def t_e12():
    """Table XV: verified single-trigger PPO-all seed sensitivity (E12).

    Uses the unified protocol (``e2_protocol.csv``) so Table XV and Table V
    share one criterion.  ``seed s.d.`` is the standard deviation of the five
    per-seed means (each over 24 topology-fault instances); ``instance s.d.``
    is the dispersion of the 30 topology x seed cells for that fault class.
    """
    p = load("e2_protocol")
    e = p[p.method == "ppo-all"]
    rows = []
    for d in DEFECTS:
        s = e[e.defect == d]
        ps = s.groupby("search_seed")["single_verified"].mean()
        cells = s.groupby(["topo", "search_seed"])["single_verified"].mean()
        rows.append([d, fmt(s.single_verified.mean()), fmt(ps.std(ddof=1)),
                     fmt(cells.std(ddof=1)), fmt(cells.min()), fmt(cells.max())])
    return table(["Fault", "mean", "seed s.d.", "instance s.d.", "min", "max"], rows)


def t_pairs():
    """Table B.I: nine paired comparisons on verified single-trigger success."""
    d = load("e2_protocol_pairs")
    rows = []
    for _, r in d.iterrows():
        a, b = r.comparison.split(" - ")
        comp = f"{a} $-$ {b}"
        lo = f"{r.ci_lo_pp:+.1f}" if r.ci_lo_pp > 0 else f"$-${abs(r.ci_lo_pp):.1f}"
        hi = f"{r.ci_hi_pp:+.1f}" if r.ci_hi_pp > 0 else f"$-${abs(r.ci_hi_pp):.1f}"
        diff = f"{r.diff_pp:+.1f}" if r.diff_pp > 0 else f"$-${abs(r.diff_pp):.1f}"
        rows.append([comp, diff, f"[{lo}, {hi}]", f"{r.wilcoxon_p:.4f}",
                     f"{r.holm_wilcoxon_p:.3f}", f"{r.paired_t_p:.4f}",
                     f"{r.perm_p:.3f}", f"{r.holm_perm_p:.3f}"])
    return table(["Comparison", "diff (pp)", "cluster 95% CI (pp)",
                  "Wilcoxon $P$", "Holm W $P$", "paired $t$ $P$",
                  "perm. $P$", "Holm perm. $P$"], rows)


def t_e2_protocol():
    """Table V: unified single-trigger protocol with verified elicitation."""
    s = load("e2_protocol_summary")
    budget = {"random": "2,880", "greedy": "$4\\times8|A|$",
              "ppo-L": "2,880$\\times$5", "ppo-P": "2,880$\\times$5",
              "ppo-S": "2,880$\\times$5", "ppo-all": "2,880$\\times$5",
              "fuzz": "2,880"}
    runs = {"random": "5 search", "greedy": "1 det.",
            "ppo-L": "5 train", "ppo-P": "5 train",
            "ppo-S": "5 train", "ppo-all": "5 train", "fuzz": "5 search"}
    rows = []
    for m in METHODS:
        r = s[s.method == m].iloc[0]
        rows.append([m, budget[m], runs[m], fmt(r["single_twin"]),
                     fmt(r["single_verified"]), r["single_verified_ci"],
                     fmt(r["corpus_verified"]), fmt(r["steps"], 1),
                     fmt(r["time"], 1)] +
                    [fmt(r[d]) for d in DEFECTS])
    return table(["Method", "budget", "runs", "twin", "verified",
                  "95% CI", "corpus", "steps", "time (s)"] + DEFECTS, rows)


def main():
    out = []
    for name, fn in [("topologies", t_topos), ("E1", t_e1), ("E2p", t_e2_protocol),
                     ("E3", t_e3), ("E4", t_e4), ("E5", t_coverage),
                     ("E6", t_e6), ("E7", t_e7), ("E8", t_e8), ("E9", t_e9),
                     ("E10", t_e10), ("E11", t_e11), ("E12", t_e12),
                     ("Pairs", t_pairs)]:
        out.append(f"### {name}\n")
        out.append(fn())
        out.append("")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(ROOT, "results", "paper_tables.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(txt)


if __name__ == "__main__":
    main()
