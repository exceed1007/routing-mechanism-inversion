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
                     fmt(s.fid_nom.mean()), fmt(s.cal_time.mean(), 1)])
    return table(["Defect", "exact", "fid$_{\\mathrm{cal}}$", "min",
                  "fid$_{\\mathrm{nom}}$", "time (s)"], rows)


def t_e2():
    e = load("e2_elicitation")
    rows = []
    for m in METHODS:
        s = e[e.method == m]
        sol = s[s.success > 0.5]
        rows.append([m, fmt(s.success.mean()), fmt(s.success.std()),
                     fmt(sol['steps'].mean(), 1) if len(sol) else "--",
                     fmt(s.time.mean(), 1)] +
                    [fmt(s[s.defect == d].success.mean()) for d in DEFECTS])
    return table(["Method", "succ.", "s.d.", "steps", "time (s)", "timer", "zeroadv",
                  "nosplit", "metric"], rows)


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
    return table(["Defect", "$n$", "PPO", "fuzzer", "all"], rows)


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
    return table(["Defect", "$n$", "$L$ orig", "$L$ min", "cut",
                  "top patterns"], rows)


def t_e6():
    e = load("e6_attribution")
    e["correct"] = b(e["correct"])
    rows = []
    for m in ATT:
        s = e[e.method == m]
        rows.append([m, len(s), fmt(s.correct.mean())] +
                    [fmt(s[s.defect == d].correct.mean()) for d in DEFECTS])
    return table(["Attribution", "$n$", "acc.", "timer", "zeroadv", "nosplit",
                  "metric"], rows)


def t_e7():
    e = load("e7_ablation")
    rows = []
    for v in ["oracle", "calibrated", "sparse"]:
        s = e[e.variant == v]
        rows.append([v, fmt(s.success.mean()), fmt(s.exact.mean()),
                     fmt(s.fid.mean(), 3)] +
                    [fmt(s[s.defect == d].success.mean()) for d in DEFECTS if d in set(s.defect)])
    cols = ["Variant", "succ.", "exact", "fid"] + [d for d in DEFECTS
                                                   if d in set(e.defect)]
    return table(cols, rows)


def t_e8():
    e = load("e2_elicitation")
    rows = []
    for m in METHODS:
        s = e[e.method == m]
        rows.append([m, fmt(s.time.mean(), 1), fmt(s.time.max(), 1),
                     fmt(s[s.topo == "Ibm"].time.mean(), 1),
                     fmt(s[s.topo == "AttMpls"].time.mean(), 1)])
    cal = load("e1_calibration").groupby("topo")["cal_time"].mean()
    rows.append(["calibration", fmt(cal.mean(), 1), fmt(cal.max(), 1),
                 fmt(cal.get("Ibm", np.nan), 1), fmt(cal.get("AttMpls", np.nan), 1)])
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
    return table(["Defect", "fuzz bins", "random bins"], rows)


def t_e10():
    e = load("e10_outoflib")
    e["exact"] = b(e["exact"])
    rows = []
    for f in ["hold5", "w07"]:
        s = e[e.fault == f]
        rows.append([f, f"{int(s.exact.sum())}/{len(s)}", fmt(s.fid.mean()),
                     fmt(s.elicit.mean()), fmt(s.transfer.mean())])
    return table(["Fault", "exact", "fid", "elicit", "transfer"], rows)


def t_e11():
    e = load("e11_fuzzablation")
    rows = []
    for v in ["coverage", "success-only"]:
        s = e[e.variant == v]
        rows.append([v, fmt(s.success.mean()), fmt(s.n_success.mean(), 1),
                     fmt(s.n_bins.mean(), 1)])
    return table(["Variant", "success", "# success seq.", "# bins"], rows)


def t_e12():
    e = load("e12_seeds")
    rows = []
    for d in ["timer", "zeroadv"]:
        s = e[e.defect == d]
        rows.append([d, fmt(s.success.mean()), fmt(s.success.std()),
                     fmt(s.success.min()), fmt(s.success.max())])
    return table(["Defect", "mean", "s.d.", "min", "max"], rows)


def main():
    out = []
    for name, fn in [("topologies", t_topos), ("E1", t_e1), ("E2", t_e2),
                     ("E3", t_e3), ("E4", t_e4), ("E5", t_coverage),
                     ("E6", t_e6), ("E7", t_e7), ("E8", t_e8), ("E9", t_e9),
                     ("E10", t_e10), ("E11", t_e11), ("E12", t_e12)]:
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
