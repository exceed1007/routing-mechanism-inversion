"""Statistics for the second-round revision: repeats, mean/std and paired tests.

Reads the result tables and prints, for each experiment, the mean, the standard
deviation over repeats and the paired Wilcoxon signed-rank p-value between the
contrasted conditions on the same instances.
"""
from __future__ import annotations

import csv
import os
import statistics as st
from collections import defaultdict

from scipy.stats import wilcoxon

TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "tables")


def load(name):
    with open(os.path.join(TAB, name + ".csv"), newline="") as f:
        return list(csv.DictReader(f))


def ms(vals):
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def paired_p(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    if all(abs(d) < 1e-12 for d in diffs):
        return float("nan")
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return float("nan")


def e1():
    rep = load("e1_repeats")
    base = load("e1_benchmark")
    by_inst = defaultdict(list)
    for r in rep:
        by_inst[(r["topo"], r["family"], r["seed"])].append(r)
    keys = sorted(by_inst)
    per_mean, per_std = [], []
    for k in keys:
        d = [float(x["acc_dec"]) for x in by_inst[k]]
        per_mean.append(st.mean(d))
        per_std.append(st.stdev(d))
    print("== E1 repeats (n_inst=%d, reps=%d)" % (len(keys), len(rep) // max(len(keys), 1)))
    print("  ours  acc_dec per-instance mean: %.3f +- %.3f (over instances)" % ms(per_mean))
    print("  within-instance std over 5 search seeds: mean %.4f max %.4f" % (st.mean(per_std), max(per_std)))
    print("  err median %.3f exact %.3f" % (st.median(float(r["err"]) for r in rep),
                                            st.mean(float(r["exact"]) for r in rep)))
    methods = defaultdict(dict)
    for r in base:
        if r["method"] == "ours":
            continue
        methods[r["method"]][(r["topo"], r["family"], r["seed"])] = float(r["acc_dec"])
    for m, d in methods.items():
        other = [d[k] for k in keys]
        print("  paired ours vs %-16s p=%.3g  diff=%.3f" % (m, paired_p(per_mean, other),
                                                             st.mean([a - b for a, b in zip(per_mean, other)])))
    # best-of-5 vs single search
    best5 = [max(float(x["acc_dec"]) for x in by_inst[k]) for k in keys]
    print("  best-of-5 acc_dec %.3f, single-search 0.981 -> %.3f" % (st.mean(best5), st.mean(per_mean)))


def e7():
    rows = load("e7_weight")
    g = defaultdict(list)
    for r in rows:
        g[r["lam"]].append(r)
    print("== E7 (rows=%d, seeds=4)" % len(rows))
    for lam in sorted(g, key=float):
        v = g[lam]
        d = [float(x["acc_dec"]) for x in v]
        print("  lam=%-5s n=%2d acc_dec %.3f +- %.3f  err med %.3f  cons %.3f"
              % (lam, len(v), ms(d)[0], ms(d)[1], st.median(float(x["err"]) for x in v),
                 st.mean(float(x["cons"]) for x in v)))
    key = lambda r: (r["topo"], r["seed"], r["rate"], r["variant"])
    d = defaultdict(dict)
    for r in rows:
        d[r["lam"]][key(r)] = float(r["acc_dec"])
    ks = sorted(d["0.1"])
    for lam in ["0.0", "0.05", "0.3", "1.0", "3.0"]:
        a = [d["0.1"][k] for k in ks]
        b = [d[lam][k] for k in ks]
        print("  paired lam=0.1 vs %-5s p=%.3g diff=%.3f" % (lam, paired_p(a, b), st.mean([x - y for x, y in zip(a, b)])))


def e8():
    rows = load("e8_ablation")
    g = defaultdict(list)
    for r in rows:
        g[r["method"]].append(r)
    print("== E8 (rows=%d)" % len(rows))
    for m, v in g.items():
        d = [float(x["acc_dec"]) for x in v]
        print("  %-16s n=%d acc_dec %.3f +- %.3f err %.3f exact %.3f"
              % (m, len(v), ms(d)[0], ms(d)[1], st.median(float(x["err"]) for x in v),
                 st.mean(float(x["exact"]) for x in v)))
    key = lambda r: (r["topo"], r["family"], r["seed"])
    d = defaultdict(dict)
    for r in rows:
        d[r["method"]][key(r)] = float(r["acc_dec"])
    ks = sorted(d["template+refine"])
    for m in ["template-only", "random+refine", "vanilla-gp"]:
        a = [d["template+refine"][k] for k in ks]
        b = [d[m][k] for k in ks]
        print("  paired template+refine vs %-14s p=%.3g diff=%.3f" % (m, paired_p(a, b),
                                                                     st.mean([x - y for x, y in zip(a, b)])))


def e9():
    rows = load("e9_robustness")
    g = defaultdict(list)
    for r in rows:
        g[r["setting"]].append(r)
    print("== E9 (rows=%d)" % len(rows))
    order = ["out-of-family", "out-of-grammar", "phys-clean", "phys-outlier10", "phys-outlier10-notrunc"]
    for s in order:
        v = g[s]
        d = [float(x["acc_dec"]) for x in v]
        print("  %-26s n=%2d acc_dec %.3f +- %.3f err %.3f cons %.3f (median %.3f) min %.3f"
              % (s, len(v), ms(d)[0], ms(d)[1], st.median(float(x["err"]) for x in v),
                 st.mean(float(x["cons"]) for x in v), st.median(float(x["cons"]) for x in v), min(d)))
    key = lambda r: (r["topo"], r["seed"])
    d = defaultdict(dict)
    for r in rows:
        if r["setting"].startswith("phys"):
            d[r["setting"]][key(r)] = float(r["acc_dec"])
    ks = sorted(d["phys-clean"])
    for s in ["phys-outlier10", "phys-outlier10-notrunc"]:
        a = [d["phys-clean"][k] for k in ks]
        b = [d[s][k] for k in ks]
        print("  paired clean vs %-24s p=%.3g diff=%.3f" % (s, paired_p(a, b), st.mean([x - y for x, y in zip(a, b)])))


if __name__ == "__main__":
    for fn in (e1, e7, e8, e9):
        try:
            fn()
        except FileNotFoundError as exc:
            print("skip", fn.__name__, exc)
