"""Nine paired comparisons on verified single-trigger success (E2 protocol).

Writes results/tables/e2_protocol_pairs.csv with difference, topology-cluster
bootstrap 95% CI, Wilcoxon P, Holm-adjusted Wilcoxon P, paired t P,
cluster sign-flip permutation P and Holm-adjusted permutation P.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from summarize import cluster_boot, holm  # noqa: E402
from merge_protocol import perm_test  # noqa: E402

PAIRS = [
    ("ppo-all", "random"),
    ("ppo-all", "greedy"),
    ("ppo-all", "ppo-S"),
    ("ppo-all", "fuzz"),
    ("ppo-S", "greedy"),
    ("ppo-S", "fuzz"),
    ("fuzz", "random"),
    ("fuzz", "greedy"),
    ("ppo-L", "greedy"),
]


def main():
    inst = pd.read_csv(os.path.join(ROOT, "results", "tables", "e2_protocol_instances.csv"))
    piv = inst.pivot_table(index=["topo", "defect"], columns="method",
                           values="single_verified")
    rows = []
    for a, c in PAIRS:
        d = (piv[a] - piv[c]).dropna()
        by_topo = {tp: d.xs(tp, level="topo").values
                   for tp in sorted(inst.topo.unique())}
        md, lo, hi = cluster_boot(by_topo)
        wp = float(wilcoxon(d.values, zero_method="wilcox").pvalue)
        tp = float(ttest_rel(piv[a].values, piv[c].values).pvalue)
        pp, perm_p = perm_test(by_topo)
        rows.append(dict(comparison=f"{a} - {c}", diff_pp=round(d.mean() * 100, 1),
                         ci_lo_pp=round(lo * 100, 1), ci_hi_pp=round(hi * 100, 1),
                         wilcoxon_p=wp, paired_t_p=tp, perm_p=perm_p))
    df = pd.DataFrame(rows)
    df["holm_wilcoxon_p"] = holm(df.wilcoxon_p.tolist())
    df["holm_perm_p"] = holm(df.perm_p.tolist())
    out = os.path.join(ROOT, "results", "tables", "e2_protocol_pairs.csv")
    df.to_csv(out, index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
