"""Merge the six per-topology unified-protocol CSVs and compute all statistics.

Outputs:
  results/tables/e2_protocol.csv          -- instance x search-seed x eval-seed rows
  results/tables/e2_protocol_summary.csv  -- one row per method (24 instances)
  results/protocol_summary.txt            -- full statistical audit trail
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest, ttest_rel, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from summarize import wilson_ci, holm, cluster_boot, auroc  # noqa: E402

PDIR = os.path.join(ROOT, "results", "protocol")
TDIR = os.path.join(ROOT, "results", "tables")
METHODS = ["random", "greedy", "ppo-L", "ppo-P", "ppo-S", "ppo-all", "fuzz"]
DEFECTS = ["timer", "zeroadv", "nosplit", "metric"]
COLS = ["single_twin", "single_verified", "corpus_twin", "corpus_verified"]


def perm_test(diff_by_topo, n_perm=20000, seed=0):
    """Cluster-level sign-flip permutation test on topology means."""
    rng = np.random.default_rng(seed)
    topos = sorted(diff_by_topo)
    means = {tp: float(np.mean(diff_by_topo[tp])) for tp in topos}
    obs = float(np.mean(list(means.values())))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(topos)))
    vals = np.array(list(means.values()))
    null = (signs @ vals) / len(topos)
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    return obs, p


def main():
    files = sorted(glob.glob(os.path.join(PDIR, "e2_protocol_*.csv")))
    assert len(files) == 6, f"expected 6 topology files, got {len(files)}: {files}"
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(TDIR, "e2_protocol.csv"), index=False)
    print("merged rows", len(df), "instances",
          df.groupby(["topo", "defect"]).ngroups)

    # ---- aggregate to 24 instances x 7 methods ----------------------------
    inst = df.groupby(["topo", "defect", "method"])[COLS].mean().reset_index()
    inst["steps"] = df.groupby(["topo", "defect", "method"])["steps"].mean().values
    inst["time"] = df.groupby(["topo", "defect", "method"])["time"].mean().values
    inst["env_steps"] = df.groupby(["topo", "defect", "method"])["env_steps"].first().values
    inst["n_search"] = df.groupby(["topo", "defect", "method"])["search_seed"].nunique().values
    inst.to_csv(os.path.join(TDIR, "e2_protocol_instances.csv"), index=False)

    summary = []
    for m in METHODS:
        s = inst[inst.method == m]
        row = dict(method=m, searches=int(s.n_search.iloc[0]),
                   env_steps=int(s.env_steps.iloc[0]),
                   time=round(float(s.time.mean()), 2),
                   steps=round(float(s["steps"].mean()), 2))
        for c in COLS:
            row[c] = round(float(s[c].mean()), 4)
        # Wilson CI over 24 instance-level rates + topology-cluster bootstrap CI
        for c in COLS:
            lo, hi = wilson_ci(int((s[c] > 0.5).sum()), len(s))
            row[c + "_wilson"] = f"[{lo:.3f},{hi:.3f}]"
            by_topo = {tp: g[c].values for tp, g in s.groupby("topo")}
            _, clo, chi = cluster_boot(by_topo)
            row[c + "_ci"] = f"[{clo:.3f},{chi:.3f}]"
            row[c + "_sd"] = round(float(s[c].std(ddof=1)), 4)
        # across-search-seed sd of seed means (over 24 instances)
        sm = df[df.method == m].groupby(["topo", "defect", "search_seed"])[COLS].mean()
        row["seed_sd_single_verified"] = round(
            float(sm.groupby(level=[0, 1])["single_verified"].std(ddof=1).mean()), 4)
        for d in DEFECTS:
            row[d] = round(float(s[s.defect == d].single_verified.mean()), 3)
        summary.append(row)
    sm_df = pd.DataFrame(summary)
    sm_df.to_csv(os.path.join(TDIR, "e2_protocol_summary.csv"), index=False)
    print(sm_df[["method", "searches", "env_steps", "single_twin",
                 "single_verified", "corpus_twin", "corpus_verified", "time"]]
          .to_string(index=False))

    # ---- paired comparisons on the PRIMARY metric -------------------------
    piv = inst.pivot_table(index=["topo", "defect"], columns="method",
                           values="single_verified")
    pairs = [("fuzz", "random"), ("ppo-all", "random"), ("fuzz", "greedy"),
             ("fuzz", "ppo-all"), ("fuzz", "ppo-S"), ("ppo-S", "greedy"),
             ("ppo-all", "greedy"), ("ppo-L", "greedy")]
    pvals, cb_pvals = [], []
    print("\n-- PAIRED COMPARISONS on verified single-trigger success (24 instances) --")
    for a, c in pairs:
        d = (piv[a] - piv[c]).dropna()
        by_topo = {tp: d.xs(tp, level="topo").values
                   for tp in sorted(inst.topo.unique())}
        md, lo, hi = cluster_boot(by_topo)
        wp = wilcoxon(d.values, zero_method="wilcox").pvalue
        tp = ttest_rel(piv[a].values, piv[c].values).pvalue
        pp, perm_p = perm_test(by_topo)
        pvals.append(wp)
        cb_pvals.append(perm_p)
        print(f"  {a:8s}-{c:7s}: diff={d.mean()*100:+6.2f} pp  "
              f"clusterCI=[{lo*100:+6.2f},{hi*100:+6.2f}]  "
              f"Wilcoxon={wp:.4f}  paired-t={tp:.4f}  perm={perm_p:.4f}")
    print("  Holm(Wilcoxon):", {f"{a}-{c}": round(x, 4)
                               for (a, c), x in zip(pairs, holm(pvals))})
    print("  Holm(perm):    ", {f"{a}-{c}": round(x, 4)
                               for (a, c), x in zip(pairs, holm(cb_pvals))})

    # ---- calibration confidence vs verified elicitation / transfer --------
    e1 = pd.read_csv(os.path.join(TDIR, "e1_calibration.csv"))
    e1["exact"] = e1["exact"].astype(str).str.lower().isin(("true", "1"))
    mrg = e1.set_index(["topo", "defect"])["margin"]
    ent = e1.set_index(["topo", "defect"])["entropy"]
    for metric in ("single_twin", "single_verified", "corpus_verified"):
        s = inst[inst.method == "random"].set_index(["topo", "defect"])[metric]
        common = s.index.intersection(mrg.index)
        y_bin = (s.loc[common] > 0.5).astype(int)
        y_cnt = s.loc[common].values
        rho_m, pm = spearmanr(mrg.loc[common].values, y_cnt)
        rho_e, pe = spearmanr(-ent.loc[common].values, y_cnt)
        print(f"  {metric:16s}: AUROC(margin)={auroc(y_bin, mrg.loc[common]):.3f} "
              f"rho(margin)={rho_m:+.3f} (P={pm:.3f}) | "
              f"AUROC(-entropy)={auroc(y_bin, -ent.loc[common]):.3f} "
              f"rho(-entropy)={rho_e:+.3f} (P={pe:.3f})")
    print("  margin==0 on", int((e1["margin"] == 0).sum()), "of", len(e1), "instances")

    with open(os.path.join(ROOT, "results", "protocol_summary.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(sm_df.to_string(index=False) + "\n")


if __name__ == "__main__":
    main()
