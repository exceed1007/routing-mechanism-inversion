"""Aggregate the paper-3 result tables into every statistic quoted in the text."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "..", "results", "tables")
DEFECTS = ["timer", "zeroadv", "nosplit", "metric"]
METHODS = ["random", "greedy", "ppo-L", "ppo-P", "ppo-S", "ppo-all", "fuzz"]
ATT = ["counterfactual", "direct", "symptom", "nominal"]


def b(s):
    return s.astype(str).str.lower().isin(("true", "1"))


def mean(x):
    x = pd.Series(x).dropna()
    return float(x.mean()) if len(x) else float("nan")


def main():
    t = {n: pd.read_csv(os.path.join(TAB, n + ".csv")) for n in
         ["e1_calibration", "e2_elicitation", "e3_transfer", "e4_minimal",
          "e5_coverage", "e6_attribution", "e7_ablation", "e8_cost",
          "e9_crossdefect", "e10_outoflib", "e11_fuzzablation", "e12_seeds",
          "e2_protocol"]}
    print("=" * 70)
    e1 = t["e1_calibration"]
    e1["exact"] = b(e1["exact"])
    print("E1 instances", len(e1), "exact", int(e1["exact"].sum()),
          f"{e1['exact'].mean():.4f}")
    print("E1 by defect:", {d: f"{int(e1[e1.defect==d].exact.sum())}/{len(e1[e1.defect==d])}"
                           for d in DEFECTS})
    print(f"E1 fid_cal mean {e1.fid_cal.mean():.4f} min {e1.fid_cal.min():.4f}"
          f" | fid_nom mean {e1.fid_nom.mean():.4f} min {e1.fid_nom.min():.4f}")
    print("E1 fid_nom by defect:", {d: round(mean(e1[e1.defect == d].fid_nom), 4) for d in DEFECTS})
    print("E1 cal_time mean/max", round(e1.cal_time.mean(), 3), round(e1.cal_time.max(), 3))
    ne = e1[~e1.exact]
    print("E1 non-exact:", [(r.topo, r.defect, r.fid_cal, r.fid_nom) for r in ne.itertuples()])
    identifiable = set(zip(e1[e1.exact].topo, e1[e1.exact].defect))
    print("E1 identifiable instances", len(identifiable), "of", len(e1))

    e2 = t["e2_elicitation"]
    print("=" * 70)
    print("E2 success by method:")
    for m in METHODS:
        s = e2[e2.method == m]
        print(f"  {m:8s} succ={s.success.mean():.4f} sd={s.success.std():.4f} "
              f"n={len(s)} steps={mean(s['steps'])} "
              f"steps_solved={mean(s.loc[s.success > 0.5, 'steps'])} time={mean(s.time):.2f}")
    print("E2 by method x defect:")
    print(e2.pivot_table(index="method", columns="defect", values="success")[DEFECTS]
          .reindex(METHODS).round(3).to_string())
    print("E2 steps x method (solved):")
    print(e2[e2.success > 0.5].pivot_table(index="method", columns="defect", values="steps",
                                          aggfunc="mean")[DEFECTS].reindex(METHODS).round(2).to_string())
    print("E2 success by defect:")
    print(e2.groupby("defect")["success"].mean().reindex(DEFECTS).round(3).to_string())
    # conditional success on structurally identifiable instances
    e2["ident"] = [(a, b) in identifiable for a, b in zip(e2.topo, e2.defect)]
    print("E2 conditional success (identifiable / non-identifiable):")
    for m in METHODS:
        s = e2[e2.method == m]
        print(f"  {m:8s} ident={s[s.ident].success.mean():.4f} "
              f"non={s[~s.ident].success.mean():.4f}")
    # per-topology zeros
    print("E2 zero cells (topo,defect):",
          sorted({(r.topo, r.defect) for r in e2.itertuples() if r.method == "ppo-all" and r.success == 0}))

    e3 = t["e3_transfer"]
    e3["twin_success"] = b(e3["twin_success"])
    e3["true_success"] = b(e3["true_success"])
    print("=" * 70)
    print("E3 rows", len(e3), "reproducible", int(e3.twin_success.sum()))
    r = e3[e3.twin_success]
    print("E3 transfer", f"{r.true_success.mean():.4f}",
          "by method", r.groupby("method")["true_success"].mean().round(4).to_dict())
    print("E3 by defect:", r.groupby("defect")["true_success"].mean().reindex(DEFECTS).round(4).to_dict())
    print(r.pivot_table(index="defect", columns="method", values="true_success").round(3).to_string())
    print("E3 counts:", r.groupby(["method"]).size().to_dict())
    # conditional success on structurally identifiable instances only
    r2 = r.copy()
    r2["ident"] = [ (a, bb) in identifiable for a, bb in zip(r2.topo, r2.defect) ]
    print("E3 transfer on identifiable:", f"{r2[r2.ident].true_success.mean():.4f}",
          f"n={int(r2.ident.sum())}",
          "| non-identifiable:", f"{r2[~r2.ident].true_success.mean():.4f}",
          f"n={int((~r2.ident).sum())}")
    # cluster bootstrap (topology as resampling unit) for fuzz vs greedy (E2)
    piv = e2.pivot_table(index=["topo", "defect"], columns="method", values="success")
    diff_s = (piv["fuzz"] - piv["greedy"]).dropna()
    by_topo = {tp: diff_s.xs(tp, level="topo").values for tp in sorted(e1.topo.unique())}
    md, lo, hi = cluster_boot(by_topo)
    from scipy.stats import wilcoxon
    print(f"E2 cluster bootstrap fuzz-greedy: mean={diff_s.mean():+.4f} "
          f"95%CI=[{lo:+.4f},{hi:+.4f}]")
    print(f"E2 paired Wilcoxon fuzz-greedy: P={wilcoxon(diff_s.values, zero_method='wilcox').pvalue:.3f}")

    e4 = t["e4_minimal"]
    e4["still_success"] = b(e4["still_success"])
    print("=" * 70)
    print("E4 n", len(e4), "still success", f"{e4.still_success.mean():.4f}",
          "len_orig", round(e4.len_orig.mean(), 3), "len_min", round(e4.len_min.mean(), 3),
          "reduction", round(1 - e4.len_min.sum() / e4.len_orig.sum(), 4))
    print("E4 by defect:", e4.groupby("defect")[["len_orig", "len_min"]].mean().reindex(DEFECTS).round(2).to_dict())
    print("E4 len_min dist:", e4.len_min.value_counts().sort_index().to_dict())
    print("E4 len_orig dist:", e4.len_orig.value_counts().sort_index().to_dict())
    print("E4 patterns top:", e4.pattern.value_counts().head(12).to_dict())
    print("E4 n patterns", e4.pattern.nunique())
    print("E4 pattern by defect:", e4.groupby("defect")["pattern"].apply(lambda s: s.value_counts().head(3).to_dict()).to_dict())

    e5 = t["e5_coverage"]
    print("=" * 70)
    if len(e5):
        for d in e5.defect.unique():
            s = e5[e5.defect == d]
            last = s.groupby("method")["steps"].max().min()
            fin = s[s.steps == s.steps.max()].groupby("method")["cov"].mean()
            print(f"E5 {d}: last-step cov (steps={s.steps.max()})", fin.round(1).to_dict())
            # area under curve
            auc = s.groupby(["method", "topo"])["cov"].mean()
            print("   mean cov over trace:", auc.groupby("method").mean().round(1).to_dict())

    e6 = t["e6_attribution"]
    e6["correct"] = b(e6["correct"])
    print("=" * 70)
    print("E6 n", len(e6), "by method", e6.groupby("method")["correct"].mean().round(4).to_dict())
    print(e6.pivot_table(index="method", columns="defect", values="correct")[DEFECTS].reindex(ATT).round(3).to_string())
    print("E6 counts:", e6.groupby("method")["correct"].size().to_dict())
    print("E6 confusion (counterfactual):")
    print(pd.crosstab(e6[e6.method == "counterfactual"].defect, e6[e6.method == "counterfactual"].pred).to_string())
    print("E6 anomaly types:", e6[e6.method == "counterfactual"].anom.value_counts().to_dict())

    e7 = t["e7_ablation"]
    print("=" * 70)
    print(e7.pivot_table(index=["defect"], columns="variant", values="success").round(3).to_string())
    print(e7.groupby("variant")[["success", "fid", "exact"]].mean().round(3).to_string())

    e8 = t["e8_cost"]
    print("=" * 70)
    print("E8 by method:", e8.groupby("method")["time"].agg(["mean", "max"]).round(2).to_dict())
    print("E8 by topo/m:", e8.groupby("topo")[["n", "m", "cal_time"]].mean().round(2).to_string())

    e9 = t["e9_crossdefect"]
    print("=" * 70)
    print("E9 matrix:")
    print(e9.pivot_table(index="train_defect", columns="test_defect", values="success")
          .reindex(index=DEFECTS, columns=DEFECTS).round(3).to_string())
    print("E9 mean nonzero", round(e9.success.mean(), 3))

    e10 = t["e10_outoflib"]
    print("=" * 70)
    print("E10 out-of-library:")
    print(e10.groupby("fault")[["exact", "fid", "elicit", "transfer"]].mean().round(3).to_string())
    print("E10 selected configs:", [(r.topo, r.fault, r.est_hold, r.est_w2)
                                    for r in e10.itertuples()])

    e11 = t["e11_fuzzablation"]
    print("=" * 70)
    print("E11 fuzz ablation:")
    print(e11.groupby("variant")[["success", "n_success", "n_bins"]].mean().round(3).to_string())
    print(e11.pivot_table(index="defect", columns="variant", values="success").round(3).to_string())

    # E12 primary table uses the unified verified single-trigger protocol from
    # e2_protocol.csv (ppo-all), so that Table XV and Table V share one criterion.
    # e12_seeds is retained only as the legacy twin-layer run.
    print("=" * 70)
    print("E12 PPO train-seed sensitivity (verified single-trigger, e2_protocol):")
    p = t["e2_protocol"]
    e12 = p[p.method == "ppo-all"].rename(
        columns={"search_seed": "train_seed", "single_verified": "success"})
    _cell = e12.groupby(["defect", "topo", "train_seed"])["success"].mean().reset_index()
    print(_cell.groupby("defect")["success"].agg(["mean", "std", "min", "max"]).round(3).to_string())
    print(e12.pivot_table(index="train_seed", columns="defect", values="success").round(3).to_string())
    perseed = e12.groupby("train_seed")["success"].mean()
    print("E12 per-seed means (24 instances each):",
          perseed.round(4).to_dict(), "across-seed sd=", round(float(perseed.std(ddof=1)), 4))
    for d in DEFECTS:
        s = e12[e12.defect == d]
        ps = s.groupby("train_seed")["success"].mean()
        cells = s.groupby(["topo", "train_seed"])["success"].mean()
        print(f"  {d:8s} across-seed mean={ps.mean():.3f} sd={ps.std(ddof=1):.4f} "
              f"| 30-cell instance sd={cells.std(ddof=1):.4f}")


# --------------------------------------------------------------------------- #
# Confidence intervals, paired tests and calibration-confidence diagnostics
# --------------------------------------------------------------------------- #
def wilson_ci(k, n, z=1.96):
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, run)
    return adj


def cluster_boot(diff_by_topo, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    topos = sorted(diff_by_topo)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(topos, size=len(topos), replace=True)
        means.append(float(np.concatenate([diff_by_topo[t] for t in pick]).mean()))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(means)), float(lo), float(hi)


def auroc(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def statistics(t):
    from scipy.stats import wilcoxon, binomtest
    print("=" * 70)
    print("STATISTICS: Wilson 95% CIs, paired tests, cluster bootstrap, Holm")
    e1, e2, e3, e6 = (t["e1_calibration"], t["e2_elicitation"],
                      t["e3_transfer"], t["e6_attribution"])
    e1["exact"] = b(e1["exact"])
    e6["correct"] = b(e6["correct"])
    e3["twin_success"] = b(e3["twin_success"])
    e3["true_success"] = b(e3["true_success"])

    k, n = int(e1["exact"].sum()), len(e1)
    lo, hi = wilson_ci(k, n)
    print(f"E1 exact {k}/{n}={k/n:.4f} 95%CI=[{lo:.3f},{hi:.3f}]")
    print("E1 margin/entropy by exact:",
          e1.groupby("exact")[["margin", "entropy"]].agg(["mean", "median"]).round(4).to_string())
    print("E1 AUROC(margin -> exact) =", round(auroc(e1["exact"], e1["margin"]), 4),
          "| AUROC(-entropy -> exact) =", round(auroc(e1["exact"], -e1["entropy"]), 4))

    piv = e2.pivot_table(index=["topo", "defect"], columns="method", values="success")
    pairs = [("fuzz", "random"), ("fuzz", "greedy"), ("fuzz", "ppo-all"),
             ("fuzz", "ppo-S"), ("ppo-S", "greedy"), ("ppo-all", "greedy"),
             ("ppo-L", "greedy")]
    pvals = []
    print("-- E2 paired comparisons (24 instances; cluster bootstrap by topology) --")
    for a, c in pairs:
        d = (piv[a] - piv[c]).dropna()
        by_topo = {tp: d.xs(tp, level="topo").values for tp in sorted(e1.topo.unique())}
        md, lo, hi = cluster_boot(by_topo)
        p = wilcoxon(d.values, zero_method="wilcox").pvalue
        pvals.append(p)
        print(f"  {a:8s} - {c:7s}: diff={d.mean():+.4f} "
              f"cluster95%CI=[{lo:+.4f},{hi:+.4f}] Wilcoxon P={p:.4f}")
    print("  Holm-adjusted P:", {f"{a}-{c}": round(x, 4)
                                for (a, c), x in zip(pairs, holm(pvals))})
    print("-- E2 Wilson 95% CI by method (24 instances) --")
    for m in METHODS:
        s = e2[e2.method == m]
        kk = int((s.success > 0.5).sum())
        lo, hi = wilson_ci(kk, len(s))
        print(f"  {m:8s} {kk}/{len(s)}={kk/len(s):.4f} 95%CI=[{lo:.3f},{hi:.3f}] "
              f"seed_sd={mean(s.seed_sd):.3f}")

    r = e3[e3.twin_success]
    kk, nn = int(r.true_success.sum()), len(r)
    lo, hi = wilson_ci(kk, nn)
    print(f"E3 transfer {kk}/{nn}={kk/nn:.4f} 95%CI=[{lo:.3f},{hi:.3f}]")
    ident = set(zip(e1[e1.exact].topo, e1[e1.exact].defect))
    for tag, sub in (("exactly calibrated", r[[(a, b) in ident for a, b in zip(r.topo, r.defect)]]),
                     ("non-exact", r[[(a, b) not in ident for a, b in zip(r.topo, r.defect)]])):
        kk, nn = int(sub.true_success.sum()), len(sub)
        lo, hi = wilson_ci(kk, nn)
        print(f"  {tag:20s} {kk}/{nn}={kk/nn:.4f} 95%CI=[{lo:.3f},{hi:.3f}]")
    # Calibration-confidence diagnostics (P0-5): AUROC requires a binary label,
    # so we use "all reproducible triggers on this instance transfer" and
    # additionally report Spearman rho against the continuous transfer rate.
    from scipy.stats import spearmanr
    mrg = e1.set_index(["topo", "defect"])["margin"]
    ent = e1.set_index(["topo", "defect"])["entropy"]
    tr_inst = r.groupby(["topo", "defect"])["true_success"].mean()
    common = tr_inst.index.intersection(mrg.index)
    y_bin = (tr_inst.loc[common] >= 1.0).astype(int)
    print(f"  binary label (all triggers transfer): {int(y_bin.sum())} pos / "
          f"{len(y_bin) - int(y_bin.sum())} neg of {len(y_bin)} instances")
    print("  AUROC(margin -> binary instance transfer) =",
          round(auroc(y_bin, mrg.loc[common]), 4),
          "| AUROC(-entropy -> binary) =",
          round(auroc(y_bin, -ent.loc[common]), 4))
    rho, pval = spearmanr(tr_inst.loc[common].values, mrg.loc[common].values)
    rho_e, pval_e = spearmanr(tr_inst.loc[common].values, -ent.loc[common].values)
    print(f"  Spearman rho(margin, continuous transfer) = {rho:+.4f} (P={pval:.4f})"
          f" | rho(-entropy) = {rho_e:+.4f} (P={pval_e:.4f})")
    print("  margin==0 on", int((e1["margin"] == 0).sum()), "of", len(e1),
          "instances (ties); entropy mean", round(float(e1["entropy"].mean()), 4))

    e6["idx"] = e6.groupby(["topo", "defect", "method"]).cumcount()
    sub_e6 = e6[e6.method.isin(["counterfactual", "direct"])]
    pair_e6 = sub_e6.pivot_table(index=["topo", "defect", "idx"],
                                 columns="method", values="correct")
    tab = pd.crosstab(pair_e6["counterfactual"], pair_e6["direct"])
    b01 = int(tab.loc[1.0, 0.0]) if (1.0 in tab.index and 0.0 in tab.columns) else 0
    b10 = int(tab.loc[0.0, 1.0]) if (0.0 in tab.index and 1.0 in tab.columns) else 0
    print(f"E6 McNemar counterfactual vs direct: b01={b01} b10={b10} "
          f"exact two-sided P={binomtest(min(b01, b10), b01 + b10, 0.5).pvalue:.4f}"
          if b01 + b10 else "E6 McNemar: no discordant pairs")
    for m in ATT:
        s = e6[e6.method == m]
        kk, nn = int(s.correct.sum()), len(s)
        lo, hi = wilson_ci(kk, nn)
        print(f"  E6 {m:14s} {kk}/{nn}={kk/nn:.4f} 95%CI=[{lo:.3f},{hi:.3f}]")

    e10 = t["e10_outoflib"]
    e10["default_est"] = b(e10["default_est"])
    print("-- E10 out-of-library, stratified by nearest calibration --")
    for (f, dflt), s in e10.groupby(["fault", "default_est"]):
        lo_e, hi_e = wilson_ci(int((s.elicit > 0.5).sum()), len(s))
        print(f"  {f:6s} default={str(dflt):5s} n_topo={len(s):2d} "
              f"elicit={s.elicit.mean():.3f} CI=[{lo_e:.3f},{hi_e:.3f}] "
              f"transfer={s.transfer.mean():.3f} n_repro={int(s.n_repro.sum())}")
    print("-- E10 by selected configuration --")
    print(e10.groupby(["fault", "est_hold", "est_w2"])[["elicit", "transfer", "n_repro"]]
          .agg(["mean", "count"]).round(3).to_string())
    print("-- E7 2x2 calibration ablation --")
    e7 = t["e7_ablation"]
    print(e7.pivot_table(index="variant", columns="defect", values="success").round(3).to_string())
    p7 = e7.pivot_table(index=["topo", "defect"], columns="variant", values="success")
    d7 = (p7["calibrated"] - p7["oracle"]).dropna()
    print(f"  calibrated - oracle (12 instances): diff={d7.mean():+.4f}, "
          f"Wilcoxon P={wilcoxon(d7.values, zero_method='wilcox').pvalue:.4f}, "
          f"Wilson CI(calibrated)={tuple(round(x, 3) for x in wilson_ci(int((p7['calibrated'] > 0.5).sum()), len(p7)))}")


if __name__ == "__main__":
    main()
    statistics({n: pd.read_csv(os.path.join(TAB, n + ".csv")) for n in
                ["e1_calibration", "e2_elicitation", "e3_transfer", "e6_attribution",
                 "e7_ablation", "e10_outoflib"]})
