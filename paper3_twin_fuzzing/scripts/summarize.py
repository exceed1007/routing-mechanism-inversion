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
          "e9_crossdefect", "e10_outoflib", "e11_fuzzablation", "e12_seeds"]}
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
    # paired bootstrap CI for fuzz vs greedy success difference (E2)
    piv = e2.pivot_table(index=["topo", "defect"], columns="method", values="success")
    diff = (piv["fuzz"] - piv["greedy"]).dropna().values
    rng = np.random.default_rng(0)
    boots = np.array([np.mean(rng.choice(diff, size=len(diff), replace=True))
                      for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    from scipy.stats import wilcoxon
    print(f"E2 paired bootstrap fuzz-greedy: mean={diff.mean():.4f} "
          f"95%CI=[{lo:.4f},{hi:.4f}] P(fuzz>greedy)={np.mean(boots>0):.3f}")
    print(f"E2 paired Wilcoxon fuzz-greedy: P={wilcoxon(diff, zero_method='wilcox').pvalue:.3f}")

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

    e12 = t["e12_seeds"]
    print("=" * 70)
    print("E12 PPO train-seed sensitivity:")
    print(e12.groupby("defect")["success"].agg(["mean", "std", "min", "max"]).round(3).to_string())
    print(e12.pivot_table(index="train_seed", columns="defect", values="success").round(3).to_string())


if __name__ == "__main__":
    main()
