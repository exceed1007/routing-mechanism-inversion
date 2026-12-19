"""Print the aggregate tables of E1-E6 (the numbers quoted in the paper)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "tables")
pd.set_option("display.width", 220)


def _p(path):
    f = os.path.join(TAB, path)
    return pd.read_csv(f) if os.path.exists(f) else None


def e1():
    df = _p("e1_benchmark.csv")
    if df is None:
        return
    print("== E1 rows", len(df), "instances", df.groupby(["topo", "family", "seed"]).ngroups)
    print(df.groupby("method")[["acc", "acc_dec"]].agg(["mean", "median"]).round(3))
    print(df.groupby(["family", "method"])[["acc", "acc_dec"]].mean().round(3).unstack())
    sub = df[df.method == "ours"]
    print("ours err median/mean/p90", sub.err.median().round(3), sub.err.mean().round(3),
          sub.err.quantile(.9).round(3))
    lin = df[df.method == "linear-additive"]
    print("lin  err median/mean/p90", lin.err.median().round(3), lin.err.mean().round(3),
          lin.err.quantile(.9).round(3))
    print("exact", sub.exact.mean().round(3), "active", sub.active_rec.mean().round(3),
          "gat active", df[df.method == "gatv2"].active_rec.mean().round(3))
    print("size", sub["size"].agg(["mean", "median", "max"]).round(2).to_dict())
    print("time", sub["time"].agg(["mean", "median", "max"]).round(1).to_dict(),
          "gat", df[df.method == "gatv2"]["time"].mean().round(1),
          "lin", df[df.method == "linear-additive"]["time"].mean().round(1))
    print(sub.groupby("family")[["exact", "active_rec", "size", "time"]].mean().round(2))
    print("delta by family", df.groupby("family")["delta"].agg(["mean", "median", "max"]).round(3).to_dict())
    print("per topo acc", df.groupby(["topo", "method"])["acc"].mean().round(3).unstack())
    print("dec acc quantiles ours", sub.acc_dec.quantile([.1, .5, .9]).round(3).tolist(),
          "acc", sub.acc.quantile([.1, .5, .9]).round(3).tolist())
    g = sub.groupby(["topo", "family"])["acc_dec"].mean()
    print("frac (topo,family) acc_dec>=0.95:", (g >= .95).mean().round(3))
    print("err<0.05:", (sub.err < .05).mean().round(3), "lin:", (lin.err < .05).mean().round(3))
    print("hop-count acc - (1-delta):",
          (df[df.method == "hop-count"].acc - (1 - df[df.method == "hop-count"].delta)).describe().round(3).to_dict())


def e2():
    df = _p("e2_identifiability.csv")
    if df is None:
        return
    print("== E2 rows", len(df))
    print(df.groupby(["rate", "error"])[["n_dec_obs", "n_dec_total", "acc_dec", "acc", "err"]].mean().round(3))
    print(df.groupby(["family", "rate", "error"])[["acc_dec", "err"]].mean().round(3))


def e3():
    df = _p("e3_multimodal.csv")
    if df is None:
        return
    print("== E3 rows", len(df))
    print(df.groupby(["rate", "variant"])[["acc_dec", "err", "cons"]].mean().round(3))
    print(df.groupby(["family", "rate", "variant"])[["acc_dec", "err"]].mean().round(3).unstack())


def e4():
    df = _p("e4_policy.csv")
    if df is None:
        return
    print("== E4 rows", len(df))
    print(df.groupby("variant")[["cons_sym", "acc_sym", "acc_rf", "acc_tree", "gap", "detected"]]
          .mean().round(3))
    print(df.groupby(["variant", "rule_root"]).size())
    print(df[df.variant == "avoid"][["exc_precision", "exc_recall", "exc_f1", "cons_ex"]].mean().round(3))
    print(df.groupby(["topo", "variant"])[["acc_sym", "acc_rf"]].mean().round(2).unstack())


def e5():
    df = _p("e5_propagation.csv")
    if df is None:
        return
    print("== E5 rows", len(df))
    print(df.groupby(["noise", "obs_frac"])[["correct"]].mean().round(3))
    print(df.groupby(["mechanism", "noise", "obs_frac"])["correct"].mean().round(3).unstack())
    d = df.copy()
    d["derr"] = (d.delta_hat - d.delta).abs()
    print(d.groupby(["mechanism", "noise"])["derr"].agg(["mean", "median"]).round(3))
    dv = d[(d.mechanism == "dv") & d.T_hat.notna()].copy()
    dv["terr"] = (dv.T_hat - dv["T"]).abs() / dv["T"]
    print(dv.groupby("noise")["terr"].agg(["mean", "median"]).round(3))
    lim = d[(d.mechanism == "limited") & d.R_hat.notna()]
    print("R exact", (lim.R_hat == lim.R).mean().round(3))


def e6():
    df = _p("e6_simulator.csv")
    if df is None:
        return
    print("== E6 rows", len(df))
    print(df.groupby("model")[["acc_mean", "acc_min", "acc_end", "metric_err"]].mean().round(3))
    print(df.groupby(["family", "model"])[["acc_mean", "acc_min"]].mean().round(3).unstack())
    print(df.groupby(["topo", "model"])["acc_mean"].mean().round(3).unstack())
    print("mech accuracy", df.groupby("model").apply(lambda g: (g.mech == g.mech_hat).mean()).round(3).to_dict())


def e7():
    df = _p("e7_weight.csv")
    if df is None:
        return
    print("== E7 rows", len(df))
    print(df.groupby(["rate", "variant", "lam"])[["acc_dec", "err", "cons"]].mean().round(3))


if __name__ == "__main__":
    names = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]
    for n in names:
        globals()[n]()
