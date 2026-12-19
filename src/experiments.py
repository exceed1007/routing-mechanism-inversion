"""Experiment suite E1-E6 for the protocol-inversion study."""
from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import data, gat, gp, inversion, policy, propagation, simulator
from .routing import all_pairs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
TAB_DIR = os.path.join(HERE, "..", "results", "tables")
os.makedirs(TAB_DIR, exist_ok=True)

TOPO_NAMES = ["AttMpls", "BeyondTheNetwork", "BtNorthAmerica", "Cernet", "Geant2012",
              "Ibm", "Internetmci", "Iris", "LambdaNet"]          # Cesnet1993 is a tree


def topologies():
    tops = data.load_topologies(DATA_DIR)
    return [t for t in tops if t.name in TOPO_NAMES]


def instance(topo, rng, family, n_try: int = 30):
    """Draw the most decision-rich of ``n_try`` candidate instances."""
    X = topo.X["moderate"]
    best = None
    for _ in range(n_try):
        mask = data.all_masks(2)[int(rng.integers(6))]
        th = np.zeros(4)
        w = np.exp(rng.uniform(np.log(0.05), np.log(20.0), size=2))
        w[0] = 1.0
        th[list(mask)] = w
        m = data.FAMILIES[family].value(X, th)
        D, nh = all_pairs(m, topo.edges, topo.n, need_next_hop=True)
        vv, dd = np.meshgrid(np.arange(topo.n), np.arange(topo.n), indexing="ij")
        k = vv != dd
        v, d = vv[k], dd[k]
        nn = nh[v, d]
        dec = topo.hopdist[v, d] < 1 + topo.hopdist[nn, d]
        delta = float(dec.mean())
        if best is None or delta > best[0]:
            best = (delta, mask, th, m, D, nh)
    delta, mask, th, m, D, nh = best
    return {"family": family, "mask": tuple(sorted(mask)), "theta": th, "delta": delta,
            "m": m, "D": D, "nh": nh}


def decision_mask(topo, nh):
    vv, dd = np.meshgrid(np.arange(topo.n), np.arange(topo.n), indexing="ij")
    k = vv != dd
    v, d = vv[k], dd[k]
    dec = topo.hopdist[v, d] < 1 + topo.hopdist[nh[v, d], d]
    return v, d, dec


def run_gp(prob, seed: int, pop: int = 80, gens: int = 20,
           templates: bool = True, refine: bool = True):
    t0 = time.time()
    if templates:
        seeds = prob.library_seeds(top_k=14, n_draws=5, refine=refine)
        out = gp.run_gp(prob.evaluate, np.random.default_rng(seed), n_vars=4,
                        pop_size=pop, gens=gens, seed=True, seeds=seeds,
                        refine_fn=(prob.refine if refine else None))
    else:
        out = gp.run_gp(prob.evaluate, np.random.default_rng(seed), n_vars=4,
                        pop_size=pop, gens=gens, seed=False,
                        refine_fn=(prob.refine if refine else None))
    return out, time.time() - t0


def vars_of(tree) -> set:
    out = set()
    for p in gp.paths(tree):
        t = gp.get_at(tree, p)
        if t[0] == "x":
            out.add(t[1])
    return out


def _acc(prob, nh_pred, inst, topo, v, d, dec):
    a_all = prob.accuracy(nh_pred, inst["D"], inst["m"], v, d)
    a_dec = prob.accuracy(nh_pred, inst["D"], inst["m"], v[dec], d[dec])
    return a_all, a_dec




def hop_next_hop(topo):
    n = topo.n
    nb = policy.neighbour_lists(n, topo.edges)
    nh = np.zeros((n, n), dtype=int)
    for v in range(n):
        for d in range(n):
            if v == d:
                nh[v, d] = v
                continue
            cands = [u for u, _ in nb[v]]
            nh[v, d] = min(cands, key=lambda u: topo.hopdist[u, d])
    return nh


# --------------------------------------------------------------------------- #
# E1  inversion benchmark
# --------------------------------------------------------------------------- #
def e1(seed: int = 0, n_seeds: int = 2, rate: float = 0.5, out_name: str = "e1_benchmark"):
    rows = []
    tops = topologies()
    for ti, topo in enumerate(tops):
        for fi, fam in enumerate(data.FAMILIES):
            for s in range(n_seeds):
                rng = np.random.default_rng(1000 * seed + 100 * ti + 10 * fi + s)
                inst = instance(topo, rng, fam)
                X = topo.X["moderate"]
                v, d, dec = decision_mask(topo, inst["nh"])
                obs = data.sample_observations(inst["nh"], rate, 0.0, rng)
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                # hop count
                nh_hop = hop_next_hop(topo)
                a_all, a_dec = _acc(prob, nh_hop, inst, topo, v, d, dec)
                rows.append(dict(exp="e1", topo=topo.name, n=topo.n, m=topo.m, family=fam,
                                 seed=s, delta=inst["delta"], method="hop-count",
                                 acc=a_all, acc_dec=a_dec, cons=np.nan, err=np.nan,
                                 exact=0.0, active_rec=0.0, size=np.nan, time=0.0))
                # linear additive fit
                t0 = time.time()
                w, m_lin, cons_lin = inversion.fit_linear(prob, np.random.default_rng(7))
                nh_lin = prob.next_hop(m_lin)
                a_all, a_dec = _acc(prob, nh_lin, inst, topo, v, d, dec)
                rows.append(dict(exp="e1", topo=topo.name, n=topo.n, m=topo.m, family=fam,
                                 seed=s, delta=inst["delta"], method="linear-additive",
                                 acc=a_all, acc_dec=a_dec, cons=cons_lin,
                                 err=inversion.metric_error(m_lin, inst["m"]), exact=0.0,
                                 active_rec=0.0, size=4.0, time=time.time() - t0))
                # GAT
                t0 = time.time()
                net, loss = gat.train_gat(topo.n, topo.edges, X, obs, epochs=220, seed=s)
                nh_g, attr, alpha = gat.gat_predict(net, X)
                a_all, a_dec = _acc(prob, nh_g, inst, topo, v, d, dec)
                top2 = set(np.argsort(-attr)[:2].tolist())
                rows.append(dict(exp="e1", topo=topo.name, n=topo.n, m=topo.m, family=fam,
                                 seed=s, delta=inst["delta"], method="gatv2",
                                 acc=a_all, acc_dec=a_dec, cons=np.nan, err=np.nan,
                                 exact=0.0, active_rec=float(top2 == set(inst["mask"])),
                                 size=np.nan, time=time.time() - t0))
                # ours
                out, dt = run_gp(prob, seed=17 + s)
                mh = prob.metric(out["simple"])
                nh_h = prob.next_hop(mh)
                a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                err = inversion.metric_error(mh, inst["m"])
                rows.append(dict(exp="e1", topo=topo.name, n=topo.n, m=topo.m, family=fam,
                                 seed=s, delta=inst["delta"], method="ours",
                                 acc=a_all, acc_dec=a_dec, cons=out["simple_score"],
                                 err=err, exact=float(err < 0.02),
                                 active_rec=float(vars_of(out["simple"]) == set(inst["mask"])),
                                 size=float(out["simple_size"]), time=dt))
                print(f"  E1 {topo.name:16s} {fam[:9]:9s} s{s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, out_name + ".csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E2  observation rate and reporting errors
# --------------------------------------------------------------------------- #
def e2(seed: int = 0):
    rows = []
    tops = topologies()[:4]
    for ti, topo in enumerate(tops):
        for fi, fam in enumerate(["additive-linear", "power-law"]):
            rng = np.random.default_rng(2000 + 100 * ti + 10 * fi)
            inst = instance(topo, rng, fam)
            X = topo.X["moderate"]
            v, d, dec = decision_mask(topo, inst["nh"])
            for rate, err in [(0.10, 0.0), (0.25, 0.0), (0.50, 0.0), (1.00, 0.0),
                              (0.25, 0.05), (0.25, 0.10)]:
                obs = data.sample_observations(inst["nh"], rate, err, rng)
                nn_obs = inst["nh"][obs.v, obs.d]
                n_dec_obs = int((topo.hopdist[obs.v, obs.d] <
                                 1 + topo.hopdist[nn_obs, obs.d]).sum())
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                out, dt = run_gp(prob, seed=31)
                mh = prob.metric(out["simple"])
                nh_h = prob.next_hop(mh)
                a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                rows.append(dict(exp="e2", topo=topo.name, family=fam, rate=rate, error=err,
                                 n_obs=len(obs), n_dec_obs=n_dec_obs,
                                 n_dec_total=int(dec.sum()), delta=inst["delta"],
                                 acc=a_all, acc_dec=a_dec, cons=out["simple_score"],
                                 err=inversion.metric_error(mh, inst["m"]), time=dt))
                print(f"  E2 {topo.name:14s} {fam[:9]:9s} r={rate} e={err} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e2_identifiability.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E3  multimodal constraints
# --------------------------------------------------------------------------- #
def _constraints(topo, inst, rng, p_phys: float = 0.2, p_sem: float = 0.2,
                 sigma: float = 0.05, outlier_frac: float = 0.0):
    """Physical measurements and semantic threshold labels on subsets of links."""
    m = inst["m"]
    idx = rng.permutation(topo.m)
    n_phys = max(3, int(p_phys * topo.m))
    n_sem = max(3, int(p_sem * topo.m))
    phys_idx = np.sort(idx[:n_phys])
    phys_y = m[phys_idx] * (1.0 + rng.normal(0.0, sigma, size=n_phys))
    if outlier_frac > 0:
        k = max(1, int(round(outlier_frac * n_phys)))
        j = rng.choice(n_phys, size=k, replace=False)
        phys_y[j] *= rng.uniform(5.0, 20.0, size=k)
    sem_idx = np.sort(idx[n_phys: n_phys + n_sem])
    thr = float(np.median(m[sem_idx]))
    hi = sem_idx[m[sem_idx] > thr]
    lo = sem_idx[m[sem_idx] <= thr]
    return inversion.Constraints(phys_idx=phys_idx, phys_y=phys_y, sem_hi=hi, sem_lo=lo)


def e3(seed: int = 0, rate_list=(0.10, 0.25)):
    rows = []
    tops = topologies()[:4]
    for ti, topo in enumerate(tops):
        for s in range(2):
            rng = np.random.default_rng(3000 + 100 * ti + s)
            fam = "additive-linear"
            inst = instance(topo, rng, fam)
            X = topo.X["moderate"]
            v, d, dec = decision_mask(topo, inst["nh"])
            cons = _constraints(topo, inst, rng)
            for rate in rate_list:
                obs = data.sample_observations(inst["nh"], rate, 0.0, rng)
                for variant in ("struct", "phys", "sem", "both"):
                    c = {"struct": None,
                         "phys": inversion.Constraints(phys_idx=cons.phys_idx, phys_y=cons.phys_y),
                         "sem": inversion.Constraints(sem_hi=cons.sem_hi, sem_lo=cons.sem_lo),
                         "both": cons}[variant]
                    prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs, constraints=c)
                    out, dt = run_gp(prob, seed=41)
                    mh = prob.metric(out["simple"])
                    nh_h = prob.next_hop(mh)
                    a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                    rows.append(dict(exp="e3", topo=topo.name, family=fam, seed=s, rate=rate,
                                     variant=variant, acc=a_all, acc_dec=a_dec,
                                     err=inversion.metric_error(mh, inst["m"]),
                                     cons=out["simple_score"], time=dt))
                    print(f"  E3 {topo.name:14s} s{s} r={rate} {variant} done", flush=True)
                # pointwise SR baseline on the physical measurements only
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs,
                                                constraints=inversion.Constraints(
                                                    phys_idx=cons.phys_idx, phys_y=cons.phys_y))
                t0 = time.time()
                tree, m_pw, _ = inversion.pointwise_gp(prob, np.random.default_rng(51), pop_size=120, gens=25)
                nh_pw = prob.next_hop(m_pw)
                a_all, a_dec = _acc(prob, nh_pw, inst, topo, v, d, dec)
                rows.append(dict(exp="e3", topo=topo.name, family=fam, seed=s, rate=rate,
                                 variant="pointwise-sr", acc=a_all, acc_dec=a_dec,
                                 err=inversion.metric_error(m_pw, inst["m"]),
                                 cons=prob.consistency_of(m_pw), time=time.time() - t0))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e3_multimodal.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E4  selection-strategy variants
# --------------------------------------------------------------------------- #
FEAT_NAMES = ["rank_m", "rank_snr", "rank_hop", "rank_deg", "is_min_m",
              "is_max_snr", "is_min_hop", "rank_m_snr", "rank_m_hop"]


def e4(seed: int = 0):
    rows = []
    tops = topologies()[:4]
    variants = ["sp", "ecmp", "lp_snr", "hop", "avoid"]
    for ti, topo in enumerate(tops):
        for s in range(2):
            rng = np.random.default_rng(4000 + 100 * ti + s)
            inst = instance(topo, rng, "additive-linear")
            X = topo.X["moderate"]
            m = inst["m"]
            for var in variants:
                nh_v, D_v, info = policy.variant_routing(topo, m, var, rng)
                valid = policy.valid_sets(topo, m, var, D_v, info)
                if var == "ecmp":
                    obs = policy.observe_ecmp(D_v, m, topo.edges, topo.n, 0.5, rng)
                else:
                    obs = data.sample_observations(nh_v, 0.5, 0.0, rng)
                vv, dd = np.meshgrid(np.arange(topo.n), np.arange(topo.n), indexing="ij")
                k = vv != dd
                v, d = vv[k], dd[k]
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                out, dt = run_gp(prob, seed=61)
                mh = prob.metric(out["simple"])
                nh_h = prob.next_hop(mh)
                acc_sym = float(valid[nh_h[v, d], v, d].mean())
                # black-box rule learner (random forest) on the same candidate features
                rf, nh_rf = policy.fit_rule_forest(topo, mh, obs)
                acc_rf = float(valid[nh_rf[v, d], v, d].mean())
                # interpretable distillation
                tree, nh_tree = policy.fit_rule_tree(topo, mh, obs, max_depth=3)
                acc_tree = float(valid[nh_tree[v, d], v, d].mean())
                root = FEAT_NAMES[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else "none"
                rec = dict(exp="e4", topo=topo.name, seed=s, variant=var, delta=inst["delta"],
                           cons_sym=out["simple_score"], acc_sym=acc_sym, acc_rf=acc_rf,
                           acc_tree=acc_tree, gap=acc_rf - acc_sym,
                           detected=float((out["simple_score"] < 0.98) or (acc_rf - acc_sym > 0.05)),
                           rule_root=root)
                if var == "avoid":
                    forb, cons_ex, keep = policy.exception_learning(topo, prob, mh)
                    true_forb = info["forbidden"]
                    tp = len(forb & true_forb)
                    rec["exc_precision"] = tp / max(len(forb), 1)
                    rec["exc_recall"] = tp / max(len(true_forb), 1)
                    rec["exc_f1"] = 2 * tp / max(len(forb) + len(true_forb), 1)
                    rec["cons_ex"] = cons_ex
                rows.append(rec)
                print(f"  E4 {topo.name:14s} s{s} {var:7s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e4_policy.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E7  sensitivity to the constraint weight
# --------------------------------------------------------------------------- #
def e7(seed: int = 0, rates=(0.10, 0.25), lams=(0.0, 0.05, 0.1, 0.3, 1.0, 3.0), n_seeds: int = 4):
    rows = []
    tops = topologies()[:2]
    for ti, topo in enumerate(tops):
        for s in range(n_seeds):
            rng = np.random.default_rng(7000 + 100 * ti + s)
            inst = instance(topo, rng, "additive-linear")
            cons = _constraints(topo, inst, rng)
            X = topo.X["moderate"]
            v, d, dec = decision_mask(topo, inst["nh"])
            for rate in rates:
                obs = data.sample_observations(inst["nh"], rate, 0.0, rng)
                for lam in lams:
                    for variant in ("phys", "both"):
                        c = (inversion.Constraints(phys_idx=cons.phys_idx, phys_y=cons.phys_y)
                             if variant == "phys" else cons)
                        prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs, constraints=c,
                                                        lam_phys=lam, lam_sem=lam)
                        out, dt = run_gp(prob, seed=91 + s)
                        mh = prob.metric(out["simple"])
                        nh_h = prob.next_hop(mh)
                        a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                        rows.append(dict(exp="e7", topo=topo.name, seed=s, rate=rate, lam=lam,
                                         variant=variant, acc=a_all, acc_dec=a_dec,
                                         err=inversion.metric_error(mh, inst["m"]),
                                         cons=out["simple_score"], time=dt))
                        print(f"  E7 {topo.name:14s} s{s} r={rate} lam={lam} {variant} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e7_weight.csv"), index=False)
    return df


def e1_rep(seed: int = 0, n_seeds: int = 2, reps=(0, 100, 200, 300, 400),
           out_name: str = "e1_repeats"):
    """Repeat the symbolic search of E1 under several search seeds (same instances)."""
    rows = []
    tops = topologies()
    for ti, topo in enumerate(tops):
        for fi, fam in enumerate(data.FAMILIES):
            for s in range(n_seeds):
                rng = np.random.default_rng(1000 * seed + 100 * ti + 10 * fi + s)
                inst = instance(topo, rng, fam)
                X = topo.X["moderate"]
                v, d, dec = decision_mask(topo, inst["nh"])
                obs = data.sample_observations(inst["nh"], 0.5, 0.0, rng)
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                for k, off in enumerate(reps):
                    out, dt = run_gp(prob, seed=17 + s + off)
                    mh = prob.metric(out["simple"])
                    nh_h = prob.next_hop(mh)
                    a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                    err = inversion.metric_error(mh, inst["m"])
                    rows.append(dict(exp="e1r", topo=topo.name, family=fam, seed=s, rep=k,
                                     delta=inst["delta"], method="ours", acc=a_all,
                                     acc_dec=a_dec, cons=out["simple_score"], err=err,
                                     exact=float(err < 0.02),
                                     active_rec=float(vars_of(out["simple"]) == set(inst["mask"])),
                                     size=float(out["simple_size"]), time=dt))
                    print(f"  E1rep {topo.name:14s} {fam[:9]:9s} s{s} r{k} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, out_name + ".csv"), index=False)
    return df


def e7b(seed: int = 0, rates=(0.10, 0.25), ws=(0.1, 0.3, 1.0, 3.0), n_seeds: int = 2):
    """Sensitivity of the inversion to the slack weight w."""
    rows = []
    for ti, topo in enumerate(topologies()[:2]):
        for s in range(n_seeds):
            rng = np.random.default_rng(7100 + 100 * ti + s)
            inst = instance(topo, rng, "additive-linear")
            X = topo.X["moderate"]
            v, d, dec = decision_mask(topo, inst["nh"])
            for rate in rates:
                obs = data.sample_observations(inst["nh"], rate, 0.0, rng)
                for w in ws:
                    prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs, slack_weight=w)
                    out, dt = run_gp(prob, seed=93)
                    mh = prob.metric(out["simple"])
                    nh_h = prob.next_hop(mh)
                    a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                    rows.append(dict(exp="e7b", topo=topo.name, seed=s, rate=rate, w=w,
                                     acc=a_all, acc_dec=a_dec, cons=out["simple_score"],
                                     err=inversion.metric_error(mh, inst["m"]), time=dt))
                    print(f"  E7b {topo.name:14s} s{s} r={rate} w={w} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e7_slack.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E8  ablation of template seeds and constant refinement (vanilla GP baseline)
# --------------------------------------------------------------------------- #
def e8(seed: int = 0, n_seeds: int = 4):
    rows = []
    tops = topologies()[:4]
    cells = [(True, True, "template+refine"), (True, False, "template-only"),
             (False, True, "random+refine"), (False, False, "vanilla-gp")]
    for ti, topo in enumerate(tops):
        for fi, fam in enumerate(["additive-linear", "power-law"]):
            for s in range(n_seeds):
                rng = np.random.default_rng(8000 + 100 * ti + 10 * fi + s)
                inst = instance(topo, rng, fam)
                X = topo.X["moderate"]
                v, d, dec = decision_mask(topo, inst["nh"])
                obs = data.sample_observations(inst["nh"], 0.5, 0.0, rng)
                for templates, refine, name in cells:
                    prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                    out, dt = run_gp(prob, seed=17 + s, templates=templates, refine=refine)
                    mh = prob.metric(out["simple"])
                    nh_h = prob.next_hop(mh)
                    a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                    err = inversion.metric_error(mh, inst["m"])
                    rows.append(dict(exp="e8", topo=topo.name, family=fam, seed=s,
                                     delta=inst["delta"], method=name,
                                     templates=int(templates), refine=int(refine),
                                     acc=a_all, acc_dec=a_dec, cons=out["simple_score"],
                                     err=err, exact=float(err < 0.02),
                                     size=float(out["simple_size"]), time=dt))
                    print(f"  E8 {topo.name:14s} {fam[:9]:9s} s{s} {name:15s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e8_ablation.csv"), index=False)
    return df


def e8full(seed: int = 0, n_seeds: int = 2):
    """Vanilla GP (PySR-style random init, no templates, no refinement) on all 72 E1 instances."""
    rows = []
    for ti, topo in enumerate(topologies()):
        for fi, fam in enumerate(data.FAMILIES):
            for s in range(n_seeds):
                rng = np.random.default_rng(1000 * seed + 100 * ti + 10 * fi + s)
                inst = instance(topo, rng, fam)
                X = topo.X["moderate"]
                v, d, dec = decision_mask(topo, inst["nh"])
                obs = data.sample_observations(inst["nh"], 0.5, 0.0, rng)
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                out, dt = run_gp(prob, seed=17 + s, templates=False, refine=False)
                mh = prob.metric(out["simple"])
                nh_h = prob.next_hop(mh)
                a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                err = inversion.metric_error(mh, inst["m"])
                rows.append(dict(exp="e8full", topo=topo.name, n=topo.n, m=topo.m,
                                 family=fam, seed=s, delta=inst["delta"],
                                 method="vanilla-gp", acc=a_all, acc_dec=a_dec,
                                 cons=out["simple_score"], err=err,
                                 exact=float(err < 0.02),
                                 active_rec=float(vars_of(out["simple"]) == set(inst["mask"])),
                                 size=float(out["simple_size"]), time=dt))
                print(f"  E8full {topo.name:16s} {fam[:9]:9s} s{s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e8_vanilla_full.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E9  robustness: out-of-family metric and mis-reported physical readings
# --------------------------------------------------------------------------- #
def _of_instance(topo, rng, variant: str):
    X = topo.X["moderate"]
    best = None
    for _ in range(30):
        mask = rng.choice(4, size=int(rng.integers(2, 4)), replace=False)
        w = np.exp(rng.uniform(np.log(0.05), np.log(20.0), size=4))
        m = np.zeros(len(X))
        if 0 in mask:
            m += w[0] * X[:, 0]
        if 1 in mask:
            m += w[1] * X[:, 0] * X[:, 2]
        if 2 in mask:
            m += w[2] * (1.0 - X[:, 3])
        if 3 in mask:
            if variant == "exp":
                m += w[3] * np.exp(1.5 * X[:, 2])
            else:
                m += w[3] * np.sqrt(np.clip(X[:, 1], 0.0, None))
        if (1 not in mask) and (2 not in mask):
            m += 0.1
        m = m + 1e-3
        D, nh = all_pairs(m, topo.edges, topo.n, need_next_hop=True)
        v, d, dec = decision_mask(topo, nh)
        delta = float(dec.mean())
        if best is None or delta > best[0]:
            best = (delta, m, D, nh)
    delta, m, D, nh = best
    return {"family": "out-of-family", "mask": (), "theta": None, "delta": delta,
            "m": m, "D": D, "nh": nh}


def e9(seed: int = 0, n_seeds: int = 4):
    rows = []
    tops = topologies()[:4]
    # (a) metrics outside Table I: one inside the grammar, one outside it
    for variant, label in (("sqrt", "out-of-family"), ("exp", "out-of-grammar")):
        for ti, topo in enumerate(tops):
            for s in range(n_seeds):
                rng = np.random.default_rng(9000 + 100 * ti + s)
                inst = _of_instance(topo, rng, variant)
                X = topo.X["moderate"]
                v, d, dec = decision_mask(topo, inst["nh"])
                obs = data.sample_observations(inst["nh"], 0.5, 0.0, rng)
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                out, dt = run_gp(prob, seed=111 + s)
                mh = prob.metric(out["simple"])
                nh_h = prob.next_hop(mh)
                a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                rows.append(dict(exp="e9", topo=topo.name, seed=s, setting=label,
                                 delta=inst["delta"], acc=a_all, acc_dec=a_dec,
                                 cons=out["simple_score"],
                                 err=inversion.metric_error(mh, inst["m"]), time=dt))
                print(f"  E9 {topo.name:14s} s{s} {label} done", flush=True)
    # (b) mis-reported physical readings: 10% gross outliers, with/without truncation
    for ti, topo in enumerate(tops):
        for s in range(n_seeds):
            rng = np.random.default_rng(9100 + 100 * ti + s)
            inst = instance(topo, rng, "additive-linear")
            X = topo.X["moderate"]
            v, d, dec = decision_mask(topo, inst["nh"])
            obs = data.sample_observations(inst["nh"], 0.25, 0.0, rng)
            base = _constraints(topo, inst, rng, p_phys=0.2, p_sem=0.0, outlier_frac=0.0)
            # corrupt the same readings: 10% of them multiplied by 5-20
            r2 = np.random.default_rng(9200 + 100 * ti + s)
            n_phys = len(base.phys_idx)
            k = max(1, int(round(0.10 * n_phys)))
            j = r2.choice(n_phys, size=k, replace=False)
            y_out = base.phys_y.copy()
            y_out[j] *= r2.uniform(5.0, 20.0, size=k)
            settings = [("phys-clean", base.phys_y, True),
                        ("phys-outlier10", y_out, True),
                        ("phys-outlier10-notrunc", y_out, False)]
            for name, yv, trunc in settings:
                cc = inversion.Constraints(phys_idx=base.phys_idx, phys_y=yv)
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs, constraints=cc,
                                                phys_truncate=trunc)
                out, dt = run_gp(prob, seed=121 + s)
                mh = prob.metric(out["simple"])
                nh_h = prob.next_hop(mh)
                a_all, a_dec = _acc(prob, nh_h, inst, topo, v, d, dec)
                rows.append(dict(exp="e9", topo=topo.name, seed=s, setting=name,
                                 delta=inst["delta"], acc=a_all, acc_dec=a_dec,
                                 cons=out["simple_score"],
                                 err=inversion.metric_error(mh, inst["m"]), time=dt))
                print(f"  E9 {topo.name:14s} s{s} {name} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e9_robustness.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E5  propagation mechanism and timers
# --------------------------------------------------------------------------- #
def e5(seed: int = 0, reps: int = 8):
    rows = []
    tops = topologies()
    for ti, topo in enumerate(tops):
        for mech in ("flood", "dv", "limited"):
            for noise in (0.0, 1.5):
                for obs_frac in (1.0, 0.6):
                    for r in range(reps):
                        rng = np.random.default_rng(5000 + 1000 * ti + 100 * r + (0 if noise == 0 else 7))
                        params = {"delta": float(rng.uniform(3.0, 8.0)), "jitter": 0.8}
                        if mech == "dv":
                            params["T"] = float(rng.choice([12.0, 17.5, 24.0, 33.0]))
                        if mech == "limited":
                            params["R"] = int(rng.integers(2, 4))
                        origin = int(rng.integers(topo.n))
                        times = propagation.simulate(topo, mech, params, origin, rng)
                        times = times + rng.normal(0.0, noise, topo.n)
                        obs = rng.random(topo.n) < obs_frac
                        obs[origin] = True
                        est = propagation.infer(topo, times, obs)
                        rec = dict(exp="e5", topo=topo.name, mechanism=mech, noise=noise,
                                   obs_frac=obs_frac, delta=params["delta"],
                                   delta_hat=est["delta"],
                                   T=params.get("T", np.nan), T_hat=est["T"],
                                   R=params.get("R", np.nan), R_hat=est["R"],
                                   mech_hat=est["mechanism"], bic_gap=est["bic_gap"],
                                   truncated=float(est["truncated"]),
                                   correct=float(est["mechanism"] == mech))
                        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e5_propagation.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# E6  equivalent simulator: trajectory accuracy and error decomposition
# --------------------------------------------------------------------------- #
def e6(seed: int = 0):
    rows = []
    tops = topologies()[:4]
    query_times = np.arange(0.0, 420.0, 5.0)
    for ti, topo in enumerate(tops):
        for fam in ("additive-linear", "power-law", "composite-utilisation"):
            rng = np.random.default_rng(6000 + 100 * ti + 7 * list(data.FAMILIES).index(fam))
            inst = instance(topo, rng, fam)
            X = topo.X["moderate"]
            obs = data.sample_observations(inst["nh"], 0.5, 0.0, rng)
            prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
            out, dt = run_gp(prob, seed=71)
            mh = prob.metric(out["simple"])
            # true timers, then timers inferred from an observed propagation trace
            mech = "dv" if ti % 2 == 0 else "flood"
            true_params = {"delta": 4.3, "jitter": 0.8}
            if mech == "dv":
                true_params["T"] = 21.0
            origin = 0
            times = propagation.simulate(topo, mech, true_params, origin, rng)
            times_obs = times + rng.normal(0.0, 1.5, topo.n)
            obs_mask = rng.random(topo.n) < 0.6
            obs_mask[origin] = True
            est = propagation.infer(topo, times_obs, obs_mask)
            hat_params = {"delta": float(est["delta"]), "jitter": 0.8}
            if est["mechanism"] == "dv":
                hat_params["T"] = float(est["T"])
            hat_mech = est["mechanism"]
            # events: three link failures, distinct edges
            ev_edges = rng.choice(topo.m, size=3, replace=False)
            events = [{"t": 100.0, "edge": int(ev_edges[0]), "up": False},
                      {"t": 220.0, "edge": int(ev_edges[1]), "up": False},
                      {"t": 340.0, "edge": int(ev_edges[2]), "up": False}]
            vv, dd = np.meshgrid(np.arange(topo.n), np.arange(topo.n), indexing="ij")
            k = vv != dd
            v, d = vv[k], dd[k]
            snap_t, sidx_t, Ds_t, Ms_t = simulator.snapshots(topo, inst["m"], mech, true_params,
                                                             events, query_times, np.random.default_rng(1))
            combos = {"inferred": (mh, hat_mech, hat_params),
                      "true-metric": (inst["m"], hat_mech, hat_params),
                      "true-timers": (mh, mech, true_params),
                      "oracle": (inst["m"], mech, true_params)}
            # static baseline: routing table frozen at the initial snapshot
            snap_static = np.repeat(snap_t[:1], len(query_times), axis=0)
            acc_static = simulator.trajectory_accuracy(topo, snap_static, sidx_t, Ds_t, Ms_t, v, d)
            rows.append(dict(exp="e6", topo=topo.name, family=fam, model="static",
                             mech=mech, mech_hat=hat_mech, delta=true_params["delta"],
                             delta_hat=est["delta"], T=true_params.get("T", np.nan),
                             T_hat=est["T"], acc_mean=float(acc_static.mean()),
                             acc_min=float(acc_static.min()), acc_end=float(acc_static[-1]),
                             metric_err=inversion.metric_error(mh, inst["m"])))
            for name, (mm, mk, mp) in combos.items():
                snap, _, _, _ = simulator.snapshots(topo, mm, mk, mp, events, query_times,
                                                    np.random.default_rng(1))
                acc = simulator.trajectory_accuracy(topo, snap, sidx_t, Ds_t, Ms_t, v, d)
                rows.append(dict(exp="e6", topo=topo.name, family=fam, model=name,
                                 mech=mech, mech_hat=hat_mech, delta=true_params["delta"],
                                 delta_hat=est["delta"], T=true_params.get("T", np.nan),
                                 T_hat=est["T"], acc_mean=float(acc.mean()),
                                 acc_min=float(acc.min()), acc_end=float(acc[-1]),
                                 metric_err=inversion.metric_error(mh, inst["m"])))
            print(f"  E6 {topo.name:14s} {fam[:9]:9s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB_DIR, "e6_simulator.csv"), index=False)
    return df
