"""Experiment suite for the twin-based defect elicitation study.

A single pass over 6 topologies x 4 planted defects produces every table:
E1 calibration, E2 elicitation benchmark, E3 twin-to-reality transfer,
E4 minimal triggers, E5 coverage, E6 attribution, E7 calibration ablation,
E8 cost and E9 cross-defect transfer.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from world import Config, World, action_space, defect_config
from hidden import HiddenWorld
from twin import calibrate, fidelity
from env import TwinEnv
from agents import (train_ppo, eval_policy, eval_random, eval_greedy,
                    run_fuzzer, eval_sequences, random_search_equal_budget)
from minimize import minimize_sequence, pattern_of, is_success
from attribution import attribute, replay, symptom_heuristic, direct_read

TOPOS = ["Cesnet1993", "Ibm", "Internetmci", "AttMpls", "Geant2012", "Cernet"]
DEFECTS = ["timer", "zeroadv", "nosplit", "metric"]


def target_of(tp):
    G = nx.Graph()
    G.add_nodes_from(range(tp.n))
    G.add_edges_from(tp.edges)
    D = nx.floyd_warshall_numpy(G)
    s, d = np.unravel_index(np.argmax(D), D.shape)
    return int(s), int(d)


def masks(env):
    out = {}
    for name, src in (("ppo-L", 0), ("ppo-P", 1), ("ppo-S", 2)):
        out[name] = [i for i, a in enumerate(env.actions) if a[0] == src]
    return out


def rollout(env, agent, seed, max_steps=8):
    obs = env.reset(seed=seed)
    seq = []
    for _ in range(max_steps):
        a, _, _ = agent.act(obs, greedy=True)
        seq.append(a)
        obs, r, done, info = env.step(a)
        if info["success"]:
            return seq, True
        if done:
            break
    return seq, False


def true_success(tp, cfg_true, target, seq, seed):
    """Replay a trigger on the independent hidden reference implementation.

    ``w`` is the hidden protocol (HiddenWorld engine, true configuration) and
    ``r`` its repaired reference implementation (default configuration).  A
    success requires the anomaly on the hidden protocol and not on the repair,
    so transfer is measured against a genuinely separate implementation.
    """
    acts = action_space(tp)
    w = HiddenWorld(tp, cfg_true, target, seed=seed)
    r = HiddenWorld(tp, Config(), target, seed=seed)
    for ai in seq:
        for k in range(2):          # the environment runs two rounds per action
            x = w.step(acts[ai] if k == 0 else None)
            y = r.step(acts[ai] if k == 0 else None)
            if x and x != y:
                return True
    return False


def random_curve(env, budget=2880, seed=0, every=240):
    rng = np.random.default_rng(seed)
    seen = set()
    curve = []
    steps = 0
    env.reset(seed=seed)
    while steps < budget:
        a = int(rng.integers(env.n_actions))
        _, _, done, info = env.step(a)
        steps += 1
        seen |= env.coverage()
        if done:
            env.reset(seed=seed + steps)
        if steps % every == 0:
            curve.append((steps, len(seen)))
    return curve


def _save(rows: Dict[str, list], out_dir: str, suffix: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    for name, rr in rows.items():
        if rr:
            pd.DataFrame(rr).to_csv(os.path.join(out_dir, f"{name}{suffix}.csv"),
                                    index=False)


def run_all(out_dir: str = "results/tables", iters: int = 60, episodes: int = 6,
            budget: int = 2880, suffix: str = "", verbose: bool = True,
            topos_subset=None):
    from world import load_topologies
    # Always load the canonical six topologies with the full-run RNG stream,
    # then filter in memory: a single-topology parallel worker therefore sees
    # exactly the same link features and seed bases as a full sequential run.
    full = load_topologies("data", names=TOPOS, seed=0)
    canonical = [tp.name for tp in full]
    topos = full if not topos_subset else [tp for tp in full if tp.name in topos_subset]
    rows: Dict[str, list] = {k: [] for k in
                             ["e1_calibration", "e2_elicitation", "e3_transfer",
                              "e4_minimal", "e5_coverage", "e6_attribution",
                              "e7_ablation", "e8_cost", "e9_crossdefect",
                              "e10_outoflib", "e11_fuzzablation", "e12_seeds"]}
    for tp in topos:
        ti = canonical.index(tp.name)
        target = target_of(tp)
        envs = {}
        agents = {}
        for di, defect in enumerate(DEFECTS):
            base = 1000 * ti + 100 * di
            cfg_true = defect_config(defect)
            t0 = time.time()
            est, exact, fid_cal, cand_scores = calibrate(tp, cfg_true, target, seed=base)
            cal_t = time.time() - t0
            fid_nom = fidelity(tp, Config(), cfg_true, target, seed=base + 31)
            sc = np.sort([s for s, _ in cand_scores])[::-1]
            margin = float(sc[0] - sc[1]) if len(sc) > 1 else 0.0
            prob = np.array([s for s, _ in cand_scores], dtype=float)
            prob = prob / max(prob.sum(), 1e-12)
            entropy = float(-(prob * np.log(prob + 1e-12)).sum())
            rows["e1_calibration"].append(dict(
                topo=tp.name, defect=defect, exact=bool(exact),
                fid_cal=round(fid_cal, 4), fid_nom=round(fid_nom, 4),
                cal_time=round(cal_t, 3), margin=round(margin, 5),
                entropy=round(entropy, 4)))
            env = TwinEnv(tp, est, Config(), target, seed=0)
            envs[defect] = env
            eval_seeds = [base + 1, base + 2, base + 3, base + 4]
            # --- equal-budget random search: same 2,880-step budget and
            #     success-corpus replay protocol as the coverage-guided fuzzer
            t0 = time.time()
            r_succs, r_bins, r_used = random_search_equal_budget(
                env, budget=budget, seed=base)
            r_rate, r_steps = eval_sequences(env, r_succs, eval_seeds)
            r_t = time.time() - t0
            t0 = time.time()
            g_rate, g_steps = eval_greedy(env, eval_seeds)
            g_t = time.time() - t0
            g_steps_eq = len(eval_seeds) * 8 * env.n_actions
            rows["e2_elicitation"].append(dict(topo=tp.name, defect=defect,
                                               method="random", success=round(r_rate, 3),
                                               steps=r_steps, time=round(r_t, 3),
                                               env_steps=budget, train_seeds=1,
                                               seed_sd=np.nan))
            rows["e2_elicitation"].append(dict(topo=tp.name, defect=defect,
                                               method="greedy", success=round(g_rate, 3),
                                               steps=g_steps, time=round(g_t, 3),
                                               env_steps=g_steps_eq, train_seeds=1,
                                               seed_sd=np.nan))
            # --- PPO variants: five training seeds, mean +/- sd across seeds
            ms = masks(env)
            ppo_res = {}
            TSEEDS = (0, 1, 2, 3, 4)
            for name, allowed in [("ppo-L", ms["ppo-L"]), ("ppo-P", ms["ppo-P"]),
                                  ("ppo-S", ms["ppo-S"]), ("ppo-all", None)]:
                rates, times, steps_list = [], [], []
                first_ag = None
                for ts in TSEEDS:
                    t0 = time.time()
                    ag = train_ppo(env, allowed=allowed, iters=iters,
                                   episodes=episodes, seed=ts)
                    times.append(time.time() - t0)
                    rate, steps = eval_policy(env, ag, eval_seeds)
                    rates.append(rate)
                    steps_list.append(steps)
                    if name == "ppo-all":
                        rows["e12_seeds"].append(dict(topo=tp.name, defect=defect,
                                                      train_seed=ts,
                                                      success=round(rate, 3)))
                    if ts == TSEEDS[0]:
                        first_ag = ag
                rate_m = float(np.mean(rates))
                rate_sd = float(np.std(rates, ddof=1))
                steps_m = float(np.mean(steps_list))
                tr_m = float(np.mean(times))
                ppo_res[name] = (rate_m, steps_m, first_ag, tr_m)
                rows["e2_elicitation"].append(dict(topo=tp.name, defect=defect,
                                                   method=name, success=round(rate_m, 3),
                                                   steps=round(steps_m, 3),
                                                   time=round(tr_m, 3),
                                                   env_steps=budget * len(TSEEDS),
                                                   train_seeds=len(TSEEDS),
                                                   seed_sd=round(rate_sd, 3)))
                rows["e8_cost"].append(dict(topo=tp.name, n=tp.n, m=tp.m,
                                            defect=defect, method=name,
                                            time=round(tr_m, 3), cal_time=round(cal_t, 3)))
            ag_all = ppo_res["ppo-all"][2]
            agents[defect] = (ag_all, eval_seeds)
            # --- fuzzer
            t0 = time.time()
            if defect in ("zeroadv", "metric"):
                corpus, seen, succs, curve = run_fuzzer(
                    env, budget_steps=budget, seed=base, curve_every=240)
                for (st, cv) in curve:
                    rows["e5_coverage"].append(dict(topo=tp.name, defect=defect,
                                                    method="fuzz", steps=st, cov=cv))
                for (st, cv) in random_curve(env, budget=budget, seed=base):
                    rows["e5_coverage"].append(dict(topo=tp.name, defect=defect,
                                                    method="random", steps=st, cov=cv))
            else:
                corpus, seen, succs = run_fuzzer(env, budget_steps=budget, seed=base)
            fz_t = time.time() - t0
            f_rate, f_steps = eval_sequences(env, succs, eval_seeds)
            rows["e2_elicitation"].append(dict(topo=tp.name, defect=defect,
                                               method="fuzz", success=round(f_rate, 3),
                                               steps=f_steps, time=round(fz_t, 3),
                                               env_steps=budget, train_seeds=1,
                                               seed_sd=np.nan))
            # --- sequences for E3/E4/E6
            seqs = []
            for sd in eval_seeds:
                seq, ok = rollout(env, ag_all, sd)
                if ok:
                    seqs.append(("ppo", sd, seq))
            for seq in succs[:2]:
                seqs.append(("fuzz", eval_seeds[0], seq))
            for method, sd, seq in seqs:
                if method == "fuzz":
                    # a fuzzer sequence was found on its own random seed: keep the
                    # first evaluation seed on which the trigger reproduces in the twin
                    cand_sd = next((s for s in eval_seeds if is_success(env, seq, s)), None)
                    if cand_sd is None:
                        rows["e3_transfer"].append(dict(
                            topo=tp.name, defect=defect, method=method, seed=-1,
                            twin_success=False, true_success=False))
                        continue
                    sd = cand_sd
                twin_ok = is_success(env, seq, sd)
                tr_ok = true_success(tp, cfg_true, target, seq, sd)
                rows["e3_transfer"].append(dict(
                    topo=tp.name, defect=defect, method=method, seed=sd,
                    twin_success=bool(twin_ok), true_success=bool(tr_ok)))
                mseq = minimize_sequence(env, seq, sd)
                ok_min = is_success(env, mseq, sd)
                pat = pattern_of(env, mseq)
                rows["e4_minimal"].append(dict(
                    topo=tp.name, defect=defect, method=method,
                    len_orig=len(seq), len_min=len(mseq), still_success=bool(ok_min),
                    pattern=pat))
                if ok_min:
                    mt = [env.actions[i] for i in mseq]
                    anom, _ = replay(tp, est, target, mt, sd)
                    pred, _ = attribute(tp, est, target, mt, sd)
                    pred_nom, _ = attribute(tp, Config(), target, mt, sd)
                    pred_sym = symptom_heuristic(anom)
                    pred_dir = direct_read(est)
                    rows["e6_attribution"].append(dict(
                        topo=tp.name, defect=defect, method="counterfactual",
                        pred=pred, correct=bool(pred == defect), anom=anom))
                    rows["e6_attribution"].append(dict(
                        topo=tp.name, defect=defect, method="nominal",
                        pred=pred_nom, correct=bool(pred_nom == defect), anom=anom))
                    rows["e6_attribution"].append(dict(
                        topo=tp.name, defect=defect, method="symptom",
                        pred=pred_sym, correct=bool(pred_sym == defect), anom=anom))
                    rows["e6_attribution"].append(dict(
                        topo=tp.name, defect=defect, method="direct",
                        pred=pred_dir, correct=bool(pred_dir == defect), anom=anom))
            if verbose:
                print(f"[{tp.name}/{defect}] exact={exact} fid={fid_cal:.3f} "
                      f"random={r_rate:.2f} greedy={g_rate:.2f} "
                      f"ppo-all={ppo_res['ppo-all'][0]:.2f} fuzz={f_rate:.2f}",
                      flush=True)
            # --- E7 2x2 calibration ablation: observation sparsity x probe length
            if defect in ("zeroadv", "metric"):
                def _ppo_rate(e_cfg):
                    ee = TwinEnv(tp, e_cfg, Config(), target, seed=0)
                    rr = []
                    for ts in TSEEDS:
                        aa = train_ppo(ee, allowed=None, iters=iters,
                                       episodes=episodes, seed=ts)
                        rate, _ = eval_policy(ee, aa, eval_seeds)
                        rr.append(rate)
                    return float(np.mean(rr))

                est_o30, _, _, _ = calibrate(tp, cfg_true, target,
                                             seed=base, obs_frac=0.3, probe_frac=1.0)
                est_m20, _, _, _ = calibrate(tp, cfg_true, target,
                                             seed=base, obs_frac=0.6, probe_frac=0.2)
                est_s, _, _, _ = calibrate(tp, cfg_true, target,
                                           seed=base, obs_frac=0.3, probe_frac=0.2)
                variants = [
                    ("oracle", cfg_true, _ppo_rate(cfg_true)),
                    ("calibrated", est, ppo_res["ppo-all"][0]),
                    ("obs30", est_o30, _ppo_rate(est_o30)),
                    ("motion20", est_m20, _ppo_rate(est_m20)),
                    ("sparse", est_s, _ppo_rate(est_s)),
                ]
                for variant, e_cfg, rate in variants:
                    rows["e7_ablation"].append(dict(
                        topo=tp.name, defect=defect, variant=variant,
                        success=round(rate, 3), exact=bool(e_cfg == cfg_true),
                        fid=round(fidelity(tp, e_cfg, cfg_true, target, seed=base + 31), 4)))
        # --- E9 cross-defect transfer within this topology
        for da in DEFECTS:
            ag, _ = agents[da]
            for db in DEFECTS:
                if da == db:
                    continue
                envb = envs[db]
                base_b = 1000 * ti + 100 * DEFECTS.index(db)
                rate, steps = eval_policy(envb, ag, [base_b + 1, base_b + 2, base_b + 3, base_b + 4])
                rows["e9_crossdefect"].append(dict(topo=tp.name, train_defect=da,
                                                   test_defect=db,
                                                   success=round(rate, 3), steps=steps))
        # --- E10 out-of-library faults (H=5, w2=0.7) ----------------------
        # The true mechanism is NOT in the calibration library. Calibration must
        # return the nearest candidate; we measure elicitation and transfer and
        # record which candidate was selected.
        from world import OUT_OF_LIBRARY
        for oi, odef in enumerate(["hold5", "w07"]):
            cfg_o = defect_config(odef)
            ob = 1000 * ti + 500 + oi
            est_o, exact_o, fid_o, _ = calibrate(tp, cfg_o, target, seed=ob)
            env_o = TwinEnv(tp, est_o, Config(), target, seed=0)
            ag_o = train_ppo(env_o, allowed=None, iters=iters,
                             episodes=episodes, seed=0)
            oseeds = [ob + 1, ob + 2, ob + 3, ob + 4]
            o_rate, _ = eval_policy(env_o, ag_o, oseeds)
            nrep = ntr = 0
            for sd in oseeds:
                seq, ok = rollout(env_o, ag_o, sd)
                if ok and is_success(env_o, seq, sd):
                    nrep += 1
                    if true_success(tp, cfg_o, target, seq, sd):
                        ntr += 1
            rows["e10_outoflib"].append(dict(
                topo=tp.name, fault=odef, exact=bool(exact_o), fid=round(fid_o, 4),
                est_hold=est_o.hold, est_w2=round(est_o.w[1], 2),
                default_est=bool(est_o == Config()),
                elicit=round(o_rate, 3), transfer=round(ntr / max(nrep, 1), 3),
                n_repro=nrep))
        # --- E11 fuzzer coverage-feedback ablation ------------------------
        # Compare coverage-guided retention against retention of only successful
        # sequences, on zeroadv and metric for this topology.
        for adef in ("zeroadv", "metric"):
            ab = 1000 * ti + 700 + (0 if adef == "zeroadv" else 1)
            est_a = envs[adef].cfg_twin
            for guided in (True, False):
                env_a = TwinEnv(tp, est_a, Config(), target, seed=0)
                corpus, seen, succs = run_fuzzer(
                    env_a, budget_steps=budget, seed=ab, coverage_guided=guided)
                a_rate, _ = eval_sequences(env_a, succs, [ab + 1, ab + 2, ab + 3, ab + 4])
                rows["e11_fuzzablation"].append(dict(
                    topo=tp.name, defect=adef,
                    variant="coverage" if guided else "success-only",
                    success=round(a_rate, 3), n_success=len(succs),
                    n_bins=len(seen)))
        # E12 (PPO training-seed sensitivity) is populated directly from the
        # five training seeds of ppo-all in the main benchmark above, so the
        # spread is measured on exactly the same runs that produce Table V.
        _save(rows, out_dir, suffix)
    _save(rows, out_dir, suffix)
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo", default=None,
                    help="run a single topology (for parallel execution)")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    run_all(out_dir=args.out, topos_subset=[args.topo] if args.topo else None)
