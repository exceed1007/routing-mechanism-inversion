"""Unified evaluation protocol for E2 (third-round revision).

Addresses two methodological issues found in the third-round review:

* **P0-1 (protocol asymmetry).**  Previously random and the fuzzer were scored
  by a corpus-hit rate (up to 200 candidate triggers, any one reproduces) while
  PPO and greedy were scored by a single deterministic trajectory.  All methods
  are now scored under the *same* single-trigger protocol: the shortest
  candidate discovered by a search run is replayed on each held-out evaluation
  seed.  The corpus-hit (<=200) rate is retained as a secondary sensitivity
  analysis, reported alongside the single-trigger result.
* **P0-2 (twin-layer vs verified success).**  Every replayed trigger is also
  checked on the independent hidden implementation.  ``*_verified`` requires
  the fault-specific anomaly both on the calibrated twin and on the hidden
  implementation; ``*_twin`` records the twin-layer criterion alone.

Random search, the fuzzer and every PPO variant use five search/training seeds
(0..4); greedy is deterministic.  For both corpus-producing methods the
discovered successes are deduplicated and sorted by length before selection,
so ``shortest = succs[0]`` and the corpus prefix ``succs[:200]`` follow the
same shortest-first rule as ``eval_sequences`` (E5/E11).  Search seed 0 for
random/fuzzer reproduces the original single-seed run (``seed = base``).

Usage::

    python src/eval_protocol.py --topo AttMpls
    python scripts/merge_protocol.py
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import copy

from world import Config, load_topologies, defect_config, action_space
from hidden import HiddenWorld
from twin import calibrate
from env import TwinEnv
from agents import (train_ppo, run_fuzzer, random_search_equal_budget)
from minimize import is_success
from experiments import TOPOS, DEFECTS, target_of, true_success, masks, rollout


class HiddenReplay:
    """Exact replay of ``true_success`` with a cached initial hidden state.

    Constructing ``HiddenWorld`` runs Dijkstra initialisation on every call,
    which dominates the cost of checking a corpus of candidate triggers.  This
    helper keeps the two independently written worlds alive for one evaluation
    seed and restores their initial state (including both RNG bit-generator
    states) before each candidate, so results are bit-for-bit identical to
    ``true_success`` while being an order of magnitude faster.
    """

    _FIELDS = ("t", "up", "interf", "tamper", "dist", "nh", "hold_until",
               "cost_hist", "nh_hist", "logs", "streak", "F")

    def __init__(self, tp, cfg_true, target, seed):
        self.tp = tp
        self.acts = action_space(tp)
        self.w = HiddenWorld(tp, cfg_true, target, seed=seed)
        self.r = HiddenWorld(tp, Config(), target, seed=seed)
        self.snap = [self._snapshot(o) for o in (self.w, self.r)]

    def _snapshot(self, obj):
        state = {k: copy.deepcopy(obj.__dict__[k]) for k in self._FIELDS
                 if k in obj.__dict__}
        state["__orng__"] = obj.orng.bit_generator.state
        state["__log_rng__"] = obj.log_rng.bit_generator.state
        return state

    def _restore(self, obj, snap):
        for k, v in snap.items():
            if k == "__orng__":
                obj.orng.bit_generator.state = copy.deepcopy(v)
            elif k == "__log_rng__":
                obj.log_rng.bit_generator.state = copy.deepcopy(v)
            else:
                obj.__dict__[k] = copy.deepcopy(v)

    def check(self, seq) -> bool:
        self._restore(self.w, self.snap[0])
        self._restore(self.r, self.snap[1])
        for ai in seq:
            for k in range(2):          # the environment runs two rounds per action
                x = self.w.step(self.acts[ai] if k == 0 else None)
                y = self.r.step(self.acts[ai] if k == 0 else None)
                if x and x != y:
                    return True
        return False


def greedy_rollout(env, seed, max_steps=8):
    """One-step look-ahead returning (sequence, success) on a frozen seed."""
    import copy
    env.reset(seed=seed)
    seq = []
    for _ in range(max_steps):
        best_a, best_val = 0, -1e9
        for a in range(env.n_actions):
            env2 = copy.deepcopy(env)
            _, r, done, info = env2.step(a)
            val = 5.0 if info["success"] else r
            if val > best_val:
                best_val, best_a = val, a
        seq.append(best_a)
        _, r, done, info = env.step(best_a)
        if info["success"]:
            return seq, True
        if done:
            break
    return seq, False


def evaluate_sequence_pair(env, hr: HiddenReplay, seq, seed):
    """Return (twin_ok, verified_ok) for one sequence on one evaluation seed."""
    if seq is None:
        return False, False
    twin_ok = is_success(env, seq, seed)
    if not twin_ok:
        return False, False
    return True, hr.check(seq)


def eval_corpus(env, hr: HiddenReplay, seqs, seed, max_candidates=200):
    """Return (twin_ok, verified_ok, first_seq, steps) over up to N candidates.

    ``twin_ok``: at least one candidate reproduces on the twin.
    ``verified_ok``: at least one candidate reproduces on both the twin and the
    independent hidden implementation.  Candidates are tried shortest first,
    exactly as in the published evaluation protocol.
    """
    if not seqs:
        return False, False, None, float("nan")
    first_seq, steps = None, float("nan")
    for seq in seqs[:max_candidates]:
        ok = is_success(env, seq, seed)
        if ok and first_seq is None:
            first_seq, steps = seq, len(seq)
        if ok and hr.check(seq):
            return True, True, first_seq, steps
    return first_seq is not None, False, first_seq, steps


def run_instance(out_dir: str = "results/protocol", topos_subset=None):
    from world import load_topologies
    full = load_topologies("data", names=TOPOS, seed=0)
    canonical = [tp.name for tp in full]
    topos = full if not topos_subset else [tp for tp in full if tp.name in topos_subset]
    rows = []
    for tp in topos:
        ti = canonical.index(tp.name)
        target = target_of(tp)
        for di, defect in enumerate(DEFECTS):
            base = 1000 * ti + 100 * di
            cfg_true = defect_config(defect)
            est, exact, fid_cal, _ = calibrate(tp, cfg_true, target, seed=base)
            env = TwinEnv(tp, est, Config(), target, seed=0)
            eval_seeds = [base + 1, base + 2, base + 3, base + 4]
            hidden = {es: HiddenReplay(tp, cfg_true, target, es) for es in eval_seeds}
            search_seeds = [base + 17 * k for k in range(5)]
            ppo_seeds = (0, 1, 2, 3, 4)
            ms = masks(env)

            # ---- corpus-producing methods: random, fuzzer (5 search seeds) ----
            for name in ("random", "fuzz"):
                for k, ss in enumerate(search_seeds):
                    t0 = time.time()
                    if name == "random":
                        succs, _, used = random_search_equal_budget(
                            env, budget=2880, seed=ss)
                    else:
                        _, _, succs = run_fuzzer(
                            env, budget_steps=2880, seed=ss)
                    # Both corpus-producing methods use the same shortest-first
                    # selection rule as eval_sequences (E5/E11).
                    succs = sorted({tuple(s) for s in succs}, key=len)
                    elapsed = time.time() - t0
                    shortest = succs[0] if succs else None
                    for es in eval_seeds:
                        st, sv = evaluate_sequence_pair(
                            env, hidden[es], shortest, es)
                        ct, cv, _, _ = eval_corpus(
                            env, hidden[es], succs, es)
                        rows.append(dict(
                            topo=tp.name, defect=defect, method=name,
                            search_seed=k, eval_seed=es,
                            single_twin=st, single_verified=sv,
                            corpus_twin=ct, corpus_verified=cv,
                            steps=len(shortest) if shortest and st else np.nan,
                            n_candidates=len(succs),
                            env_steps=used if name == "random" else 2880,
                            time=round(elapsed, 3)))
                    print(f"[{tp.name}/{defect}] {name} seed={k} "
                          f"n_succ={len(succs)} t={elapsed:.1f}s", flush=True)

            # ---- greedy: deterministic, single trajectory per eval seed ----
            t0 = time.time()
            for es in eval_seeds:
                seq, ok = greedy_rollout(env, es)
                st, sv = evaluate_sequence_pair(
                    env, hidden[es], seq if ok else None, es)
                rows.append(dict(
                    topo=tp.name, defect=defect, method="greedy",
                    search_seed=0, eval_seed=es,
                    single_twin=st, single_verified=sv,
                    corpus_twin=st, corpus_verified=sv,
                    steps=len(seq) if st else np.nan,
                    n_candidates=0,
                    env_steps=len(eval_seeds) * 8 * env.n_actions,
                    time=round(time.time() - t0, 3)))

            # ---- PPO variants: 5 training seeds, one greedy trajectory ----
            ppo_allowed = [("ppo-L", ms["ppo-L"]), ("ppo-P", ms["ppo-P"]),
                           ("ppo-S", ms["ppo-S"]), ("ppo-all", None)]
            for name, allowed in ppo_allowed:
                for k, ts in enumerate(ppo_seeds):
                    t0 = time.time()
                    ag = train_ppo(env, allowed=allowed, iters=60,
                                   episodes=6, seed=ts)
                    elapsed = time.time() - t0
                    for es in eval_seeds:
                        seq, ok = rollout(env, ag, es)
                        st, sv = evaluate_sequence_pair(
                            env, hidden[es], seq if ok else None, es)
                        rows.append(dict(
                            topo=tp.name, defect=defect, method=name,
                            search_seed=k, eval_seed=es,
                            single_twin=st, single_verified=sv,
                            corpus_twin=st, corpus_verified=sv,
                            steps=len(seq) if st else np.nan,
                            n_candidates=0,
                            env_steps=2880,
                            time=round(elapsed, 3)))
                print(f"[{tp.name}/{defect}] {name} 5 seeds done", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"e2_protocol_{tp.name}.csv"), index=False)
    print("WROTE", os.path.join(out_dir, f"e2_protocol_{tp.name}.csv"),
          len(df), "rows", flush=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo", default=None)
    ap.add_argument("--out", default="results/protocol")
    args = ap.parse_args()
    run_instance(args.out, [args.topo] if args.topo else None)
