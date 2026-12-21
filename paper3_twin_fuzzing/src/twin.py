"""Behavioural calibration of the twin from partial, multi-source observations.

The twin is not assumed to know the protocol configuration.  It searches a
library of mechanism hypotheses (split horizon, hold-down, zero-cost
advertisement, metric weights) and keeps the configuration whose predicted
route tables agree best with the observations.  Only a fraction of the nodes
is observed, which is what makes the calibration imperfect and the twin a
genuine approximation of the hidden protocol.

Calibration uses a *protocol-agnostic probe campaign*: a single pass through
the cross-modal action space (link down/up/tamper, jamming/un-jamming, route
reset/reload) applied to the hidden protocol.  The same campaign is replayed
on every candidate configuration, and candidate and observation are compared
on the route tables of the observed node subset after every round.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from world import Config, World, action_space, DEFAULT_W
from hidden import HiddenWorld


def _hidden_world(topo, cfg, target, seed):
    """The hidden reference implementation (independent of the twin engine)."""
    return HiddenWorld(topo, cfg, target, seed=seed)


def candidate_configs() -> List[Config]:
    """Mechanism library searched by the calibration."""
    out = []
    for sh in (True, False):
        for hold in (1, 2, 8):
            for za in (False, True):
                for wl in (0.0, 1.5):
                    out.append(Config(w=(1.0, wl, 0.8), split_horizon=sh,
                                      hold=hold, zero_advert=za))
    return out


def _snapshot(w: World, nodes: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray]:
    reach = np.isfinite(w.dist[nodes, d])
    nh = np.where(reach, w.nh[nodes, d], -2)
    return reach, nh


def _agreement(w: World, obs: Dict[int, Tuple[np.ndarray, np.ndarray]],
               nodes: np.ndarray, d: int) -> Tuple[int, int]:
    """(matches, total) between a world's route table and one observation."""
    reach, nh = _snapshot(w, nodes, d)
    r0, n0 = obs
    ok = (reach == r0) & ((~r0) | (nh == n0))
    return int(ok.sum()), int(len(ok))


def probe_campaign(topo, rng, frac: float = 1.0) -> List[Tuple[int, str, int]]:
    """Protocol-agnostic multi-source probe campaign.

    With ``frac == 1`` the campaign is one pass through the full action
    space: for every edge ``down -> up -> tamper -> jam -> unjam``, for every
    node ``reset -> reload``.  Smaller fractions draw a stratified random
    subset of edges and nodes (used for the sparse-calibration ablation).
    """
    m, n = topo.m, topo.n
    if frac >= 1.0:
        return action_space(topo)
    k_e = min(m, max(1, int(round(frac * m))))
    k_n = min(n, max(1, int(round(frac * n))))
    es = np.sort(rng.choice(m, size=k_e, replace=False))
    ns = np.sort(rng.choice(n, size=k_n, replace=False))
    out: List[Tuple[int, str, int]] = []
    for e in es:
        out.append((0, "down", int(e)))
        out.append((0, "up", int(e)))
        out.append((0, "tamper", int(e)))
        out.append((1, "jam", int(e)))
        out.append((1, "unjam", int(e)))
    for v in ns:
        out.append((2, "reset", int(v)))
        out.append((2, "reload", int(v)))
    return out


def calibrate(topo, cfg_true: Config, target: Tuple[int, int], seed: int = 0,
              obs_frac: float = 0.6, probe_frac: float = 1.0,
              n_probe: int = None, probe_len: int = None):
    """Return (cfg_est, exact, fidelity, candidates_scores).

    A probe campaign is applied to the hidden protocol; the twin sees the
    route tables of a random ``obs_frac`` subset of nodes after every round.
    ``probe_frac`` scales the campaign (1.0 = full single pass).
    """
    rng = np.random.default_rng(seed + 1000)
    s, d = target
    k = max(2, int(round(obs_frac * topo.n)))
    obs_nodes = np.sort(rng.choice(topo.n, size=k, replace=False))
    seq = probe_campaign(topo, rng, probe_frac)
    # hidden reference implementation (independent engine)
    true = _hidden_world(topo, cfg_true, target, seed=seed + 7)
    obs = []
    for a in seq:
        true.step(a)
        obs.append(_snapshot(true, obs_nodes, d))
    # score every candidate
    scores = []
    for cand in candidate_configs():
        w = World(topo, cand, target, seed=seed + 7)
        ok = tot = 0
        for a, o in zip(seq, obs):
            w.step(a)
            m, t = _agreement(w, o, obs_nodes, d)
            ok += m
            tot += t
        scores.append((ok / max(tot, 1), cand))
    best_score = max(x[0] for x in scores)
    # tie-break towards the default (Occam) configuration
    def dist_from_default(c: Config) -> int:
        return sum([c.split_horizon != True, c.hold != 1, c.zero_advert,
                    abs(c.w[1] - 1.5) > 1e-9])
    cands = [c for sc, c in scores if sc >= best_score - 1e-12]
    cfg_est = sorted(cands, key=dist_from_default)[0]
    # exact recovery of the four mechanism dimensions
    exact = (cfg_est.split_horizon == cfg_true.split_horizon
             and cfg_est.hold == cfg_true.hold
             and cfg_est.zero_advert == cfg_true.zero_advert
             and abs(cfg_est.w[1] - cfg_true.w[1]) < 1e-9)
    fid = fidelity(topo, cfg_est, cfg_true, target, seed=seed + 31)
    return cfg_est, exact, fid, scores


def fidelity(topo, cfg_est: Config, cfg_true: Config, target: Tuple[int, int],
             seed: int = 0, n_trace: int = 8, trace_len: int = 5) -> float:
    """Route-table agreement on held-out random perturbation traces."""
    rng = np.random.default_rng(seed + 5000)
    acts = action_space(topo)
    s, d = target
    # w1 is the tester's twin (World engine); w2 is the hidden reference
    # implementation (independent engine) -- fidelity now measures agreement
    # across two different implementations, not the same program twice.
    w1 = World(topo, cfg_est, target, seed=seed + 99)
    w2 = _hidden_world(topo, cfg_true, target, seed=seed + 99)
    ok = tot = 0
    for _ in range(n_trace):
        for _ in range(trace_len):
            a = acts[int(rng.integers(len(acts)))]
            w1.step(a)
            w2.step(a)
            r1 = np.isfinite(w1.dist[:, d])
            r2 = np.isfinite(w2.dist[:, d])
            n1 = np.where(r1, w1.nh[:, d], -2)
            n2 = np.where(r2, w2.nh[:, d], -2)
            m = (r1 == r2) & ((~r1) | (n1 == n2))
            ok += int(m.sum())
            tot += topo.n
    return ok / max(tot, 1)
