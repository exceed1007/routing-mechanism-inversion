"""Reinforcement-learning environment around the twin.

An episode is a short sequence of perturbation actions.  The environment runs
the calibrated twin and a *repaired* copy of it (the default configuration)
in lockstep on the same action sequence; a success is a persistent anomaly
that appears in the twin but not in the repaired copy, i.e. an anomaly that is
specifically enabled by the hidden defect.
"""
from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import numpy as np

from world import Config, World, action_space


class TwinEnv:
    def __init__(self, topo, cfg_twin: Config, cfg_repair: Config,
                 target: Tuple[int, int], max_steps: int = 8,
                 rounds_per_step: int = 2, mask: Optional[List[int]] = None,
                 seed: int = 0):
        self.topo = topo
        self.cfg_twin = cfg_twin
        self.cfg_repair = cfg_repair
        self.target = target
        self.max_steps = max_steps
        self.rounds_per_step = rounds_per_step
        self.actions = action_space(topo)
        self.mask = mask if mask is not None else list(range(len(self.actions)))
        self.seed = seed
        self.reset(seed)

    # -- lifecycle ---------------------------------------------------------
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.seed = seed
        self.w = World(self.topo, self.cfg_twin, self.target, seed=self.seed)
        self.r = World(self.topo, self.cfg_repair, self.target, seed=self.seed)
        self.steps = 0
        self.done = False
        self.success = False
        self.anom_type = ""
        self.last_source = -1
        return self.obs()

    def step(self, a_idx: int):
        a = self.actions[a_idx]
        self.last_source = a[0]
        w_an = r_an = ""
        for k in range(self.rounds_per_step):
            w_an = self.w.step(a if k == 0 else None)
            r_an = self.r.step(a if k == 0 else None)
            if w_an and w_an != r_an:
                self.success = True
                self.anom_type = w_an
                break
        self.steps += 1
        if self.success:
            self.done = True
        if self.steps >= self.max_steps:
            self.done = True
        reward = 1.0 if self.success else 0.1 * (self.w.anomaly_score()
                                                 - self.r.anomaly_score()) - 0.02
        return self.obs(), reward, self.done, {"success": self.success,
                                               "type": self.anom_type}

    # -- observation -------------------------------------------------------
    def _hop(self, w: World, v: int) -> int:
        d = self.target[1]
        h = 0
        seen = {v}
        u = v
        while u != d and h <= self.topo.n:
            nxt = int(w.nh[u, d])
            if nxt < 0 or nxt in seen:
                break
            seen.add(nxt)
            u = nxt
            h += 1
        return h

    def obs(self) -> np.ndarray:
        w, topo = self.w, self.topo
        m, n = topo.m, topo.n
        d = self.target[1]
        cost = w.edge_cost()
        cost = np.where(np.isfinite(cost), np.clip(cost / 10.0, 0, 2), 2.0)
        fe = np.stack([w.up.astype(float), cost, w.interf,
                       np.clip(w.F[:, 1] * 10.0, 0, 3), w.tamper,
                       np.zeros(m)], axis=1)
        # last edge state flag: interference bucket
        fe[:, 5] = (w.interf > 0.3).astype(float)
        reach = np.isfinite(w.dist[:, d]).astype(float)
        dist = np.where(np.isfinite(w.dist[:, d]),
                        np.clip(w.dist[:, d] / 20.0, 0, 2), 2.0)
        hop = np.array([self._hop(w, v) for v in range(n)], dtype=float) / n
        hold = np.clip((w.hold_until[:, d] - w.t) / 8.0, 0, 1)
        status = np.zeros(n)
        st, _ = w.path()
        status[:] = {"reach": 0.0, "loop": 1.0, "blackhole": 0.5,
                     "unreachable": 0.75}.get(st, 0.0)
        fn = np.stack([reach, dist, hop, hold, status], axis=1)
        glob = np.array([self.steps / max(self.max_steps, 1),
                         len(w.logs) / 50.0,
                         float(self.last_source + 1) / 3.0,
                         float(w.raw_anomaly() != "")], dtype=float)
        return np.concatenate([fe.ravel(), fn.ravel(), glob]).astype(np.float32)

    @property
    def obs_dim(self) -> int:
        return 6 * self.topo.m + 5 * self.topo.n + 4

    @property
    def n_actions(self) -> int:
        return len(self.actions)

    # -- coverage ----------------------------------------------------------
    def coverage(self) -> set:
        w, topo = self.w, self.topo
        cov = set()
        for e in range(topo.m):
            ib = 0 if w.interf[e] < 0.1 else (1 if w.interf[e] < 0.6 else 2)
            cov.add(e * 6 + int(w.up[e]) * 3 + ib)
        st, _ = w.path()
        code = {"reach": 0, "loop": 1, "blackhole": 2, "unreachable": 3}.get(st, 3)
        for v in range(topo.n):
            hold = int(w.hold_until[v, self.target[1]] > w.t)
            cov.add(1000 + v * 8 + code * 2 + hold)
        base = 2000
        for kind in ("link_down", "link_up", "interference", "session_reset",
                     "route_change"):
            if any(k == kind for _, k, _ in w.logs):
                cov.add(base + ["link_down", "link_up", "interference",
                                "session_reset", "route_change"].index(kind))
        raw = w.raw_anomaly()
        if raw:
            cov.add(base + 10 + ["loop", "blackhole", "degraded"].index(raw))
        return cov
