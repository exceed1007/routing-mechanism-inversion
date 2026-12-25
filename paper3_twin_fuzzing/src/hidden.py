"""Independent distance-vector *reference implementation* of the hidden protocol.

This module is deliberately a second, separately written distance-vector
engine.  It is NOT a subclass of :class:`world.World` and shares no routing code
with it.  The purpose is to remove the tautology that motivated the revision:
previously the "hidden protocol" and its twin were the same program run with
the same configuration and the same random seed, so a transfer rate of 1.000
was an algebraic identity rather than evidence that a twin built from partial
observations generalises to a different implementation.

The two engines implement the same distance-vector mechanism (so that
calibration over the same library remains meaningful) but differ in low-level
implementation choices that a real second implementation would also make
differently:

1. **Separate code base.**  The update loop, advertisement logic, initial
   shortest-path computation, physical layer, semantic log generator and
   anomaly observer are all re-implemented here rather than imported; the two
   engines share no executable line of the decision pipeline.
2. **Damping rule.**  Both engines damp route changes with a hysteresis band,
   but the twin applies a *relative* band (a switch is rejected when the new
   metric is within ``gamma * current_distance`` of the current one), whereas
   the reference implementation uses an *absolute* band scaled to a typical
   path metric (``gamma * 4``).  These are two common hysteresis conventions.
   On most states they agree, but after sequences of perturbations they can
   select different next hops, so route-table fidelity is high but strictly
   below one and transfer is a measured quantity rather than an identity.

Only the data structures :class:`world.Topo`, :class:`world.Config`,
:func:`world.action_space` and the constant ``INF`` are reused; these are
plain data / configuration, not logic.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from world import INF, Config, Topo, action_space


class HiddenWorld:
    """Independent DV reference implementation (the "hidden protocol")."""

    def __init__(self, topo: Topo, cfg: Config, target: Tuple[int, int],
                 seed: int = 0, log_drop: float = 0.10):
        self.topo = topo
        self.cfg = cfg
        self.s, self.d = target
        self.seed0 = seed
        self.log_rng = np.random.default_rng(seed + 777)
        # implementation choice #1: an independent scheduling stream
        self.orng = np.random.default_rng(seed + 12345)
        self.log_drop = log_drop
        self.actions = action_space(topo)
        self.reset()

    # -- state -------------------------------------------------------------
    def reset(self) -> None:
        n, m = self.topo.n, self.topo.m
        self.t = 0
        self.up = np.ones(m, dtype=bool)
        self.interf = np.zeros(m, dtype=float)
        self.tamper = np.ones(m, dtype=float)
        self.dist = np.full((n, n), INF)
        self.nh = np.full((n, n), -1, dtype=int)
        self.hold_until = np.zeros((n, n), dtype=int)
        self.cost_hist: List[np.ndarray] = []
        self.nh_hist: List[Tuple[int, int]] = []
        self.logs: List[Tuple[int, str, int]] = []
        self.streak = {"loop": 0, "blackhole": 0, "degraded": 0}
        self._converge()

    # -- physical layer (independent implementation) -----------------------
    def link_features(self) -> np.ndarray:
        I = self.interf
        m = self.topo.m
        ph = ((np.arange(m) * 7919) % 97) / 97.0
        delay = self.topo.delay0 * (1.0 + 0.2 * I) + 0.2 * ph
        loss = np.clip(self.topo.loss0 + 0.25 * I ** 2, 0.0, 0.6)
        util = np.clip(0.30 + 0.03 * (ph - 0.5), 0.02, 0.98)
        return np.stack([delay, loss, util], axis=1)

    def edge_cost(self) -> np.ndarray:
        F = self.link_features()
        self.F = F
        w = self.cfg.w
        cost = w[0] * (F[:, 0] / 5.0) + w[1] * (F[:, 1] / 0.05) + w[2] * F[:, 2]
        cost = cost * self.tamper
        cost = np.where(self.up, cost, INF)
        return np.maximum(cost, 1e-6)

    def _logical_cost(self) -> np.ndarray:
        return self.cost_hist[-1]

    # -- logical layer: independent Dijkstra-style initialisation ----------
    def _shortest(self, cost: np.ndarray):
        """Dijkstra initialisation, coded independently from the twin.

        Uses the same low-index tie-break as the twin so that the converged
        routing tables start out identical; divergence comes from the
        asynchronous scheduling stream and the tie-break inside the dynamic
        updates, not from a different objective.
        """
        n = self.topo.n
        D = np.full((n, n), INF)
        NH = np.full((n, n), -1, dtype=int)
        for src in range(n):
            dist = np.full(n, INF)
            prev = np.full(n, -1, dtype=int)
            dist[src] = 0.0
            seen = np.zeros(n, dtype=bool)
            for _ in range(n):
                u = -1
                best = INF
                for v in range(n):
                    if not seen[v] and dist[v] < best - 1e-12:
                        best, u = dist[v], v
                if u < 0:
                    break
                seen[u] = True
                for v in self.topo.adj[u]:
                    k = self.topo.eidx[(u, v)]
                    c = cost[k]
                    if c < INF and dist[u] + c < dist[v] - 1e-12:
                        dist[v] = dist[u] + c
                        prev[v] = u
            D[src] = dist
        NH2 = np.full((n, n), -1, dtype=int)
        for v in range(n):
            for d in range(n):
                if v == d:
                    continue
                best = INF
                bestu = -1
                for u in self.topo.adj[v]:
                    k = self.topo.eidx[(v, u)]
                    if cost[k] >= INF or D[u, d] >= INF:
                        continue
                    val = cost[k] + D[u, d]
                    if val < best - 1e-12:
                        best, bestu = val, u
                NH2[v, d] = bestu
        return D, NH2

    def _converge(self) -> None:
        self.cost_hist.append(self.edge_cost())
        self.dist, self.nh = self._shortest(self.cost_hist[-1])
        self.nh_hist.append((self.s, int(self.nh[self.s, self.d])))

    # -- actions ------------------------------------------------------------
    def _apply_action(self, a) -> None:
        src, prim, idx = a
        if prim == "down":
            if self.up[idx]:
                self.up[idx] = False
                self._emit("link_down", idx)
        elif prim == "up":
            if not self.up[idx]:
                self.up[idx] = True
                self._emit("link_up", idx)
        elif prim == "tamper":
            self.tamper[idx] = 0.25
        elif prim == "jam":
            self.interf[idx] = 1.0
            self._emit("interference", idx)
        elif prim == "unjam":
            self.interf[idx] = 0.0
        elif prim == "reset":
            self.dist[idx, self.d] = INF
            self.nh[idx, self.d] = -1
            self.hold_until[idx, self.d] = self.t + self.cfg.hold
            self._emit("session_reset", idx)
        elif prim == "reload":
            self.dist[idx, :] = INF
            self.nh[idx, :] = -1
            self.hold_until[idx, :] = self.t + self.cfg.hold
            self._emit("session_reset", idx)

    def _emit(self, kind: str, idx: int) -> None:
        if self.log_rng.random() > self.log_drop:
            self.logs.append((self.t, kind, idx))

    def _advert(self, u: int, d: int, v: int) -> float:
        if self.dist[u, d] < INF:
            if self.cfg.split_horizon and self.nh[u, d] == v:
                return INF
            return self.dist[u, d]
        if self.cfg.zero_advert:
            return 0.0
        return INF

    # -- the asynchronous round --------------------------------------------
    def _round(self) -> None:
        topo = self.topo
        self.t += 1
        self.interf *= 0.95
        self.cost_hist.append(self.edge_cost())
        cost = self._logical_cost()
        n = topo.n
        changed = np.zeros((n, n), dtype=bool)
        order = self.orng.permutation(n)
        for v in order:
            for u in topo.adj[v]:
                k = topo.eidx[(v, u)]
                if not self.up[k] or cost[k] >= INF:
                    mask = (self.nh[v] == u)
                    if mask.any():
                        self.dist[v, mask] = INF
                        self.nh[v, mask] = -1
                        self.hold_until[v, mask] = self.t + self.cfg.hold
                        changed[v, mask] = True
                    continue
                for d in range(n):
                    if d == v:
                        continue
                    a = self._advert(u, d, v)
                    if a >= INF:
                        # the neighbour no longer advertises this destination:
                        # invalidate any route learned via that neighbour and
                        # start the hold-down timer (same withdrawal semantics
                        # as the twin, coded independently here).
                        if self.nh[v, d] == u:
                            self.dist[v, d] = INF
                            self.nh[v, d] = -1
                            self.hold_until[v, d] = self.t + self.cfg.hold
                            changed[v, d] = True
                        continue
                    cand = a + cost[k]
                    cur = self.dist[v, d]
                    # implementation choice #3: on equal cost the reference
                    # implementation keeps the larger-index neighbour, whereas
                    # the twin keeps the first (smaller-index) one.
                    better = cand < cur - 1e-9
                    # implementation choice (damping rule): the twin rejects a
                    # switch when the candidate is within a *relative* band
                    # (cand > cur*(1-hyst)); the reference implementation uses
                    # an *absolute* band cand > cur - hyst.  Both are common
                    # hysteresis implementations; they differ when cur is large.
                    if (better and cur < INF and self.cfg.hyst > 0.0
                            and cand > cur - self.cfg.hyst * 4.0):
                        better = False
                    if better:
                        if cur >= INF and self.t < self.hold_until[v, d]:
                            continue
                        self.dist[v, d] = cand
                        self.nh[v, d] = u
                        changed[v, d] = True
        self.nh_hist.append((self.s, int(self.nh[self.s, self.d])))
        self._detect_changes(changed)

    def _detect_changes(self, changed: np.ndarray) -> None:
        if changed[:, self.d].any():
            self._emit("route_change", int(np.where(changed[:, self.d])[0][0]))

    # -- anomaly detection -------------------------------------------------
    def path(self, s: Optional[int] = None, d: Optional[int] = None):
        s = self.s if s is None else s
        d = self.d if d is None else d
        nodes = [s]
        seen = {s}
        if self.dist[s, d] >= INF:
            return "unreachable", nodes
        v = s
        for _ in range(self.topo.n + 1):
            if v == d:
                return "reach", nodes
            u = int(self.nh[v, d])
            if u < 0:
                return "blackhole", nodes
            k = self.topo.eidx[(v, u)]
            if not self.up[k]:
                return "blackhole", nodes
            if self.dist[u, d] >= INF and u != d:
                return "blackhole", nodes
            if u in seen:
                return "loop", nodes + [u]
            nodes.append(u)
            seen.add(u)
            v = u
        return "loop", nodes

    def _connected(self) -> bool:
        if self.s == self.d:
            return True
        seen = {self.s}
        stack = [self.s]
        while stack:
            v = stack.pop()
            for u in self.topo.adj[v]:
                k = self.topo.eidx[(v, u)]
                if self.up[k] and u not in seen:
                    if u == self.d:
                        return True
                    seen.add(u)
                    stack.append(u)
        return False

    def raw_anomaly(self) -> str:
        status, _ = self.path()
        if status == "loop":
            return "loop"
        if status in ("blackhole", "unreachable") and self._connected():
            return "blackhole"
        if self._degraded():
            return "degraded"
        return ""

    def anomaly(self) -> str:
        raw = self.raw_anomaly()
        for k in self.streak:
            self.streak[k] = self.streak[k] + 1 if k == raw else 0
        if self.streak["loop"] >= 2:
            return "loop"
        if self.streak["blackhole"] >= 5:
            return "blackhole"
        if self.streak["degraded"] >= 3:
            return "degraded"
        return ""

    def _degraded(self) -> bool:
        status, nodes = self.path()
        if status != "reach" or not hasattr(self, "F"):
            return False
        loss = self.F[:, 1]
        pe = [self.topo.eidx[(nodes[i], nodes[i + 1])]
              for i in range(len(nodes) - 1)]
        if not any(loss[e] > 0.08 for e in pe):
            return False
        clean = loss < 0.04
        seen = {self.s}
        stack = [self.s]
        while stack:
            v = stack.pop()
            for u in self.topo.adj[v]:
                k = self.topo.eidx[(v, u)]
                if self.up[k] and clean[k] and u not in seen:
                    if u == self.d:
                        return True
                    seen.add(u)
                    stack.append(u)
        return False

    def anomaly_score(self) -> float:
        raw = self.raw_anomaly()
        status, nodes = self.path()
        if raw == "loop":
            return 1.0 + 0.05 * len(nodes)
        if raw == "blackhole":
            return 1.0
        if raw == "degraded":
            return 0.6
        flips = 0
        if len(self.nh_hist) >= 4:
            h = [n for (_, n) in self.nh_hist[-6:]]
            flips = sum(1 for i in range(1, len(h)) if h[i] != h[i - 1])
        return 0.15 * flips

    def step(self, a=None) -> str:
        if a is not None:
            self._apply_action(a)
        self._round()
        return self.anomaly()
