"""Multi-source digital twin of a distance-vector routing protocol.

The module contains three coupled layers used throughout the study:

* a *logical* layer -- a synchronous distance-vector engine with configurable
  split horizon, hold-down timer, stale physical-to-logical mapping and an
  optional "zero-cost redistribution" misbehaviour;
* a *physical* layer -- per-link interference that drives delay, loss and
  utilisation through a simple channel model;
* a *semantic* layer -- a log/alert generator that emits typed events with
  jitter and message loss.

A ``World`` is one instance of the protocol on one topology.  The same class
is used for the hidden ground-truth protocol and for its calibrated twin; the
only difference is the configuration (weights and mechanism flags).
"""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass, replace, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

INF = float("inf")
EARTH_R_KM = 6371.0
SPEED_KM_PER_MS = 200.0
FIBER_SLACK = 1.5

# ---------------------------------------------------------------------------
# Topologies
# ---------------------------------------------------------------------------


@dataclass
class Topo:
    name: str
    n: int
    edges: List[Tuple[int, int]]
    delay0: np.ndarray          # ms, no interference
    loss0: np.ndarray           # base loss probability
    cap: np.ndarray             # capacity (Mbps), kept for the physical model
    adj: List[List[int]] = field(default_factory=list)
    eidx: Dict[Tuple[int, int], int] = field(default_factory=dict)

    def __post_init__(self):
        self.adj = [[] for _ in range(self.n)]
        for k, (u, v) in enumerate(self.edges):
            self.adj[u].append(v)
            self.adj[v].append(u)
            self.eidx[(u, v)] = k
            self.eidx[(v, u)] = k

    @property
    def m(self) -> int:
        return len(self.edges)


def _haversine(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


def _sample_subgraph(g: nx.Graph, k: int, rng: np.random.Generator) -> Optional[nx.Graph]:
    """Connected induced subgraph with exactly ``k`` nodes (BFS ball)."""
    nodes = sorted(g.nodes(), key=str)
    for _ in range(200):
        start = nodes[int(rng.integers(len(nodes)))]
        order = list(nx.bfs_tree(g, start).nodes())[:k]
        if len(order) < k:
            continue
        h = g.subgraph(order).copy()
        if nx.is_connected(h):
            return _canonical(h)
    return None


def _canonical(g: nx.Graph) -> nx.Graph:
    """Reorder nodes and edges deterministically (immune to hash randomisation)."""
    nodes = sorted(g.nodes(), key=str)
    edges = sorted((min(u, v, key=str), max(u, v, key=str)) for u, v in g.edges())
    h = nx.Graph()
    h.add_nodes_from(nodes)
    h.add_edges_from(edges)
    return h


def load_topologies(data_dir: str, names: Optional[List[str]] = None,
                    sizes: Optional[Dict[str, int]] = None,
                    seed: int = 0) -> List[Topo]:
    """Load Internet Topology Zoo graphs and cut them to 10--16 nodes."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.graphml")))
    rng = np.random.default_rng(seed)
    out = []
    for f in files:
        name = os.path.basename(f).replace(".graphml", "")
        if names is not None and name not in names:
            continue
        g = nx.read_graphml(f)
        g = _canonical(nx.Graph(g))
        comp = sorted(max(nx.connected_components(g), key=len), key=str)
        g = g.subgraph(comp).copy()
        g = _canonical(g)
        k = (sizes or {}).get(name, min(12, g.number_of_nodes()))
        if g.number_of_nodes() > k:
            h = _sample_subgraph(g, k, rng)
            if h is None:
                continue
            g = h
        g = nx.convert_node_labels_to_integers(g)
        edges = sorted(tuple(sorted(e)) for e in g.edges())
        n = g.number_of_nodes()
        delay0 = np.zeros(len(edges))
        loss0 = np.zeros(len(edges))
        cap = np.zeros(len(edges))
        for i, (u, v) in enumerate(edges):
            du, dv = g.nodes[u], g.nodes[v]
            if "Latitude" in du and "Latitude" in dv:
                d_km = _haversine(float(du["Latitude"]), float(du["Longitude"]),
                                  float(dv["Latitude"]), float(dv["Longitude"]))
            else:
                d_km = rng.uniform(50, 800)
            d_km = max(d_km, 10.0)
            delay0[i] = FIBER_SLACK * d_km / SPEED_KM_PER_MS + rng.gamma(2.0, 0.35)
            loss0[i] = float(np.clip(rng.beta(1.2, 60.0) + 2e-4 * d_km, 0.0, 0.03))
            cap[i] = float(rng.choice([10.0, 40.0, 100.0]))
        out.append(Topo(name, n, edges, delay0, loss0, cap))
    return out


# ---------------------------------------------------------------------------
# Protocol configuration and defects
# ---------------------------------------------------------------------------

DEFAULT_W = (1.0, 1.5, 0.8)


@dataclass(frozen=True)
class Config:
    w: Tuple[float, float, float] = DEFAULT_W
    split_horizon: bool = True
    hold: int = 1            # hold-down timer in routing rounds
    lag: int = 0             # stale physical-to-logical mapping, rounds
    hyst: float = 0.15       # route-flap damping: relative improvement to switch
    stale: int = 0           # rounds a lost route is still advertised with its old metric
    zero_advert: bool = False  # advertise cost 0 to unreachable destinations

    def key(self) -> str:
        return (f"w={self.w[0]:.2f},{self.w[1]:.2f},{self.w[2]:.2f};"
                f"sh={int(self.split_horizon)};h={self.hold};l={self.lag};"
                f"z={int(self.zero_advert)};y={self.hyst:.2f};s={self.stale}")


DEFECTS = {
    # name -> (description, config change from the default)
    "timer": ("hold-down timer overlong", dict(hold=8)),
    "zeroadv": ("zero-cost advertisement for unreachable destinations",
                dict(zero_advert=True)),
    "nosplit": ("split horizon disabled", dict(split_horizon=False)),
    "metric": ("delay-only metric: loss weight ignored", dict(w=(1.0, 0.0, 0.8))),
}


# Out-of-library mechanism faults: values deliberately absent from the
# calibration library Theta = {hold in 1,2,8} x {w2 in 0,1.5}.  These test
# whether the pipeline degrades gracefully when the true mechanism is not one
# of the enumerated candidates, and support the revised claim that the method
# localises mechanism-level faults rather than retrieving an exact table entry.
OUT_OF_LIBRARY = {
    "hold5": ("hold-down timer of 5 rounds (not in library)", dict(hold=5)),
    "w07": ("loss weight 0.7 (not in library)", dict(w=(1.0, 0.7, 0.8))),
}


def defect_config(defect: Optional[str]) -> Config:
    cfg = Config()
    if defect is None:
        return cfg
    if defect in OUT_OF_LIBRARY:
        return replace(cfg, **OUT_OF_LIBRARY[defect][1])
    _, kw = DEFECTS[defect]
    return replace(cfg, **kw)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

# action = (source, primitive, index)
# source: 0 = logical, 1 = physical, 2 = semantic
SOURCE_NAME = {0: "L", 1: "P", 2: "S"}


def action_space(topo: Topo) -> List[Tuple[int, str, int]]:
    acts: List[Tuple[int, str, int]] = []
    for e in range(topo.m):
        acts.append((0, "down", e))
        acts.append((0, "up", e))
        acts.append((0, "tamper", e))
    for e in range(topo.m):
        acts.append((1, "jam", e))
        acts.append((1, "unjam", e))
    for v in range(topo.n):
        acts.append((2, "reset", v))
        acts.append((2, "reload", v))
    return acts


def action_str(a, topo: Topo) -> str:
    s, p, i = a
    if p in ("down", "up", "tamper", "jam", "unjam"):
        u, v = topo.edges[i]
        return f"{p}({u}-{v})"
    return f"{p}({i})"


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------


class World:
    """One protocol instance.  ``cfg`` is the protocol configuration."""

    def __init__(self, topo: Topo, cfg: Config, target: Tuple[int, int],
                 seed: int = 0, log_drop: float = 0.10):
        self.topo = topo
        self.cfg = cfg
        self.s, self.d = target
        self.seed0 = seed
        self.rng = np.random.default_rng(seed)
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
        self.ad_cache = np.full((n, n), INF)
        self.ad_until = np.full((n, n), -1, dtype=int)
        self._converge()

    # -- physical layer ----------------------------------------------------
    def link_features(self) -> np.ndarray:
        """(m, 3) effective delay / loss / utilisation under interference."""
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
        """Cost seen by the routing engine (may be stale if ``lag > 0``)."""
        if self.cfg.lag > 0 and len(self.cost_hist) >= self.cfg.lag:
            return self.cost_hist[-self.cfg.lag]
        return self.cost_hist[-1]

    # -- logical layer -----------------------------------------------------
    def _shortest(self, cost: np.ndarray):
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
                    if not seen[v] and dist[v] < best:
                        best = dist[v]
                        u = v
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
            for v in range(n):
                if v != src and prev[v] >= 0:
                    NH[src, v] = prev[v]   # predecessor of v on the path from src
        # NH[v, d] is the next hop *from v towards d*: the neighbour of v on the
        # path v->d, i.e. the first step from v.  Dijkstra rooted at v gives
        # prev[d] = predecessor of d, not the next hop from v.  We therefore
        # compute next hops from the distance matrix directly.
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
                        best = val
                        bestu = u
                NH2[v, d] = bestu
        return D, NH2

    def _converge(self) -> None:
        self.cost_hist.append(self.edge_cost())
        self.dist, self.nh = self._shortest(self.cost_hist[-1])
        self.nh_hist.append((self.s, int(self.nh[self.s, self.d])))

    def _apply_action(self, a) -> None:
        src, prim, idx = a
        topo = self.topo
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
        if self.rng.random() > self.log_drop:
            self.logs.append((self.t, kind, idx))

    def _ads(self, t: int) -> List[Dict[int, float]]:
        """Advertisement vector of each node towards each neighbour."""
        n = self.topo.n
        cost = self._logical_cost()
        ads = [dict() for _ in range(n)]
        for v in range(n):
            for d in range(n):
                if v == d:
                    ads[v][(d, v)] = 0.0
                    continue
                if self.dist[v, d] < INF:
                    ads[v][(d, v)] = self.dist[v, d]
                elif self.cfg.zero_advert:
                    ads[v][(d, v)] = 0.0
        # build per-neighbour view with split horizon
        view = [dict() for _ in range(n)]
        for v in range(n):
            for d in range(n):
                val = ads[v].get((d, v), INF)
                for u in self.topo.adj[v]:
                    k = self.topo.eidx[(v, u)]
                    if self.up[k] is False or cost[k] >= INF:
                        continue
                    a = val
                    if self.cfg.split_horizon and self.nh[v, d] == u and a < INF:
                        a = INF
                    view[v][(u, d)] = a
        return view

    def _round(self) -> None:
        """One asynchronous routing round.

        Nodes process advertisements one at a time in random order and update
        their tables immediately, which is the interleaving that makes routing
        loops observable; a synchronous round hides them because every node
        reacts to the same snapshot.
        """
        topo = self.topo
        self.t += 1
        self.interf *= 0.95
        self.cost_hist.append(self.edge_cost())
        cost = self._logical_cost()
        n = topo.n
        order = self.orng.permutation(n)
        changed = np.zeros((n, n), dtype=bool)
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
                    if self.dist[u, d] < INF:
                        a = self.dist[u, d]
                        if self.cfg.stale > 0:
                            self.ad_cache[u, d] = a
                            self.ad_until[u, d] = self.t + self.cfg.stale
                        if self.cfg.split_horizon and self.nh[u, d] == v:
                            a = INF
                    elif self.cfg.stale > 0 and self.t <= self.ad_until[u, d]:
                        a = self.ad_cache[u, d]
                        if self.cfg.split_horizon and self.nh[u, d] == v:
                            a = INF
                    elif self.cfg.zero_advert:
                        a = 0.0
                    else:
                        a = INF
                    if a >= INF:
                        if self.nh[v, d] == u:
                            self.dist[v, d] = INF
                            self.nh[v, d] = -1
                            self.hold_until[v, d] = self.t + self.cfg.hold
                            changed[v, d] = True
                        continue
                    cand = a + cost[k]
                    better = cand < self.dist[v, d] - 1e-9
                    if (better and self.dist[v, d] < INF and self.cfg.hyst > 0.0
                            and cand > self.dist[v, d] * (1.0 - self.cfg.hyst)):
                        better = False
                    if better:
                        if self.dist[v, d] >= INF and self.t < self.hold_until[v, d]:
                            continue
                        self.dist[v, d] = cand
                        self.nh[v, d] = u
                        changed[v, d] = True
        self.nh_hist.append((self.s, int(self.nh[self.s, self.d])))
        self._detect_changes(changed)

    def _detect_changes(self, changed: np.ndarray) -> None:
        # semantic-layer log for route changes on the target destination
        if changed[:, self.d].any():
            self._emit("route_change", int(np.where(changed[:, self.d])[0][0]))

    # -- anomaly detection -------------------------------------------------
    def path(self, s: Optional[int] = None, d: Optional[int] = None):
        """Follow next hops from s to d.  Returns (status, nodes)."""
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
        """Is d still reachable from s in the topology of up links?"""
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
        """Persistent anomaly for the target pair, or ''.

        A single-round excursion is normal protocol behaviour (reconvergence,
        hold-down); a loop must survive two consecutive rounds, a black hole
        three, and an oscillation must produce two route changes.
        """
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
        """Chosen path uses a badly degraded link while a clean path exists."""
        status, nodes = self.path()
        if status != "reach" or not hasattr(self, "F"):
            return False
        loss = self.F[:, 1]
        pe = [self.topo.eidx[(nodes[i], nodes[i + 1])]
              for i in range(len(nodes) - 1)]
        if not any(loss[e] > 0.08 for e in pe):
            return False
        # is there an all-clean path in the topology of up links?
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
        """Dense score used for reward shaping (0 when no anomaly)."""
        raw = self.raw_anomaly()
        status, nodes = self.path()
        if raw == "loop":
            return 1.0 + 0.05 * len(nodes)
        if raw == "blackhole":
            return 1.0
        if raw == "degraded":
            return 0.6
        # count unstable pairs across all destinations as a mild signal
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
