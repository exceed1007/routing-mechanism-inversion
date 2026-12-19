"""Topologies, regime-dependent link features, protocol instances and partial
forwarding-table observations for the protocol-inversion study.

The ten ISP topologies are the Internet Topology Zoo graphs with 10 to 53
nodes that are also used by the observability study.  Link features follow the
same synthesis rule (geography-derived propagation delay plus reproducible
queueing / loss / SNR draws) but are drawn once per *congestion regime*, so
that the same protocol instance can be observed under three different
environments.  That is the variation the invariance-based feature screen of
Section IV-A exploits.
"""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

EARTH_R_KM = 6371.0
FIBER_SLACK = 1.5
SPEED_KM_PER_MS = 200.0
FEATURES = ("delay", "loss", "util", "snr")
REGIMES = ("light", "moderate", "heavy")


def _haversine(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class Topology:
    name: str
    graph: nx.Graph
    edges: List[Tuple[int, int]]
    X: Dict[str, np.ndarray] = field(default_factory=dict)   # regime -> (m, 4)
    hopdist: Optional[np.ndarray] = None                     # (n, n) hop count

    @property
    def n(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def m(self) -> int:
        return len(self.edges)


def _synth(graph: nx.Graph, edges: List[Tuple[int, int]], rng: np.random.Generator,
           regime: str) -> np.ndarray:
    X = np.zeros((len(edges), len(FEATURES)), dtype=float)
    base_util = {"light": 0.25, "moderate": 0.45, "heavy": 0.70}[regime]
    for i, (u, v) in enumerate(edges):
        du, dv = graph.nodes[u], graph.nodes[v]
        if "Latitude" in du and "Latitude" in dv:
            d_km = _haversine(float(du["Latitude"]), float(du["Longitude"]),
                              float(dv["Latitude"]), float(dv["Longitude"]))
        else:
            d_km = rng.uniform(50, 800)
        d_km = max(d_km, 10.0)
        delay = FIBER_SLACK * d_km / SPEED_KM_PER_MS + rng.gamma(shape=2.0, scale=0.35)
        loss = np.clip(rng.beta(1.2, 60.0) + 2e-4 * d_km, 0.0, 0.05)
        util = np.clip(rng.beta(base_util * 6, (1 - base_util) * 6), 0.02, 0.98)
        snr = np.clip(rng.normal(0.72, 0.12), 0.05, 1.0)
        X[i] = [delay, loss, util, snr]
    return X / np.maximum(X.max(axis=0, keepdims=True), 1e-9)


def load_topologies(data_dir: str, min_nodes: int = 8, max_nodes: int = 60,
                    seed: int = 0) -> List[Topology]:
    out: List[Topology] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.graphml"))):
        base = os.path.splitext(os.path.basename(path))[0]
        try:
            g = nx.read_graphml(path)
        except Exception:
            continue
        g = nx.Graph(g)
        g.remove_edges_from(nx.selfloop_edges(g))
        if not nx.is_connected(g):
            g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
        n = g.number_of_nodes()
        if n < min_nodes or n > max_nodes:
            continue
        g = nx.convert_node_labels_to_integers(g, label_attribute="orig")
        edges = [tuple(sorted(e)) for e in g.edges()]
        edges.sort()
        topo = Topology(name=base, graph=g, edges=edges)
        for k, regime in enumerate(REGIMES):
            rng = np.random.default_rng(seed * 1000 + 17 * k + len(base))
            topo.X[regime] = _synth(g, edges, rng, regime)
        topo.hopdist = _hopdist(n, edges)
        out.append(topo)
    return out


def _hopdist(n: int, edges: List[Tuple[int, int]]) -> np.ndarray:
    from collections import deque
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    H = np.full((n, n), np.inf)
    for s in range(n):
        H[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if H[s, v] == np.inf:
                    H[s, v] = H[s, u] + 1
                    q.append(v)
    return H


# --------------------------------------------------------------------------- #
# Metric families (same four functional forms as the observability study)
# --------------------------------------------------------------------------- #
class Family:
    name = "base"

    def value(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class AdditiveLinear(Family):
    name = "additive-linear"

    def value(self, X, theta):
        Z = X.copy()
        Z[:, 3] = 1.0 - Z[:, 3]
        return Z @ theta


class LogAffine(Family):
    name = "log-affine"

    def value(self, X, theta):
        return np.log1p(X) @ theta


class CompositeUtil(Family):
    name = "composite-utilisation"

    def value(self, X, theta):
        d, l, u, s = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        base = theta[0] + theta[1] * u / (1.05 - u)
        return base * d + theta[2] * (l / 0.05) + theta[3] * (1.0 - s)


class PowerLaw(Family):
    name = "power-law"
    exponents = np.array([1.0, 0.5, 2.0, 1.5])

    def value(self, X, theta):
        Z = X.copy()
        Z[:, 3] = 1.0 - Z[:, 3]
        return (Z ** self.exponents) @ theta


FAMILIES: Dict[str, Family] = {f.name: f for f in
                               (AdditiveLinear(), LogAffine(), CompositeUtil(), PowerLaw())}


@dataclass
class Instance:
    family: str
    mask: Tuple[int, ...]        # active feature indices
    theta: np.ndarray            # full 4-vector, zero on inactive features
    regime: str = "moderate"

    @property
    def active(self) -> List[int]:
        return list(self.mask)


def make_instance(family: str, mask: Tuple[int, ...], rng: np.random.Generator) -> Instance:
    theta = np.zeros(4)
    w = rng.uniform(0.3, 1.7, size=len(mask))
    w[0] = 1.0                                   # scale anchor on the first active feature
    theta[list(mask)] = w
    return Instance(family=family, mask=tuple(sorted(mask)), theta=theta)


def all_masks(k: int = 2) -> List[Tuple[int, ...]]:
    from itertools import combinations
    return list(combinations(range(4), k))


# --------------------------------------------------------------------------- #
# Observation model
# --------------------------------------------------------------------------- #
@dataclass
class Observations:
    v: np.ndarray
    d: np.ndarray
    n: np.ndarray

    def __len__(self) -> int:
        return len(self.v)

    def subset(self, keep: np.ndarray) -> "Observations":
        return Observations(self.v[keep], self.d[keep], self.n[keep])


def sample_observations(nh: np.ndarray, rate: float, error_rate: float,
                        rng: np.random.Generator) -> Observations:
    """Sample a partial next-hop table.

    ``nh[v, d]`` is the next hop from ``v`` towards ``d``.  A fraction ``rate``
    of the n(n-1) pairs is observed; each observed entry is replaced by a
    uniformly drawn *wrong* neighbour with probability ``error_rate`` (a
    reporting error of the management plane, not a routing error).
    """
    n = nh.shape[0]
    vv, dd = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = vv != dd
    vv, dd = vv[keep], dd[keep]
    sel = rng.random(len(vv)) < rate
    vv, dd = vv[sel], dd[sel]
    nn = nh[vv, dd].astype(int)
    if error_rate > 0 and len(vv):
        wrong = rng.random(len(vv)) < error_rate
        adj = [sorted(set(int(x) for x in nh[v] if x != v)) for v in range(n)]
        for i in np.flatnonzero(wrong):
            cand = [x for x in adj[vv[i]] if x != nn[i]]
            if cand:
                nn[i] = cand[rng.integers(len(cand))]
    return Observations(vv.astype(int), dd.astype(int), nn.astype(int))
