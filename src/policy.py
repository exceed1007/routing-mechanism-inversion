"""Selection-strategy variants, validity sets, rule distillation and exception learning."""
from __future__ import annotations

from typing import Dict, Optional, Set

import numpy as np

from .routing import all_pairs


def _connected(n: int, edges) -> bool:
    """True iff the graph with node set range(n) and ``edges`` is connected."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    if n <= 1:
        return True
    r = np.array([e[0] for e in edges])
    c = np.array([e[1] for e in edges])
    g = csr_matrix((np.ones(2 * len(r)), (np.r_[r, c], np.r_[c, r])), shape=(n, n))
    return connected_components(g, directed=False)[0] == 1


def neighbour_lists(n: int, edges):
    nb = [[] for _ in range(n)]
    for k, (a, b) in enumerate(edges):
        nb[a].append((b, k))
        nb[b].append((a, k))
    return nb


def variant_routing(topo, m: np.ndarray, variant: str, rng: np.random.Generator,
                    D: Optional[np.ndarray] = None, nh: Optional[np.ndarray] = None):
    """Next-hop matrix of a protocol variant.

    sp     shortest path under m
    ecmp   shortest path, ties broken uniformly at observation time
    lp_snr local preference: highest-SNR neighbours first, then shortest path
    hop    hop-count first, metric as tie-break
    avoid  a set of forbidden (policy-excluded) edges is removed from the graph
    """
    n = topo.n
    edges = topo.edges
    if D is None or nh is None:
        D, nh = all_pairs(m, edges, n, need_next_hop=True)
    X = topo.X["moderate"]
    nb = neighbour_lists(n, edges)
    info: Dict = {}

    if variant in ("sp", "ecmp"):
        return nh, D, info

    if variant == "avoid":
        k = max(1, topo.m // 8)
        # the removed edges must leave the graph connected, otherwise the
        # next-hop matrix has unreachable pairs (predecessor -9999)
        keep = None
        for kk in range(k, 0, -1):               # largest k that keeps the graph connected
            for _ in range(80):
                forb = rng.choice(topo.m, size=kk, replace=False)
                keep_try = np.ones(topo.m, dtype=bool)
                keep_try[forb] = False
                edges_try = [e for e, kp in zip(edges, keep_try) if kp]
                if _connected(n, edges_try):
                    keep = keep_try
                    break
            if keep is not None:
                break
        if keep is None:                         # unreachable for a connected graph
            keep = np.ones(topo.m, dtype=bool)
        edges2 = [e for e, kp in zip(edges, keep) if kp]
        m2 = m[keep]
        D2, nh2 = all_pairs(m2, edges2, n, need_next_hop=True)
        info["forbidden"] = set(int(i) for i in np.flatnonzero(~keep))
        info["keep"] = keep
        return nh2, D2, info

    nh2 = nh.copy()
    M = np.full((n, n), np.inf)
    for k, (a, b) in enumerate(edges):
        M[a, b] = M[b, a] = m[k]
    for v in range(n):
        cands = [u for u, _ in nb[v]]
        if variant == "lp_snr":
            snr_e = {u: float(X[k, 3]) for u, k in nb[v]}
            best = max(snr_e[u] for u in cands)
            cands = [u for u in cands if snr_e[u] >= best - 1e-12]
        for d in range(n):
            if d == v:
                nh2[v, d] = v
                continue
            if variant == "hop":
                hb = min(topo.hopdist[u, d] for u in cands)
                pool = [u for u in cands if topo.hopdist[u, d] <= hb + 1e-12]
            else:
                pool = cands
            nh2[v, d] = min(pool, key=lambda u: M[v, u] + D[u, d])
    return nh2, D, info


def valid_sets(topo, m: np.ndarray, variant: str, D: np.ndarray, info: Dict):
    """Boolean tensor valid[u, v, d]: is u an admissible next hop of variant?"""
    n = topo.n
    nb = neighbour_lists(n, topo.edges)
    X = topo.X["moderate"]
    M = np.full((n, n), np.inf)
    if variant == "avoid":
        keep = info["keep"]
        for k, (a, b) in enumerate(topo.edges):
            if keep[k]:
                M[a, b] = M[b, a] = m[k]
    else:
        for k, (a, b) in enumerate(topo.edges):
            M[a, b] = M[b, a] = m[k]
    valid = np.zeros((n, n, n), dtype=bool)
    for v in range(n):
        cands = [u for u, _ in nb[v]]
        for d in range(n):
            if d == v:
                valid[v, v, d] = True
                continue
            if variant == "lp_snr":
                snr_e = {u: float(X[k, 3]) for u, k in nb[v]}
                b = max(snr_e[u] for u in cands)
                pool = [u for u in cands if snr_e[u] >= b - 1e-12]
            elif variant == "hop":
                hb = min(topo.hopdist[u, d] for u in cands)
                pool = [u for u in cands if topo.hopdist[u, d] <= hb + 1e-12]
            else:
                pool = cands
            vals = np.array([M[v, u] + D[u, d] for u in pool])
            best = vals.min()
            for u, x in zip(pool, vals):
                if x <= best + 1e-7 * max(1.0, abs(best)):
                    valid[u, v, d] = True
    return valid


def observe_ecmp(D: np.ndarray, m: np.ndarray, edges, n: int, rate: float,
                 rng: np.random.Generator):
    from .data import Observations

    M = np.full((n, n), np.inf)
    for k, (a, b) in enumerate(edges):
        M[a, b] = M[b, a] = m[k]
    nb = neighbour_lists(n, edges)
    vv, dd = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = vv != dd
    vv, dd = vv[keep], dd[keep]
    sel = rng.random(len(vv)) < rate
    vv, dd = vv[sel], dd[sel]
    nn = np.zeros(len(vv), dtype=int)
    for i, (v, d) in enumerate(zip(vv, dd)):
        val = [M[v, u] + D[u, d] for u, _ in nb[v]]
        best = min(val)
        pool = [u for (u, _), x in zip(nb[v], val) if x <= best + 1e-9]
        nn[i] = pool[int(rng.integers(len(pool)))]
    return Observations(vv, dd, nn)


# --------------------------------------------------------------------------- #
# candidate features, rule distillation, exception learning
# --------------------------------------------------------------------------- #
def candidate_features(topo, m: np.ndarray, v: int, d: int):
    X = topo.X["moderate"]
    nb_all = neighbour_lists(topo.n, topo.edges)
    nb = nb_all[v]
    cands = [u for u, _ in nb]
    mv = np.array([m[k] for _, k in nb])
    snr = np.array([X[k, 3] for _, k in nb])
    hop = np.array([topo.hopdist[u, d] for u in cands])
    deg = np.array([len(nb_all[u]) for u in cands], dtype=float)

    def rank_desc(x):
        return 1 + np.sum(x[None, :] > x[:, None] + 1e-12, axis=1)

    def rank_asc(x):
        return 1 + np.sum(x[None, :] < x[:, None] - 1e-12, axis=1)

    is_max_snr = (snr >= snr.max() - 1e-12)
    is_min_hop = (hop <= hop.min() + 1e-12)
    r_snr = rank_asc(np.where(is_max_snr, mv, np.inf))
    r_hop = rank_asc(np.where(is_min_hop, mv, np.inf))
    F = np.column_stack([
        rank_asc(mv), rank_desc(snr), rank_asc(hop), rank_desc(deg),
        (mv <= mv.min() + 1e-12).astype(float), is_max_snr.astype(float),
        is_min_hop.astype(float), r_snr, r_hop,
    ])
    return cands, F


def _fit_predict(topo, m, obs, make_clf):
    clf = make_clf()
    rows, labels = [], []
    for v, d, nn in zip(obs.v, obs.d, obs.n):
        cands, F = candidate_features(topo, m, v, d)
        for u, f in zip(cands, F):
            rows.append(f)
            labels.append(1 if u == nn else 0)
    clf.fit(np.array(rows), np.array(labels))
    nh = np.zeros((topo.n, topo.n), dtype=int)
    for v in range(topo.n):
        nh[v, v] = v
        for d in range(topo.n):
            if v == d:
                continue
            cands, F = candidate_features(topo, m, v, d)
            p = clf.predict_proba(F)[:, 1]
            nh[v, d] = cands[int(np.argmax(p))]
    return clf, nh


def fit_rule_tree(topo, m, obs, max_depth: int = 3):
    from sklearn.tree import DecisionTreeClassifier
    return _fit_predict(topo, m, obs, lambda: DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=5, random_state=0))


def fit_rule_forest(topo, m, obs):
    from sklearn.ensemble import RandomForestClassifier
    return _fit_predict(topo, m, obs, lambda: RandomForestClassifier(
        n_estimators=100, min_samples_leaf=2, random_state=0))


def exception_learning(topo, prob, m0: np.ndarray, rounds: int = 15):
    """Greedy identification of policy-excluded edges from consistency residuals."""
    from .routing import consistency

    n, edges = topo.n, topo.edges
    keep = np.ones(topo.m, dtype=bool)
    best_cons = -1.0
    chosen = []
    for _ in range(rounds):
        m2 = np.where(keep, m0, 1e6)
        D = all_pairs(m2, edges, n)
        c = consistency(D, m2, edges, n, prob.obs.v, prob.obs.d, prob.obs.n)
        if c <= best_cons + 1e-6:
            break
        best_cons = c
        M = np.full((n, n), np.inf)
        for k, (a, b) in enumerate(edges):
            if keep[k]:
                M[a, b] = M[b, a] = m0[k]
        votes = np.zeros(topo.m)
        nb_all = neighbour_lists(n, edges)
        for v, d, nn in zip(prob.obs.v, prob.obs.d, prob.obs.n):
            cand = [(u, k) for u, k in nb_all[v] if keep[k]]
            pred = min(cand, key=lambda z: M[v, z[0]] + D[z[0], d])
            if pred[0] != nn:
                votes[pred[1]] += 1
        e = int(np.argmax(votes * keep))
        if votes[e] == 0:
            break
        keep[e] = False
        chosen.append(e)
    return set(chosen), best_cons, keep
