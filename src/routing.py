"""Shortest-path routing primitives used by the inversion methods and experiments."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def _graph(m: np.ndarray, edges: List[Tuple[int, int]], n: int) -> csr_matrix:
    m = np.maximum(np.asarray(m, dtype=float), 1e-9)
    row = np.array([e[0] for e in edges])
    col = np.array([e[1] for e in edges])
    r = np.concatenate([row, col])
    c = np.concatenate([col, row])
    data = np.concatenate([m, m])
    return csr_matrix((data, (r, c)), shape=(n, n))


def all_pairs(m: np.ndarray, edges: List[Tuple[int, int]], n: int,
              need_next_hop: bool = False):
    """All-pairs distances (and next-hop matrix) under edge metric ``m``."""
    g = _graph(m, edges, n)
    if need_next_hop:
        D, pred = dijkstra(g, directed=False, indices=np.arange(n),
                           return_predecessors=True)
        nh = pred.T.copy()                 # nh[v, d] = predecessor of v from d
        np.fill_diagonal(nh, np.arange(n))
        return D, nh
    D = dijkstra(g, directed=False, indices=np.arange(n))
    return D


def consistency(D: np.ndarray, m: np.ndarray, edges: List[Tuple[int, int]],
                n: int, v: np.ndarray, d: np.ndarray, nh_obs: np.ndarray,
                tol: float = 1e-7) -> float:
    """Fraction of observed entries that are shortest-path consistent.

    Entry (v, d, n) is consistent iff the observed next hop n lies on a
    shortest path, i.e. ``D[v,d] == m(v,n) + D[n,d]``.  Equal-cost next hops
    therefore all pass, which is what makes the check tie-robust (ECMP).
    """
    if len(v) == 0:
        return 0.0
    m = np.maximum(np.asarray(m, dtype=float), 1e-9)   # same clipping as _graph
    M = np.full((n, n), np.inf)
    for k, (a, b) in enumerate(edges):
        M[a, b] = m[k]
        M[b, a] = m[k]
    val = D[v, d] - (M[v, nh_obs] + D[nh_obs, d])
    # triangle inequality makes val <= 0; the entry is consistent iff val == 0
    return float(np.mean(val >= -tol * D[v, d] - 1e-12))


def valid_under(D_true: np.ndarray, m_true: np.ndarray, edges, n: int,
                v: np.ndarray, d: np.ndarray, nh_pred: np.ndarray,
                tol: float = 1e-7) -> np.ndarray:
    """Boolean mask: is each predicted next hop optimal under the true metric?"""
    m_true = np.maximum(np.asarray(m_true, dtype=float), 1e-9)
    M = np.full((n, n), np.inf)
    for k, (a, b) in enumerate(edges):
        M[a, b] = m_true[k]
        M[b, a] = m_true[k]
    val = D_true[v, d] - (M[v, nh_pred] + D_true[nh_pred, d])
    return val >= -tol * D_true[v, d] - 1e-12
