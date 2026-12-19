"""Discrete-event equivalent routing simulator and trajectory evaluation."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .propagation import propagation_times
from .routing import all_pairs, valid_under


def _state_graph(m: np.ndarray, state: np.ndarray, edges, n: int):
    m2 = np.where(state, m, 1e6)
    D, nh = all_pairs(m2, edges, n, need_next_hop=True)
    return D, nh, m2


def snapshots(topo, m: np.ndarray, mechanism: str, params: Dict, events: Sequence[Dict],
              query_times: Sequence[float], rng: np.random.Generator):
    """Next-hop snapshot at every query time, node by node.

    Each event changes one link at a known time.  The event is propagated with
    the given mechanism; a node applies the event (recomputes its table on the
    graph state it then knows) at its propagation time.  Returns the snapshots
    and, for every query time, the state index each node is in.
    """
    n = topo.n
    state = np.ones(topo.m, dtype=bool)
    states = [state.copy()]
    for ev in events:
        state = state.copy()
        state[ev["edge"]] = ev["up"]
        states.append(state.copy())
    NH = []
    Ds = []
    Ms = []
    for st in states:
        D, nh, m2 = _state_graph(m, st, topo.edges, n)
        NH.append(nh)
        Ds.append(D)
        Ms.append(m2)

    learn = np.zeros((len(events), n))
    for j, ev in enumerate(events):
        a, b = topo.edges[ev["edge"]]
        h = np.minimum(topo.hopdist[a], topo.hopdist[b])
        learn[j] = ev["t"] + propagation_times(h, mechanism, params, rng)

    snap = np.zeros((len(query_times), n, n), dtype=int)
    sidx = np.zeros((len(query_times), n), dtype=int)
    for qi, t in enumerate(query_times):
        for v in range(n):
            k = int(np.sum(learn[:, v] <= t))
            sidx[qi, v] = k
            snap[qi, v] = NH[k][v]
    return snap, sidx, Ds, Ms


def trajectory_accuracy(topo, snap_pred, sidx_true, Ds_true, Ms_true,
                        v: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Fraction of (v,d) entries of the predicted snapshot that are optimal."""
    nq = snap_pred.shape[0]
    acc = np.zeros(nq)
    for qi in range(nq):
        ok = np.zeros(len(v), dtype=bool)
        for u in np.unique(sidx_true[qi]):
            m = sidx_true[qi][v] == u
            if m.any():
                ok[m] = valid_under(Ds_true[u], Ms_true[u], topo.edges, topo.n,
                                    v[m], d[m], snap_pred[qi][v[m], d[m]])
        acc[qi] = ok.mean()
    return acc
