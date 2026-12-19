"""Routing-information propagation: simulation of three mechanisms and inference."""
from __future__ import annotations

from typing import Dict

import numpy as np


def propagation_times(h: np.ndarray, mechanism: str, params: Dict,
                      rng: np.random.Generator) -> np.ndarray:
    """First time at which a node at hop distance ``h`` reflects the update."""
    n = len(h)
    delta = params["delta"]
    jitter = params.get("jitter", 0.6)
    t = np.full(n, np.inf)
    t[h == 0] = 0.0
    if mechanism == "flood":
        pos = h > 0
        t[pos] = h[pos] * delta + rng.normal(0.0, jitter, int(pos.sum()))
    elif mechanism == "limited":
        R = params["R"]
        pos = (h > 0) & (h <= R)
        t[pos] = h[pos] * delta + rng.normal(0.0, jitter, int(pos.sum()))
    elif mechanism == "dv":
        T = params["T"]
        order = np.argsort(h)
        for u in order:
            if h[u] == 0:
                continue
            parents = [v for v in range(n) if h[v] == h[u] - 1]
            tp = min(t[v] for v in parents)
            k = np.ceil((tp + delta) / T)
            t[u] = k * T + delta + rng.normal(0.0, jitter * 0.2)
    return np.maximum(t, 0.0)


def simulate(topo, mechanism: str, params: Dict, origin: int, rng: np.random.Generator):
    h = topo.hopdist[origin]
    return propagation_times(h, mechanism, params, rng)


def _dv_curve(delta: float, T: float, hmax: int) -> np.ndarray:
    """Predicted update time for hop distance 0..hmax under periodic updates."""
    out = np.zeros(hmax + 1)
    for h in range(1, hmax + 1):
        out[h] = np.ceil((out[h - 1] + delta) / T) * T + delta
    return out


def infer(topo, times: np.ndarray, observed: np.ndarray,
          delta_grid=None, T_grid=None) -> Dict:
    """Infer mechanism, per-hop delay, update timer and scope radius.

    Flooding predicts t(h) = delta*h; distance-vector predicts the periodic
    staircase t(h) = ceil((t(h-1)+delta)/T)*T + delta; a limited-scope protocol
    leaves nodes beyond the radius untouched.  Truncation is detected from
    coverage, the other two are separated by a BIC comparison of the two fits.
    """
    finite = observed & np.isfinite(times)
    if finite.sum() < 3:
        return {"mechanism": "flood", "delta": np.nan, "T": np.nan, "R": np.nan,
                "bic_gap": 0.0, "truncated": False}
    idx = np.flatnonzero(finite)
    origin = idx[np.argmin(times[idx])]
    h = topo.hopdist[origin]
    hs, ts = h[finite].astype(float), times[finite].astype(float)
    ecc = float(h.max())
    maxh = float(hs.max())
    truncated = maxh < ecc - 0.5
    hmax = int(maxh)

    delta_flood = float((hs @ ts) / max(hs @ hs, 1e-9))
    sse_flood = float(np.sum((ts - delta_flood * hs) ** 2))

    if delta_grid is None:
        delta_grid = np.arange(0.5, 12.01, 0.25)
    if T_grid is None:
        T_grid = np.arange(2.0, 60.01, 0.5)
    best = (np.inf, delta_flood, 20.0)
    for T in T_grid:
        for dl in delta_grid:
            pred = _dv_curve(float(dl), float(T), hmax)[hs.astype(int)]
            sse = float(np.sum((ts - pred) ** 2))
            if sse < best[0]:
                best = (sse, float(dl), float(T))
    sse_dv, delta_dv, T_hat = best
    n = len(ts)
    bic_flood = n * np.log(max(sse_flood, 1e-9) / n) + 1 * np.log(n)
    bic_dv = n * np.log(max(sse_dv, 1e-9) / n) + 2 * np.log(n)
    gap = bic_flood - bic_dv                 # > 0 favours distance-vector

    if truncated:
        mech, delta, T, R = "limited", delta_flood, np.nan, float(np.round(maxh))
    elif gap > 0:
        mech, delta, T, R = "dv", delta_dv, T_hat, np.nan
    else:
        mech, delta, T, R = "flood", delta_flood, np.nan, np.nan
    return {"mechanism": mech, "delta": delta, "T": T, "R": R,
            "bic_gap": float(gap), "truncated": bool(truncated)}
