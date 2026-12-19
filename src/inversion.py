"""Simulation-in-the-loop inversion problem and classical baselines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from . import gp
from .routing import all_pairs, consistency, valid_under


@dataclass
class Constraints:
    """Auxiliary modalities expressed as constraints on the metric function.

    phys_idx / phys_y : noisy per-link metric measurements (physical modality)
    sem_hi / sem_lo   : links reported above / below a threshold (semantic modality)
    """
    phys_idx: Optional[np.ndarray] = None
    phys_y: Optional[np.ndarray] = None
    sem_hi: Optional[np.ndarray] = None
    sem_lo: Optional[np.ndarray] = None


class RoutingProblem:
    def __init__(self, n: int, edges, X: np.ndarray, obs, constraints: Optional[Constraints] = None,
                 lam_phys: float = 0.3, lam_sem: float = 0.3, slack_weight: float = 1.0,
                 phys_truncate: bool = True):
        self.n = n
        self.edges = edges
        self.X = X
        self.obs = obs
        self.cons = constraints or Constraints()
        self.lam_phys = lam_phys
        self.lam_sem = lam_sem
        self.slack_weight = slack_weight
        self.phys_truncate = phys_truncate
        self._M = None
        self._scale_phys = (float(np.mean(np.abs(self.cons.phys_y)))
                            if self.cons.phys_y is not None and len(self.cons.phys_y) else 1.0)

    # -- metric / routing -------------------------------------------------- #
    def metric(self, tree) -> np.ndarray:
        return gp.eval_tree(tree, self.X)

    def distances(self, m):
        return all_pairs(m, self.edges, self.n)

    def consistency_of(self, m) -> float:
        D = self.distances(m)
        return consistency(D, m, self.edges, self.n, self.obs.v, self.obs.d, self.obs.n)

    def penalty(self, m) -> float:
        pen = 0.0
        c = self.cons
        if c.phys_idx is not None and len(c.phys_idx):
            f = m[c.phys_idx]
            res2 = ((f - c.phys_y) / self._scale_phys) ** 2
            if self.phys_truncate:
                res2 = np.minimum(res2, 1.0)
            pen += self.lam_phys * float(np.mean(res2))
        if c.sem_hi is not None and len(c.sem_hi) and len(c.sem_lo):
            gap = float(m[c.sem_lo].max() - m[c.sem_hi].min())
            pen += self.lam_sem * float(np.clip(gap / self._scale_phys, 0.0, 1.0))
        return pen

    def slack_of(self, m) -> float:
        """Mean normalised shortest-path slack of the observed entries (smooth)."""
        D = self.distances(m)
        mc = np.maximum(np.asarray(m, dtype=float), 1e-9)
        M = np.full((self.n, self.n), np.inf)
        for k, (a, b) in enumerate(self.edges):
            M[a, b] = mc[k]
            M[b, a] = mc[k]
        v, d, n = self.obs.v, self.obs.d, self.obs.n
        if len(v) == 0:
            return 0.0
        slack = (M[v, n] + D[n, d]) - D[v, d]      # >= 0 by the triangle inequality
        return float(np.mean(np.clip(slack, 0.0, None)) / (np.mean(D[v, d]) + 1e-12))

    def refine(self, tree):
        return gp.refine_constants(tree, lambda t: self.slack_of(self.metric(t)))

    def evaluate(self, tree) -> float:
        m = self.metric(tree)
        # consistency is the objective; the smooth slack gives the search a gradient
        return self.consistency_of(m) - self.penalty(m) - self.slack_weight * self.slack_of(m)


    # -- grammar-guided seed library ---------------------------------------- #
    def library_seeds(self, top_k: int = 24, n_draws: int = 8, refine: bool = True):
        """Enumerate low-complexity metric templates and keep the best ones.

        Templates are sums  c0 + c1 T1(x_a) + c2 T2(x_b)  and products
        (c0 + c1 T(x_a)) (c2 + c3 x_b)  over the metric primitives
        {x, 1-x, log(1+x), x^2, sqrt(x), x/(1.05-x)}.  Each template is scored
        with a handful of random constant draws, the most promising ones are
        refined, and the result seeds the genetic search.
        """
        from itertools import combinations

        X = self.X
        tf = {
            "id": lambda c: c, "one": lambda c: 1.0 - c, "log": lambda c: np.log1p(c),
            "sq": lambda c: c ** 2, "sqrt": lambda c: np.sqrt(c),
            "sat": lambda c: c / (1.05 - c),
        }
        names = list(tf)
        cols = {n: {j: tf[n](X[:, j]) for j in range(4)} for n in names}
        rng = np.random.default_rng(12345)

        def T(n, j):
            if n == "id":
                return ("x", j)
            if n == "one":
                return ("-", ("c", 1.0), ("x", j))
            return (n, ("x", j))

        def score(n_par, build_m):
            best = np.inf
            for _ in range(n_draws):
                c = rng.uniform(0.05, 4.0, size=n_par)
                best = min(best, self.slack_of(build_m(c)))
            return best

        cand = []
        for a, b in combinations(range(4), 2):
            for n1 in names:
                for n2 in names:
                    A, B = cols[n1][a], cols[n2][b]
                    sc = score(3, lambda c: c[0] + c[1] * A + c[2] * B)
                    tree = ("+", ("c", 0.2), ("+", ("*", ("c", 1.0), T(n1, a)),
                                                ("*", ("c", 1.0), T(n2, b))))
                    cand.append((sc, tree))
        for a in range(4):
            for b in range(4):
                if a == b:
                    continue
                for n1 in names:
                    A = cols[n1][a]
                    B = X[:, b]
                    sc = score(4, lambda c: (c[0] + c[1] * A) * (c[2] + c[3] * B))
                    tree = ("*", ("+", ("c", 0.2), ("+", ("c", 1.0), T(n1, a))),
                            ("+", ("c", 0.5), ("+", ("c", 1.0), ("x", b))))
                    cand.append((sc, tree))
        for j in range(4):
            for n1 in names:
                cand.append((self.slack_of(cols[n1][j]), T(n1, j)))

        cand.sort(key=lambda z: z[0])
        if not refine:
            return [t for _, t in cand[:top_k]]
        return [self.refine(t) for _, t in cand[:top_k]]

    # -- evaluation against ground truth ------------------------------------ #
    def next_hop(self, m) -> np.ndarray:
        _, nh = all_pairs(m, self.edges, self.n, need_next_hop=True)
        return nh

    def accuracy(self, nh_pred: np.ndarray, D_true: np.ndarray, m_true: np.ndarray,
                 v: np.ndarray, d: np.ndarray) -> float:
        if len(v) == 0:
            return float("nan")
        ok = valid_under(D_true, m_true, self.edges, self.n, v, d, nh_pred[v, d])
        return float(np.mean(ok))


def metric_error(m_hat: np.ndarray, m_true: np.ndarray) -> float:
    """Scale-invariant relative L2 error of a recovered metric function."""
    denom = float(m_hat @ m_hat)
    if denom <= 0:
        return float("inf")
    c = float(m_hat @ m_true) / denom
    return float(np.linalg.norm(c * m_hat - m_true) / max(np.linalg.norm(m_true), 1e-12))


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def fit_linear(problem: RoutingProblem, rng: np.random.Generator, restarts: int = 4,
               maxiter: int = 40, popsize: int = 10):
    """Classical additive IGP weight fit: m = sum_i w_i x_i, w >= 0.

    Minimises the mean normalised shortest-path slack of the observed entries.
    The objective is piecewise smooth (a Dijkstra call per evaluation), so the
    global search is a bounded differential evolution followed by a
    Nelder-Mead polish; the model class contains the additive family exactly
    and is the standard IGP weight-fitting baseline for the other three.
    """
    from scipy.optimize import differential_evolution

    X = problem.X.copy()
    X[:, 3] = 1.0 - X[:, 3]
    obs = problem.obs
    n = problem.n

    def loss(w):
        w = np.clip(w, 0.0, None)
        m = X @ w + 1e-6
        D = all_pairs(m, problem.edges, n)
        M = np.full((n, n), np.inf)
        for k, (a, b) in enumerate(problem.edges):
            M[a, b] = m[k]
            M[b, a] = m[k]
        slack = (M[obs.v, obs.n] + D[obs.n, obs.d]) - D[obs.v, obs.d]
        return float(np.mean(np.clip(slack, 0.0, None)) / (np.mean(D[obs.v, obs.d]) + 1e-9))

    best_w, best_l = None, np.inf
    for r in range(max(1, restarts)):
        res = differential_evolution(loss, [(0.0, 5.0)] * 4, seed=int(rng.integers(1 << 30)),
                                     maxiter=maxiter, popsize=popsize, polish=True,
                                     tol=1e-8, mutation=(0.5, 1.0), recombination=0.8)
        if res.fun < best_l:
            best_l, best_w = float(res.fun), np.clip(res.x, 0.0, None)
    m = X @ best_w + 1e-6
    return best_w, m, problem.consistency_of(m)


def pointwise_gp(problem: RoutingProblem, rng: np.random.Generator,
                 pop_size: int = 150, gens: int = 30):
    """Cost-supervised SR (DSR / PySR style): regress on measured link metrics."""
    c = problem.cons
    idx, y = c.phys_idx, c.phys_y
    Xs = problem.X[idx]
    scale = float(np.mean(np.abs(y))) + 1e-9

    def evaluate(tree):
        f = gp.eval_tree(tree, Xs)
        return -float(np.sqrt(np.mean(((f - y) / scale) ** 2)))

    out = gp.run_gp(evaluate, rng, n_vars=4, pop_size=pop_size, gens=gens)
    tree = out["best"]
    m = gp.eval_tree(tree, problem.X)
    return tree, m, out["best_score"]
