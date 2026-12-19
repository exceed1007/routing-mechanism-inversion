"""Genetic-programming symbolic regression with an arbitrary (black-box) fitness.

The GP engine is deliberately agnostic about what the fitness function is: the
same driver is used for the simulation-in-the-loop fitness of Section IV-B, for
the pointwise cost-regression baseline, and for the subset searches of the
feature screen.  Expressions are immutable nested tuples; evaluation is
vectorised over links with NumPy.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

UNARY = ("log", "sq", "sqrt", "sat")
BINARY = ("+", "-", "*", "/")
VAR_NAMES = ("d", "l", "u", "s")


def size(t) -> int:
    if t[0] in ("x", "c"):
        return 1
    if len(t) == 2:
        return 1 + size(t[1])
    return 1 + size(t[1]) + size(t[2])


def to_str(t) -> str:
    op = t[0]
    if op == "x":
        return VAR_NAMES[t[1]]
    if op == "c":
        return f"{t[1]:.3g}"
    if len(t) == 2:
        return f"{op}({to_str(t[1])})"
    return f"({to_str(t[1])}{op}{to_str(t[2])})"


def eval_tree(t, X: np.ndarray) -> np.ndarray:
    op = t[0]
    if op == "x":
        return X[:, t[1]]
    if op == "c":
        return np.full(X.shape[0], t[1])
    if len(t) == 2:
        a = eval_tree(t[1], X)
        if op == "log":
            return np.log1p(np.abs(a))
        if op == "sq":
            a = np.clip(a, -1e3, 1e3)
            return np.clip(a * a, -1e6, 1e6)
        if op == "sat":                       # utilisation saturation: u / (1.05 - u)
            y = np.clip(a, 0.0, 0.98)
            return y / (1.05 - y)
        return np.sqrt(np.abs(a))
    a = eval_tree(t[1], X)
    b = eval_tree(t[2], X)
    if op == "+":
        out = a + b
    elif op == "-":
        out = a - b
    elif op == "*":
        out = np.clip(a * b, -1e6, 1e6)
    else:
        safe = np.where(np.abs(b) < 1e-3, np.where(b >= 0, 1e-3, -1e-3), b)
        out = a / safe
    return np.clip(out, -1e6, 1e6)


# --------------------------------------------------------------------------- #
# random trees and operators
# --------------------------------------------------------------------------- #
def _rand_terminal(rng, n_vars):
    if rng.random() < 0.75:
        return ("x", int(rng.integers(n_vars)))
    return ("c", float(np.round(rng.uniform(0.1, 2.0), 2)))


def random_tree(rng, n_vars: int, max_depth: int, depth: int = 0):
    if depth >= max_depth or rng.random() < 0.3:
        return _rand_terminal(rng, n_vars)
    if rng.random() < 0.75:
        op = BINARY[int(rng.integers(len(BINARY)))]
        return (op, random_tree(rng, n_vars, max_depth, depth + 1),
                random_tree(rng, n_vars, max_depth, depth + 1))
    op = UNARY[int(rng.integers(len(UNARY)))]
    return (op, random_tree(rng, n_vars, max_depth, depth + 1))


def paths(t, prefix: Tuple[int, ...] = ()):
    yield prefix
    if t[0] in ("x", "c"):
        return
    for i, ch in enumerate(t[1:]):
        yield from paths(ch, prefix + (i + 1,))


def get_at(t, path: Tuple[int, ...]):
    for i in path:
        t = t[i]
    return t


def replace_at(t, path: Tuple[int, ...], new):
    if not path:
        return new
    i = path[0]
    lst = list(t)
    lst[i] = replace_at(t[i], path[1:], new)
    return tuple(lst)


def _mutate(t, rng, n_vars, max_depth, max_size):
    kind = rng.random()
    ps = list(paths(t))
    if kind < 0.12:                                    # wrap the root in a binary op
        op = ("*", "/", "+")[int(rng.integers(3))]
        other = _rand_terminal(rng, n_vars) if rng.random() < 0.5 else random_tree(rng, n_vars, 2)
        return (op, t, other)
    if kind < 0.50:                                    # point mutation
        p = ps[int(rng.integers(len(ps)))]
        new = _rand_terminal(rng, n_vars)
        return replace_at(t, p, new)
    if kind < 0.65:                                    # shrink a subtree
        p = ps[int(rng.integers(len(ps)))]
        return replace_at(t, p, _rand_terminal(rng, n_vars))
    if kind < 0.85:                                    # grow a terminal
        terms = [p for p in ps if get_at(t, p)[0] in ("x", "c")]
        if terms:
            p = terms[int(rng.integers(len(terms)))]
            return replace_at(t, p, random_tree(rng, n_vars, 2))
        return t
    # perturb one constant
    consts = [p for p in ps if get_at(t, p)[0] == "c"]
    if not consts:
        return t
    p = consts[int(rng.integers(len(consts)))]
    val = get_at(t, p)[1] * float(np.exp(rng.normal(0.0, 0.35)))
    return replace_at(t, p, ("c", float(np.round(np.clip(val, 0.01, 20.0), 3))))


def _crossover(t1, t2, rng, max_size):
    p1 = list(paths(t1))[1:]
    p2 = list(paths(t2))[1:]
    if not p1 or not p2:
        return t1
    s1 = get_at(t1, p1[int(rng.integers(len(p1)))])
    s2 = get_at(t2, p2[int(rng.integers(len(p2)))])
    child = replace_at(t1, p1[int(rng.integers(len(p1)))], s2)
    if size(child) > max_size:
        return t1
    return child


def _mutate_safe(t, rng, n_vars, max_depth, max_size):
    for _ in range(3):
        c = _mutate(t, rng, n_vars, max_depth, max_size)
        if size(c) <= max_size:
            return c
    return t


# --------------------------------------------------------------------------- #
# seeding and constant refinement
# --------------------------------------------------------------------------- #
def _rand_const(rng):
    return ("c", float(np.round(rng.uniform(0.2, 2.0), 2)))


def _tf(t, rng):
    r = rng.random()
    if r < 0.45:
        return t
    if r < 0.60:
        return ("log", t)
    if r < 0.72:
        return ("sq", t)
    if r < 0.84:
        return ("sqrt", t)
    if r < 0.92:
        return ("-", ("c", 1.0), t)          # quality feature enters as 1 - x
    return ("sat", t)


def seed_trees(rng, n_vars: int, count: int):
    """Simple starting expressions: features, transforms and affine combinations."""
    out = []
    for j in range(n_vars):
        out += [("x", j), ("log", ("x", j)), ("sq", ("x", j)), ("sqrt", ("x", j)),
                ("-", ("c", 1.0), ("x", j))]
    guard = 0
    while len(out) < count and guard < 20 * count:
        guard += 1
        k = int(rng.integers(2, min(3, n_vars) + 1))
        idx = rng.choice(n_vars, size=k, replace=False)
        terms = [_tf(("x", int(j)), rng) for j in idx]
        t = ("*", _rand_const(rng), terms[0])
        for term in terms[1:]:
            sign = "-" if rng.random() < 0.25 else "+"
            t = (sign, t, ("*", _rand_const(rng), term))
        if rng.random() < 0.6:                      # affine offset
            t = ("+", ("c", float(np.round(rng.uniform(0.0, 1.5), 2))), t)
        if rng.random() < 0.25:                     # product with a feature
            t = ("*", t, ("x", int(rng.integers(n_vars))))
        if size(t) <= 15:
            out.append(t)
    return out[:count]


def refine_constants(tree, slack_fn, maxfev: int = 80, restarts: int = 2):
    """Fit the constants of a tree by random-restart Nelder-Mead on the smooth slack.

    Consistency is piecewise constant in the constants and the all-equal start
    is a flat point, so the search is started from perturbed log-constants.
    """
    from scipy.optimize import minimize

    cpaths = [p for p in paths(tree) if get_at(tree, p)[0] == "c"]
    if not cpaths:
        return tree
    seed = abs(hash(to_str(tree))) % (2 ** 31)
    rng = np.random.default_rng(seed)

    def build(x):
        t = tree
        for p, v in zip(cpaths, x):
            t = replace_at(t, p, ("c", float(np.exp(np.clip(v, -3.0, 3.0)))))
        return t

    x0 = np.log([max(get_at(tree, p)[1], 1e-3) for p in cpaths])
    best_x, best_f = x0, float(slack_fn(tree))
    starts = [x0] + [x0 + rng.normal(0.0, 1.2, size=len(x0)) for _ in range(restarts - 1)]
    for st in starts:
        res = minimize(lambda x: slack_fn(build(x)), st, method="Nelder-Mead",
                       options={"maxfev": maxfev, "xatol": 1e-3, "fatol": 1e-11})
        if res.fun < best_f:
            best_f, best_x = float(res.fun), res.x
    return build(best_x)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_gp(evaluate: Callable, rng: np.random.Generator, n_vars: int = 4,
           pop_size: int = 150, gens: int = 30, max_depth: int = 5,
           max_size: int = 27, elite: int = 2, tournament: int = 3,
           cx_prob: float = 0.7, parsimony: float = 1e-4,
           init_max_depth: int = 4, return_pareto: bool = False,
           seed: bool = True, refine_fn=None, seeds=None):
    """Maximise ``evaluate(tree)``; ties are broken towards smaller trees."""
    cache: Dict[str, float] = {}

    def score(t):
        k = to_str(t)
        if k not in cache:
            cache[k] = float(evaluate(t))
        return cache[k]

    def key(t):
        return score(t) - parsimony * size(t)

    if seeds is not None:
        pop = list(seeds)
        while len(pop) < pop_size:
            pop.append(random_tree(rng, n_vars, init_max_depth))
    elif seed:
        pop = seed_trees(rng, n_vars, min(pop_size // 2, 36))
        if refine_fn is not None:                    # give every seed its best constants
            pop = [refine_fn(t) for t in pop]
        while len(pop) < pop_size:
            pop.append(random_tree(rng, n_vars, init_max_depth))
    else:
        pop = [random_tree(rng, n_vars, init_max_depth) for _ in range(pop_size)]
    pop = [t for t in pop if size(t) <= max_size]

    def tournament_pick():
        cand = [pop[int(rng.integers(len(pop)))] for _ in range(tournament)]
        return max(cand, key=key)

    for _ in range(gens):
        pop.sort(key=key, reverse=True)
        if cache and max(cache.values()) >= 1.0 - 1e-9:   # perfect consistency found
            break
        new = pop[:elite]
        seen = {to_str(t) for t in new}
        n_immigrants = max(1, pop_size // 20)
        while len(new) < pop_size - n_immigrants:
            if rng.random() < cx_prob:
                a, b = tournament_pick(), tournament_pick()
                child = _crossover(a, b, rng, max_size)
            else:
                child = _mutate_safe(tournament_pick(), rng, n_vars, max_depth, max_size)
            k = to_str(child)
            tries = 0
            while k in seen and tries < 4:          # keep the population diverse
                child = _mutate_safe(child, rng, n_vars, max_depth, max_size)
                k = to_str(child)
                tries += 1
            seen.add(k)
            new.append(child)
        for _ in range(n_immigrants):                # random immigrants
            new.append(random_tree(rng, n_vars, init_max_depth))
        pop = new

    pop.sort(key=key, reverse=True)
    scored = [(score(t), size(t), t) for t in pop]
    best_score = max(s for s, _, _ in scored)
    # simplest expression within 0.005 of the best consistency
    near = [x for x in scored if x[0] >= best_score - 0.005]
    best_simple = min(near, key=lambda x: (x[1], -x[0]))
    tree, tscore = best_simple[2], best_simple[0]
    if refine_fn is not None:
        tree = refine_fn(tree)
        tscore = score(tree)
    out = {"best": pop[0], "best_score": best_score,
           "simple": tree, "simple_score": tscore,
           "simple_size": size(tree), "evals": len(cache)}
    if return_pareto:
        front = {}
        for s, sz, _ in scored:
            front[sz] = max(front.get(sz, -1e9), s)
        out["pareto"] = sorted(front.items())
    return out
