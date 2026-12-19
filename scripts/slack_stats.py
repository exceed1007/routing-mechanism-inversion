"""Distribution of the normalised slack s for random expressions and for template seeds.

Section IV-A motivates the slack weight w by the scale of s; this script measures that
scale on the 72 instances of E1 and writes results/tables/slack_stats.csv:

  random   60 uniform random expressions per instance (tree depth at most 5)
  template the 24 best of the 312 metric templates per instance (literal constants)

Run from the repository root:  python scripts/slack_stats.py
"""
from __future__ import annotations

import csv
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src import data, experiments as E, gp, inversion  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "tables",
                   "slack_stats.csv")


def templates(prob):
    """The 312 templates of RoutingProblem.library_seeds, with their literal constants."""
    tf = {
        "id": lambda c: c, "one": lambda c: 1.0 - c, "log": lambda c: np.log1p(c),
        "sq": lambda c: c ** 2, "sqrt": lambda c: np.sqrt(c),
        "sat": lambda c: c / (1.05 - c),
    }
    names = list(tf)

    def T(n, j):
        if n == "id":
            return ("x", j)
        if n == "one":
            return ("-", ("c", 1.0), ("x", j))
        return (n, ("x", j))

    out = []
    for a, b in combinations(range(4), 2):
        for n1 in names:
            for n2 in names:
                out.append(("+", ("c", 0.2), ("+", ("*", ("c", 1.0), T(n1, a)),
                                                  ("*", ("c", 1.0), T(n2, b)))))
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            for n1 in names:
                out.append(("*", ("+", ("c", 0.2), ("+", ("c", 1.0), T(n1, a))),
                            ("+", ("c", 0.5), ("+", ("c", 1.0), ("x", b)))))
    for j in range(4):
        for n1 in names:
            out.append(T(n1, j))
    return out


def main():
    rows = []
    rng_draw = np.random.default_rng(999)
    for ti, topo in enumerate(E.topologies()):
        for fi, fam in enumerate(data.FAMILIES):
            for s in range(2):
                rng = np.random.default_rng(100 * ti + 10 * fi + s)
                inst = E.instance(topo, rng, fam)
                X = topo.X["moderate"]
                obs = data.sample_observations(inst["nh"], 0.5, 0.0, rng)
                prob = inversion.RoutingProblem(topo.n, topo.edges, X, obs)
                tag = f"{topo.name}/{fam}/{s}"
                for _ in range(60):
                    t = gp.random_tree(rng_draw, 4, 5)
                    rows.append(("random", tag, prob.slack_of(prob.metric(t))))
                vals = sorted(prob.slack_of(prob.metric(t)) for t in templates(prob))
                for v in vals[:24]:
                    rows.append(("template", tag, v))

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "instance", "slack"])
        w.writerows(rows)

    for scope in ("random", "template"):
        v = np.array([r[2] for r in rows if r[0] == scope])
        print("%-9s n=%d median %.3f p90 %.3f" % (scope, len(v), np.median(v),
                                                  np.percentile(v, 90)))
    print("written", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
