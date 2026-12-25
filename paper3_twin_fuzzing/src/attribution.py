"""Cross-source counterfactual attribution of an elicited anomaly."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

from world import Config, World

CANDIDATES = ["timer", "zeroadv", "nosplit", "metric"]
SAFE_W = (1.0, 1.5, 0.8)


def repair(cfg: Config, cand: str) -> Config:
    if cand == "timer":
        return replace(cfg, hold=1)
    if cand == "zeroadv":
        return replace(cfg, zero_advert=False)
    if cand == "nosplit":
        return replace(cfg, split_horizon=True)
    if cand == "metric":
        return replace(cfg, w=SAFE_W)
    raise ValueError(cand)


def replay(topo, cfg: Config, target, seq: List[int], seed: int,
           rounds: int = 2):
    """Return (persistent anomaly type, accumulated raw-anomaly score)."""
    w = World(topo, cfg, target, seed=seed)
    last = ""
    score = 0.0
    for a in seq:
        for k in range(rounds):
            x = w.step(a if k == 0 else None)
            if x:
                last = x
            score += w.anomaly_score()
    return last, score


def attribute(topo, cfg_twin: Config, target, seq: List[int], seed: int):
    """Pick the mechanism whose repair removes the anomaly.

    Returns (prediction, details) where details maps candidate -> (anomaly,
    score) after repairing that candidate.
    """
    details = {}
    base_an, base_score = replay(topo, cfg_twin, target, seq, seed)
    for c in CANDIDATES:
        cfg = repair(cfg_twin, c)
        an, sc = replay(topo, cfg, target, seq, seed)
        details[c] = (an, sc)
    # prefer candidates whose repair leaves no persistent anomaly, then the
    # largest drop in the raw anomaly score
    clean = [c for c in CANDIDATES if details[c][0] == ""]
    if clean:
        clean.sort(key=lambda c: details[c][1] - base_score)
        return clean[0], details
    details_sorted = sorted(CANDIDATES, key=lambda c: details[c][1] - base_score)
    return details_sorted[0], details


def symptom_heuristic(anom_type: str) -> str:
    """Baseline: map the observed symptom directly to a defect class."""
    if anom_type == "loop":
        return "nosplit"
    if anom_type == "degraded":
        return "metric"
    return "timer"


def direct_read(cfg_est: Config) -> str:
    """Baseline suggested by the reviewer: read the defect off the calibrated
    configuration directly.

    When calibration recovers the configuration exactly, the single mechanism
    dimension that differs from the default *is* the planted fault, so this
    trivial baseline is stronger than counterfactual replay on exact instances.
    It is included to position the attribution contribution honestly: replay
    matters only when calibration is approximate or the fault is out of library.
    """
    if cfg_est.hold != 1:
        return "timer"
    if cfg_est.zero_advert:
        return "zeroadv"
    if not cfg_est.split_horizon:
        return "nosplit"
    if abs(cfg_est.w[1] - 1.5) > 1e-9:
        return "metric"
    return "timer"  # no distinguishing dimension -> default-adjacent class
