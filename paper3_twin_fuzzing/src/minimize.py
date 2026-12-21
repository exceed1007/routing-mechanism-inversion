"""Minimal trigger extraction (greedy ablation) and pattern encoding."""
from __future__ import annotations

from typing import List, Tuple


def is_success(env, seq: List[int], seed: int) -> bool:
    env.reset(seed=seed)
    for a in seq:
        _, _, done, info = env.step(a)
        if info["success"]:
            return True
        if done:
            break
    return False


def minimize_sequence(env, seq: List[int], seed: int) -> List[int]:
    """Return a 1-minimal subsequence that still exposes the defect."""
    cur = list(seq)
    changed = True
    while changed and cur:
        changed = False
        for i in range(len(cur)):
            cand = cur[:i] + cur[i + 1:]
            if cand and is_success(env, cand, seed):
                cur = cand
                changed = True
                break
    return cur


def pattern_of(env, seq: List[int]) -> str:
    """Abstract pattern: primitive names only, e.g. ``down>jam``."""
    names = []
    for a in seq:
        _, prim, _ = env.actions[a]
        names.append(prim)
    return ">".join(names)
