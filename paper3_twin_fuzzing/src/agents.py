"""Search agents: PPO, random, one-step greedy and coverage-guided fuzzing."""
from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class PPO:
    def __init__(self, obs_dim: int, n_actions: int, allowed: Optional[List[int]] = None,
                 lr: float = 3e-3, seed: int = 0):
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, n_actions)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.n_actions = n_actions
        mask = torch.ones(n_actions)
        if allowed is not None:
            mask = torch.zeros(n_actions)
            mask[allowed] = 1.0
        self.mask = mask
        self.allowed = allowed if allowed is not None else list(range(n_actions))

    def _logits(self, x):
        logits, v = self.net(x)
        logits = logits.masked_fill(self.mask == 0, -1e9)
        return logits, v

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False, rng=None):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits, v = self._logits(x)
        if greedy:
            a = int(torch.argmax(logits, dim=-1).item())
            logp = torch.log_softmax(logits, -1)[0, a]
        else:
            dist = torch.distributions.Categorical(logits=logits)
            a = int(dist.sample().item())
            logp = dist.log_prob(torch.tensor(a))
        return a, float(logp), float(v.item())


def train_ppo(env, allowed=None, iters: int = 30, episodes: int = 5,
              epochs: int = 4, gamma: float = 0.95, clip: float = 0.2,
              lr: float = 3e-3, seed: int = 0, max_steps: int = 8):
    agent = PPO(env.obs_dim, env.n_actions, allowed=allowed, lr=lr, seed=seed)
    rng = np.random.default_rng(seed)
    for it in range(iters):
        obs_buf, act_buf, logp_buf, ret_buf, adv_buf = [], [], [], [], []
        for ep in range(episodes):
            obs = env.reset(seed=seed * 100000 + 50000 + it * 100 + ep)
            traj = []
            for t in range(max_steps):
                a, logp, v = agent.act(obs, rng=rng)
                obs2, r, done, info = env.step(a)
                traj.append((obs, a, logp, v, r))
                obs = obs2
                if done:
                    break
            # Monte-Carlo returns
            G = 0.0
            for (o, a, lp, v, r) in reversed(traj):
                G = r + gamma * G
                obs_buf.append(o)
                act_buf.append(a)
                logp_buf.append(lp)
                ret_buf.append(G)
                adv_buf.append(G - v)
        if not obs_buf:
            continue
        obs_t = torch.as_tensor(np.array(obs_buf), dtype=torch.float32)
        act_t = torch.as_tensor(act_buf, dtype=torch.long)
        logp_t = torch.as_tensor(logp_buf, dtype=torch.float32)
        ret_t = torch.as_tensor(ret_buf, dtype=torch.float32)
        adv_t = torch.as_tensor(adv_buf, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        for _ in range(epochs):
            logits, v = agent._logits(obs_t)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act_t)
            ratio = torch.exp(logp - logp_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t
            loss = -torch.min(surr1, surr2).mean() + 0.5 * ((v - ret_t) ** 2).mean() \
                - 0.01 * dist.entropy().mean()
            agent.opt.zero_grad()
            loss.backward()
            agent.opt.step()
    return agent


def eval_policy(env, agent: PPO, seeds: List[int], max_steps: int = 8):
    """Return (success_rate, mean_steps_to_success)."""
    succ = 0
    steps_list = []
    for sd in seeds:
        obs = env.reset(seed=sd)
        found = False
        for t in range(max_steps):
            a, _, _ = agent.act(obs, greedy=True)
            obs, r, done, info = env.step(a)
            if info["success"]:
                succ += 1
                steps_list.append(t + 1)
                found = True
                break
            if done:
                break
    rate = succ / max(len(seeds), 1)
    mstep = float(np.mean(steps_list)) if steps_list else float("nan")
    return rate, mstep


# ---------------------------------------------------------------------------
# Random and greedy
# ---------------------------------------------------------------------------


def random_search_equal_budget(env, budget: int = 2880, seed: int = 0,
                               max_steps: int = 8):
    """Equal-budget random search with deterministic replay of successes.

    Samples ``budget`` environment steps (resetting on success or episode end),
    retains every successful action sequence and returns the deduplicated
    corpus for replay on held-out evaluation seeds via ``eval_sequences``.
    This puts random search on the same step budget and replay protocol as the
    coverage-guided fuzzer.
    """
    rng = np.random.default_rng(seed)
    succs = []
    seen = set()
    steps = 0
    seq = []
    env.reset(seed=seed)
    while steps < budget:
        a = int(rng.integers(env.n_actions))
        _, _, done, info = env.step(a)
        seq.append(a)
        steps += 1
        seen |= env.coverage()
        if info["success"]:
            succs.append(tuple(seq))
            seq = []
            env.reset(seed=seed + steps)
        elif done or len(seq) >= max_steps:
            seq = []
            env.reset(seed=seed + steps)
    uniq = sorted(set(succs), key=len)
    return uniq, len(seen), steps


def eval_random(env, seeds: List[int], allowed: Optional[List[int]] = None,
                max_steps: int = 8, reps: int = 1):
    allowed = allowed if allowed is not None else list(range(env.n_actions))
    rng = np.random.default_rng(0)
    succ = 0
    steps_list = []
    for sd in seeds:
        for _ in range(reps):
            obs = env.reset(seed=sd)
            for t in range(max_steps):
                a = int(allowed[int(rng.integers(len(allowed)))])
                obs, r, done, info = env.step(a)
                if info["success"]:
                    succ += 1
                    steps_list.append(t + 1)
                    break
                if done:
                    break
    n = len(seeds) * reps
    return succ / n, (float(np.mean(steps_list)) if steps_list else float("nan"))


def eval_greedy(env, seeds: List[int], max_steps: int = 8):
    """One-step look-ahead: try every action, keep the best immediate outcome."""
    succ = 0
    steps_list = []
    for sd in seeds:
        obs = env.reset(seed=sd)
        for t in range(max_steps):
            best_a, best_val = 0, -1e9
            for a in range(env.n_actions):
                env2 = copy.deepcopy(env)
                _, r, done, info = env2.step(a)
                val = 5.0 if info["success"] else r
                if val > best_val:
                    best_val, best_a = val, a
            obs, r, done, info = env.step(best_a)
            if info["success"]:
                succ += 1
                steps_list.append(t + 1)
                break
            if done:
                break
    return succ / max(len(seeds), 1), (float(np.mean(steps_list)) if steps_list else float("nan"))


# ---------------------------------------------------------------------------
# Coverage-guided fuzzing
# ---------------------------------------------------------------------------


def run_fuzzer(env, budget_steps: int = 1200, seed: int = 0, max_len: int = 8,
               curve_every: int = 0, coverage_guided: bool = True):
    rng = np.random.default_rng(seed)
    corpus: List[List[int]] = [[]]
    seen = set()
    steps = 0
    successes: List[List[int]] = []
    curve = []
    while steps < budget_steps:
        base = corpus[int(rng.integers(len(corpus)))]
        seq = list(base)
        op = int(rng.integers(3))
        if op == 0 and len(seq) < max_len:
            seq.append(int(rng.integers(env.n_actions)))
        elif op == 1 and seq:
            seq[int(rng.integers(len(seq)))] = int(rng.integers(env.n_actions))
        elif seq:
            seq.pop(int(rng.integers(len(seq))))
        if not seq:
            continue
        env.reset(seed=seed * 1000 + steps)
        cov = set()
        ok = False
        for a in seq:
            _, r, done, info = env.step(a)
            steps += 1
            cov |= env.coverage()
            if info["success"]:
                ok = True
                break
            if done or steps >= budget_steps:
                break
        if ok:
            successes.append(seq)
        # Ablation: with coverage_guided=False the corpus keeps only sequences
        # that reached a defect-specific anomaly; coverage bins play no role
        # in retention. This isolates whether the coverage heuristic helps.
        if coverage_guided:
            new = cov - seen
            if new:
                seen |= new
                corpus.append(seq)
        elif ok:
            corpus.append(seq)
        if curve_every and steps % curve_every < len(seq) + 1:
            curve.append((steps, len(seen)))
    if curve_every:
        curve.append((budget_steps, len(seen)))
    if curve_every:
        return corpus, seen, successes, curve
    return corpus, seen, successes


def eval_sequences(env, sequences: List[List[int]], seeds: List[int],
                   max_steps: int = 8):
    """Evaluate a corpus of action sequences on fresh evaluation seeds."""
    if not sequences:
        return 0.0, float("nan")
    # try the shortest successful sequences first
    seqs = sorted(sequences, key=len)
    succ = 0
    steps_list = []
    for sd in seeds:
        found = False
        for seq in seqs[:200]:
            env.reset(seed=sd)
            for t, a in enumerate(seq[:max_steps]):
                _, r, done, info = env.step(a)
                if info["success"]:
                    succ += 1
                    steps_list.append(t + 1)
                    found = True
                    break
                if done:
                    break
            if found:
                break
    return succ / max(len(seeds), 1), (float(np.mean(steps_list)) if steps_list else float("nan"))
