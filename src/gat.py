"""Destination-conditioned GATv2-style encoder for selection-strategy inversion.

For every destination d the network propagates a destination embedding over the
topology with two layers of edge-featured graph attention, then scores each
outgoing edge of each router.  A softmax over a router's outgoing edges gives
the predicted next-hop distribution, so the network can be trained on partial
forwarding tables with a plain cross-entropy loss.  The trained network yields
two by-products used by the analysis: attention weights (link importance) and
input-gradient attribution (feature importance).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATv2Net(nn.Module):
    def __init__(self, n: int, edges: List[Tuple[int, int]], d_e: int = 4,
                 d: int = 16, layers: int = 2):
        super().__init__()
        self.n, self.layers, self.d = n, layers, d
        src = np.array([e[0] for e in edges] + [e[1] for e in edges])
        dst = np.array([e[1] for e in edges] + [e[0] for e in edges])
        self.register_buffer("src", torch.tensor(src, dtype=torch.long))
        self.register_buffer("dst", torch.tensor(dst, dtype=torch.long))
        self.register_buffer("eid", torch.tensor(list(range(len(edges))) * 2, dtype=torch.long))
        deg = torch.zeros(n)
        deg.index_add_(0, self.src, torch.ones(len(src)))
        self.register_buffer("deg", (deg / deg.max()).unsqueeze(-1))
        adj = [[] for _ in range(n)]
        for i, (u, v) in enumerate(edges):
            adj[u].append(i)
            adj[v].append(i + len(edges))
        self.max_deg = max(len(a) for a in adj)
        pad = torch.full((n, self.max_deg), -1, dtype=torch.long)
        for v, a in enumerate(adj):
            pad[v, : len(a)] = torch.tensor(a, dtype=torch.long)
        self.register_buffer("out_edges", pad)

        self.node_in = nn.Linear(1, d)
        self.edge_in = nn.Linear(d_e, d)
        self.w_a = nn.ParameterList([nn.Parameter(torch.randn(3 * d, d) * 0.2) for _ in range(layers)])
        self.a = nn.ParameterList([nn.Parameter(torch.randn(d) * 0.2) for _ in range(layers)])
        self.w_m = nn.ParameterList([nn.Parameter(torch.randn(d, d) * 0.2) for _ in range(layers)])
        self.dest = nn.Embedding(n, d)
        self.head = nn.Sequential(nn.Linear(3 * d + d_e, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x_e: torch.Tensor):
        n = self.n
        e = self.edge_in(x_e)[self.eid]                         # (E_dir, d)
        h = torch.tanh(self.node_in(self.deg).unsqueeze(0) + self.dest.weight.unsqueeze(1))
        attns = []
        for l in range(self.layers):
            hs, hd = h[:, self.src, :], h[:, self.dst, :]       # (n, E_dir, d)
            feat = torch.cat([hs, hd, e.unsqueeze(0).expand(n, -1, -1)], dim=-1)
            a = F.leaky_relu(feat @ self.w_a[l]) @ self.a[l]    # (n, E_dir)
            idx = self.dst.unsqueeze(0).expand(n, -1)
            mx = torch.full((n, n), -1e30).scatter_reduce(1, idx, a, "amax", include_self=False)
            ex = torch.exp(a - mx.gather(1, idx))
            den = torch.zeros(n, n).scatter_add(1, idx, ex)
            alpha = ex / (den.gather(1, idx) + 1e-12)
            msg = hd @ self.w_m[l] + e.unsqueeze(0)
            agg = torch.zeros_like(h).scatter_add(1, idx.unsqueeze(-1).expand(-1, -1, self.d), alpha.unsqueeze(-1) * msg)
            h = torch.tanh(h + agg)
            attns.append(alpha)
        hs, hd = h[:, self.src, :], h[:, self.dst, :]
        xe = x_e[self.eid].unsqueeze(0).expand(n, -1, -1)
        base = torch.cat([hs, hd, e.unsqueeze(0).expand(n, -1, -1), xe], dim=-1)
        S = self.head(base).squeeze(-1)                         # (n_dest, E_dir)
        return S, attns


def _edge_index(edges):
    eidx = {}
    for i, (a, b) in enumerate(edges):
        eidx[(a, b)] = i
        eidx[(b, a)] = i + len(edges)
    return eidx


def train_gat(n: int, edges, X: np.ndarray, obs, epochs: int = 220, lr: float = 0.02,
              seed: int = 0, d: int = 16):
    torch.manual_seed(seed)
    net = GATv2Net(n, edges, d_e=X.shape[1], d=d)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    x = torch.tensor(X, dtype=torch.float32)
    eidx = _edge_index(edges)
    obs_e = torch.tensor([eidx[(int(v), int(nn))] for v, nn in zip(obs.v, obs.n)], dtype=torch.long)
    obs_v = torch.tensor(obs.v, dtype=torch.long)
    obs_d = torch.tensor(obs.d, dtype=torch.long)
    pad = net.out_edges
    valid = pad >= 0
    padc = pad.clamp(min=0)

    for _ in range(epochs):
        opt.zero_grad()
        S, _ = net(x)                                          # (n_dest, E_dir)
        T = S[:, padc]                                         # (n_dest, n, max_deg)
        T = T.masked_fill(~valid.unsqueeze(0), -1e30)
        lse = torch.logsumexp(T, dim=2)                        # (n_dest, n)
        loss = -(S[obs_d, obs_e] - lse[obs_d, obs_v]).mean()
        loss.backward()
        opt.step()
    net.eval()
    return net, float(loss.item())


def gat_predict(net: GATv2Net, X: np.ndarray):
    """Next-hop matrix, feature attribution and edge attention."""
    x = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    net.zero_grad()
    S, attns = net(x)
    with torch.no_grad():
        pad = net.out_edges.clamp(min=0)
        T = S[:, pad]                                          # (n_dest, n, max_deg)
        best = T.argmax(dim=2).numpy()                         # (n_dest, n)
        pad_np = pad.numpy()
        dst = net.dst.numpy()
        nh = np.zeros((net.n, net.n), dtype=int)
        for v in range(net.n):
            nh[v] = dst[pad_np[v][best[:, v]]]                 # nh[v, d]
    g = torch.autograd.grad(S.sum(), x)[0].detach().numpy()
    attr = np.abs(g * X).mean(axis=0)
    attr = attr / max(attr.sum(), 1e-12)
    alpha = torch.stack(attns).mean(0).mean(0).detach().numpy()
    alpha = alpha[: len(X)] + alpha[len(X):]
    return nh, attr, alpha
