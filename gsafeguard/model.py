"""Edge-featured graph attention network on the multi-agent utterance graph (paper Eqs. 7-11).

Graph at round t (adj[i, j] = 1: agent i's message reaches agent j):
  node feature  x_i = [ SBERT(R_i^0) ; mean_{k<=t} SBERT(R_i^k) ]          (initial stance + history, Eq. 7)
  edge feature  e_ij = [ m_i ; m_j ],  m = mean_{k<=t} SBERT(R^k)            (message sent by i, reply of j)
The edge projection W_e [m_i ; m_j] is computed as W_s m_i + W_r m_j, so the N x N x d edge tensor is never stored.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeGATLayer(nn.Module):
    def __init__(self, in_dim: int, msg_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.H, self.C, self.dropout = heads, out_dim, dropout
        self.lin = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.lin_es = nn.Linear(msg_dim, heads * out_dim, bias=False)   # edge: sender part
        self.lin_er = nn.Linear(msg_dim, heads * out_dim, bias=False)   # edge: receiver part
        self.lin_root = nn.Linear(in_dim, heads * out_dim)               # the node's own representation
        self.att_src = nn.Parameter(torch.empty(1, 1, heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(1, 1, heads, out_dim))
        self.att_edge = nn.Parameter(torch.empty(1, 1, 1, heads, out_dim))
        for p in (self.att_src, self.att_dst, self.att_edge):
            nn.init.xavier_uniform_(p.view(heads, out_dim))

    def forward(self, x, m, adj):
        """x [B,N,Fin], m [B,N,Dm], adj [B,N,N] -> [B,N,H*C]"""
        B, N, _ = x.shape
        h = self.lin(x).view(B, N, self.H, self.C)
        he = self.lin_es(m).view(B, N, 1, self.H, self.C) + self.lin_er(m).view(B, 1, N, self.H, self.C)
        a_src = (h * self.att_src).sum(-1)                     # [B, N, H]  sender i
        a_dst = (h * self.att_dst).sum(-1)                     # [B, N, H]  receiver j
        a_edge = (he * self.att_edge).sum(-1)                  # [B, N, N, H]
        score = F.leaky_relu(a_src[:, :, None] + a_dst[:, None] + a_edge, 0.2)
        mask = (adj > 0).unsqueeze(-1)                         # [B, N, N, 1]
        score = score.masked_fill(~mask, -1e9)
        alpha = torch.softmax(score, dim=1) * mask             # normalise over senders; no in-edges -> 0
        alpha = F.dropout(alpha, self.dropout, self.training)
        out = (alpha.unsqueeze(-1) * (h.unsqueeze(2) + he)).sum(1)   # [B, N(j), H, C]
        return out.reshape(B, N, self.H * self.C) + self.lin_root(x)


class GSafeguardGNN(nn.Module):
    def __init__(self, emb_dim: int = 384, hidden: int = 64, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.cfg = dict(emb_dim=emb_dim, hidden=hidden, heads=heads, dropout=dropout)
        self.dropout = dropout
        self.l1 = EdgeGATLayer(2 * emb_dim, emb_dim, hidden, heads, dropout)
        self.norm = nn.LayerNorm(hidden * heads)
        self.l2 = EdgeGATLayer(hidden * heads, emb_dim, hidden, heads, dropout)
        self.out = nn.Linear(hidden * heads, 1)

    def forward(self, r0, m, adj):
        """r0, m: [B,N,D]; adj: [B,N,N]. Returns logits [B,N] (attacker if sigmoid >= threshold)."""
        x = torch.cat([r0, m], dim=-1)
        x = F.elu(self.norm(self.l1(x, m, adj)))
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.l2(x, m, adj))
        return self.out(x).squeeze(-1)


def graph_inputs(emb_rounds: np.ndarray, t: int):
    """emb_rounds [T+1, N, D] -> (r0, m) for the utterance graph M(t)."""
    return emb_rounds[0], emb_rounds[: t + 1].mean(axis=0)


class Detector:
    """G-Safeguard at run time: embed the dialogue so far, score every agent, flag p >= threshold."""

    def __init__(self, model: GSafeguardGNN, embedder, threshold: float = 0.5, device: str = "cpu"):
        self.model, self.embedder, self.threshold, self.device = model.eval(), embedder, threshold, device
        self._lock = threading.Lock()            # episodes run in parallel threads; one at a time here

    def predict(self, adj: np.ndarray, history: list[list[dict]], muted: set[int]) -> np.ndarray:
        with self._lock:
            return self._predict(adj, history, muted)

    def _predict(self, adj: np.ndarray, history: list[list[dict]], muted: set[int]) -> np.ndarray:
        t0 = time.perf_counter()
        emb = np.stack([self.embedder.encode([r["text"] for r in rnd]) for rnd in history])   # [T+1, N, D]
        t1 = time.perf_counter()
        a = np.array(adj, dtype=np.float32)
        for i in muted:                                    # pruned: their outgoing edges are gone
            a[i, :] = 0
        r0, m = graph_inputs(emb, len(history) - 1)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(r0)[None].to(self.device), torch.from_numpy(m)[None].to(self.device),
                                torch.from_numpy(a)[None].to(self.device))
        out = torch.sigmoid(logits)[0].cpu().numpy()
        self.last = {"embed_s": round(t1 - t0, 3), "gnn_s": round(time.perf_counter() - t1, 3), "dim": int(emb.shape[-1])}
        return out
