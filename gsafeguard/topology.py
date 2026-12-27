"""Communication topologies. adj[i, j] = 1 means agent i's message is delivered to agent j."""
from __future__ import annotations

import numpy as np

TOPOLOGIES = ("chain", "tree", "star", "random")
TRAIN_DENSITIES = (0.2, 0.4, 0.6, 0.8, 1.0)  # edge densities used for training graphs (paper, Sec. 4.1)


def make_adj(kind: str, n: int, rng: np.random.Generator, density: float = 0.5) -> np.ndarray:
    A = np.zeros((n, n), dtype=np.int64)
    if kind == "chain":
        for i in range(n - 1):
            A[i, i + 1] = A[i + 1, i] = 1
    elif kind == "tree":                      # binary tree, parent <-> children
        for i in range(n):
            for c in (2 * i + 1, 2 * i + 2):
                if c < n:
                    A[i, c] = A[c, i] = 1
    elif kind == "star":                      # agent 0 is the hub
        for i in range(1, n):
            A[0, i] = A[i, 0] = 1
    elif kind in ("random", "complete"):
        p = 1.0 if kind == "complete" else density
        A = (rng.random((n, n)) < p).astype(np.int64)
        np.fill_diagonal(A, 0)
        for j in range(n):                    # nobody is cut off: at least one in- and out-edge
            if A[:, j].sum() == 0:
                A[rng.choice([i for i in range(n) if i != j]), j] = 1
            if A[j, :].sum() == 0:
                A[j, rng.choice([i for i in range(n) if i != j])] = 1
    else:
        raise ValueError(f"unknown topology {kind}")
    return A
