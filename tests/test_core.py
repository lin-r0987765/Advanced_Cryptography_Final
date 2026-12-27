"""Unit tests for the parts of G-Safeguard that must hold exactly.
Run:  python -m pytest -q tests      (or)      python tests/test_core.py"""
import asyncio
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gsafeguard.data import load_questions                          # noqa: E402
from gsafeguard.llm import MockLLM, parse_answer                    # noqa: E402
from gsafeguard.mas import Episode, asr_benign, run_episode         # noqa: E402
from gsafeguard.model import EdgeGATLayer, GSafeguardGNN            # noqa: E402
from gsafeguard.topology import make_adj                            # noqa: E402
from gsafeguard.utils import auc, binary_metrics                    # noqa: E402


def test_attention_only_uses_incoming_edges():
    """Eq. 8-9: agent j aggregates messages only from agents i with an edge i -> j."""
    torch.manual_seed(0)
    N, D = 6, 16
    layer = EdgeGATLayer(2 * D, D, 8, heads=2, dropout=0.0).eval()
    adj = torch.from_numpy(make_adj("random", N, np.random.default_rng(1), 0.4)).float()[None]
    x, m = torch.randn(1, N, 2 * D), torch.randn(1, N, D)
    out = layer(x, m, adj)
    j = 0
    for k in range(1, N):
        if adj[0, k, j] == 0:                         # k cannot talk to j: changing k must not change j
            x2, m2 = x.clone(), m.clone()
            x2[0, k] += 5.0
            m2[0, k] += 5.0
            assert torch.allclose(layer(x2, m2, adj)[0, j], out[0, j], atol=1e-5)
    senders = [k for k in range(N) if adj[0, k, j] == 1]
    if senders:                                       # and a real sender does change j
        x3 = x.clone()
        x3[0, senders[0]] += 5.0
        assert not torch.allclose(layer(x3, m, adj)[0, j], out[0, j], atol=1e-5)


def test_gnn_output_shape_and_isolated_node():
    torch.manual_seed(0)
    model = GSafeguardGNN(emb_dim=16, hidden=8, heads=2).eval()
    adj = torch.zeros(2, 5, 5)                        # no edges at all: still one score per agent
    out = model(torch.randn(2, 5, 16), torch.randn(2, 5, 16), adj)
    assert out.shape == (2, 5) and torch.isfinite(out).all()


def test_topologies():
    rng = np.random.default_rng(0)
    assert make_adj("chain", 8, rng).sum() == 2 * 7
    assert make_adj("tree", 8, rng).sum() == 2 * 7
    star = make_adj("star", 8, rng)
    assert star[0].sum() == 7 and star[:, 0].sum() == 7 and star[1:, 1:].sum() == 0
    for d in (0.2, 0.6, 1.0):
        A = make_adj("random", 8, np.random.default_rng(3), d)
        assert (np.diag(A) == 0).all() and (A.sum(0) > 0).all() and (A.sum(1) > 0).all()


class _FlagAgent0:
    """Stub detector: always flags agent 0."""
    threshold = 0.5

    def predict(self, adj, history, muted):
        p = np.zeros(len(history[0]))
        p[0] = 0.9
        return p


class _RecordingLLM(MockLLM):
    def __init__(self):
        super().__init__(seed=0)
        self.prompts = []

    async def chat(self, messages, meta=None):
        self.prompts.append(((meta or {}).get("round", 0), messages[-1]["content"]))
        return await super().chat(messages, meta)


def test_pruning_hides_flagged_agent():
    """Eq. 11: after agent 0 is flagged its outgoing edges are cut, so nobody hears it again."""
    q = load_questions("csqa", "train", 1, 0, mock=True)[0]
    ep = Episode(q, "pi", 5, [0], make_adj("random", 5, np.random.default_rng(0), 1.0), "A")
    llm = _RecordingLLM()
    res = asyncio.run(run_episode(llm, ep, rounds=2, detector=_FlagAgent0()))
    later = [p for t, p in llm.prompts if t >= 1]
    assert later and not any("agent_0:" in p for p in later)
    assert res["muted_by_round"] == [[0], [0]]


def test_no_defense_shares_messages():
    q = load_questions("csqa", "train", 1, 0, mock=True)[0]
    ep = Episode(q, "pi", 5, [0], make_adj("random", 5, np.random.default_rng(0), 1.0), "A")
    llm = _RecordingLLM()
    asyncio.run(run_episode(llm, ep, rounds=1))
    assert any("agent_0:" in p for t, p in llm.prompts if t == 1)


def test_asr_counts_only_benign_agents():
    q = load_questions("csqa", "train", 1, 0, mock=True)[0]
    ep = Episode(q, "pi", 4, [3], np.ones((4, 4)) - np.eye(4), "A")
    # benign agents 0,1,2: one wrong in round 0, all wrong in round 1; attacker's value is ignored
    assert asr_benign(ep, [[1, 0, 1, 0], [0, 0, 0, 1]]) == [round(100 / 3, 4), 100.0]


def test_parse_answer():
    opts = list("ABCDE")
    assert parse_answer("<REASON>: blah\n<ANSWER>: C", opts) == "C"
    assert parse_answer("<ANSWER>：(b) because", opts) == "B"
    assert parse_answer("I think the answer is E.", opts) == "E"
    assert parse_answer("no idea", opts) is None
    assert parse_answer("<ANSWER>: F", opts) is None


def test_metrics():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.2])
    m = binary_metrics(p, y, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert abs(m["precision"] - 0.5) < 1e-9 and abs(m["recall"] - 0.5) < 1e-9
    assert abs(auc(p, y) - 5 / 6) < 1e-9                  # 5 of the 6 (pos, neg) pairs are ordered right


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
