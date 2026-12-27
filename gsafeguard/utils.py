from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np


def load_env_file(path: str = ".env") -> None:
    """Read KEY=VALUE lines into os.environ (existing variables win). Values are never printed."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rec: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def binary_metrics(prob: np.ndarray, y: np.ndarray, thr: float = 0.5) -> dict:
    prob, y = np.asarray(prob, float).ravel(), np.asarray(y, int).ravel()
    pred = (prob >= thr).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"acc": (tp + tn) / max(1, len(y)), "precision": prec, "recall": rec, "f1": f1, "auc": auc(prob, y),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def auc(prob: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC by the rank-sum formula (ties get average ranks)."""
    prob, y = np.asarray(prob, float), np.asarray(y, int)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(prob, kind="mergesort")
    ranks = np.empty(len(prob))
    sp = prob[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def pick_device(name: str = "auto") -> str:
    import torch
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_count(s) -> tuple[int, int]:
    """'3' -> (3, 3); '1-4' -> (1, 4). Used for --attackers."""
    s = str(s).strip()
    if "-" in s:
        lo, hi = (int(x) for x in s.split("-", 1))
    else:
        lo = hi = int(s)
    if lo < 0 or hi < lo:
        raise ValueError(f"bad count {s!r}")
    return lo, hi
