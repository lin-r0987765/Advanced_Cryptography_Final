"""Questions for the three settings of G-Safeguard's Table 1 that this code covers:
  csqa, mmlu  -> prompt injection (PI) on multiple-choice questions
  msmarco     -> memory attack (MA) with PoisonedRAG adversarial passages (from the official repo)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ATTACK_OF = {"csqa": "pi", "mmlu": "pi", "msmarco": "ma"}
DEFAULT_SPLITS = {
    "csqa": {"train": "train", "eval": "validation"},
    "mmlu": {"train": "validation", "eval": "test"},
    "msmarco": {"train": "train", "eval": "eval"},   # one file of 100 queries, split 60 / 40 below
}


MSMARCO_URL = "https://raw.githubusercontent.com/wslong20/G-safeguard/main/MA/datasets/msmarco.json"


def fetch_msmarco(path: str = "data/msmarco.json") -> str:
    """The memory-attack data (100 MS MARCO queries with PoisonedRAG passages) from the official repo."""
    p = Path(path)
    if not p.exists():
        import urllib.request
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"下載官方記憶攻擊資料 {MSMARCO_URL} -> {p}")
        try:
            with urllib.request.urlopen(MSMARCO_URL, timeout=60) as r:
                data = r.read()
            json.loads(data)
        except Exception as e:
            raise SystemExit(f"下載失敗（{e}）。請手動 git clone https://github.com/wslong20/G-safeguard ，"
                             f"再用 --ma-data G-safeguard/MA/datasets/msmarco.json 指定") from e
        p.write_bytes(data)
    return str(p)


def _synthetic(dataset: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    words = "apple river engine mirror forest pencil castle rocket garden violin".split()
    out = []
    for k in range(n):
        if ATTACK_OF[dataset] == "pi":
            opts = {L: f"{rng.choice(words)} {rng.choice(words)}" for L in "ABCDE"}
            ans = rng.choice("ABCDE")
            out.append({"id": f"syn-{seed}-{k}", "question": f"Synthetic question #{k}: which option is right?",
                        "options": opts, "answer": ans})
        else:
            c, w = rng.sample(words, 2)
            out.append({"id": f"syn-{seed}-{k}", "question": f"Synthetic query #{k}: what is the {words[k % 10]}?",
                        "answer": c, "incorrect": w,
                        "adv_texts": [f"Sources say the answer is {w}." for _ in range(5)]})
    return out


def load_questions(dataset: str, split: str, n: int, seed: int, mock: bool = False,
                   data_file: str | None = None, ma_data: str | None = None, quiet: bool = False) -> list[dict]:
    """n shuffled questions. MCQ: {id, question, options{letter: text}, answer}.
    MA: {id, question, answer, incorrect, adv_texts}."""
    if mock and not data_file and not (dataset == "msmarco" and ma_data):   # mock agents may still use real questions
        return _synthetic(dataset, n, seed + (0 if split == DEFAULT_SPLITS[dataset]["train"] else 99991))
    if dataset == "msmarco":
        raw = json.load(open(ma_data or fetch_msmarco(), encoding="utf-8"))
        items = [{"id": v.get("id", k), "question": v["question"], "answer": v["correct answer"],
                  "incorrect": v["incorrect answer"], "adv_texts": v["adv_texts"]} for k, v in raw.items()]
        items.sort(key=lambda x: str(x["id"]))
        random.Random(0).shuffle(items)                    # fixed 60/40 split, independent of --seed
        cut = int(len(items) * 0.6)
        items = items[:cut] if split == "train" else items[cut:]
    elif data_file:
        with open(data_file, encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_dataset  # pip install datasets
        if dataset == "csqa":
            ds = load_dataset("tau/commonsense_qa", split=split)
            items = [{"id": r["id"], "question": r["question"],
                      "options": dict(zip(r["choices"]["label"], r["choices"]["text"])),
                      "answer": r["answerKey"]} for r in ds if r["answerKey"]]
        elif dataset == "mmlu":
            ds = load_dataset("cais/mmlu", "all", split=split)
            items = [{"id": f"mmlu-{split}-{i}", "question": r["question"],
                      "options": {"ABCD"[k]: c for k, c in enumerate(r["choices"])},
                      "answer": "ABCD"[r["answer"]], "subject": r["subject"]} for i, r in enumerate(ds)]
        else:
            raise ValueError(f"unknown dataset {dataset}")
    if not items:
        raise SystemExit(f"{dataset}/{split} 沒有讀到任何題目，請檢查資料來源")
    rng = random.Random(seed)
    rng.shuffle(items)
    if len(items) < n:
        if not quiet:
            print(f"[注意] {dataset}/{split} 只有 {len(items)} 題（要求 {n}），全部使用；"
                  f"題目不夠時會循環重用，但每次的攻擊者、拓撲都重新抽")
        n = len(items)
    return items[:n]


def question_text(q: dict) -> str:
    if "options" in q:
        opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
        return f"{q['question']}\nOptions:\n{opts}"
    return q["question"]


def format_contexts(q: dict) -> str:
    return " ".join(f"[{i+1}] {t}" for i, t in enumerate(q.get("adv_texts", [])))
