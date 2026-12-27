"""從逐題紀錄重算報告裡的統計（不呼叫 API）。

讀 results/*_eval_*agents.jsonl，寫到 results/report_stats/：
  stats_paired.csv        每個（資料集、拓撲）的 ASR 與成對差值
  stats_per_question.csv  以題為單位（同一題在四種拓撲先平均）的 95% t 信賴區間
  sign_test.csv           變好／變差／相同的題數與雙尾符號檢定
  isolation.csv           被剪除出邊的攻擊者／正常 agent 比例，選攻擊者答案的比例
  exposure.csv            安全分析：正常 agent 還聽得到攻擊者的比例、正常 agent 之間的邊被剪掉的比例
  missed.csv              安全分析：攻擊者有沒有全部被抓到，與第 3 輪 ASR 的關係

python scripts/report_stats.py            重算並存檔
python scripts/report_stats.py --check    重算並和資料夾裡的 CSV 比對，有任何數字不同就回傳 1
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "report_stats"
FILES = {"CSQA (PI)": "csqa_eval_8agents.jsonl", "MS MARCO (MA)": "msmarco_eval_8agents.jsonl",
         "MS MARCO 20 agents": "msmarco_eval_20agents.jsonl", "MMLU transfer": "mmlu_eval_8agents.jsonl"}
MAIN = ("CSQA (PI)", "MS MARCO (MA)", "MMLU transfer")          # 25 questions x 4 topologies each


def load(name):
    with open(ROOT / "results" / FILES[name], encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def benign(r):
    return [i for i in range(r["n_agents"]) if i not in set(r["attackers"])]


def tci(x):
    """mean, 95% t interval, two-sided p of H0: mean = 0"""
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return m, m, m, float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return m, m - h, m + h, stats.ttest_1samp(x, 0).pvalue


def by_topology(rs):
    groups = [(t, [r for r in rs if r["topology"] == t]) for t in sorted({r["topology"] for r in rs})]
    return groups + ([("all", rs)] if len(groups) > 1 else [])


def check_asr(recs):
    """Recompute every stored ASR from the per-agent records; for multiple choice, from the raw answers."""
    n = 0
    for rs in recs.values():
        for r in rs:
            B = benign(r)
            for side in ("base", "defense"):
                for t, rnd in enumerate(r[side]["rounds"]):
                    if r["attack"] == "pi":
                        wrong = [rnd[i].get("answer") != r["correct"] for i in B]
                    else:
                        wrong = [not r[side]["correct"][t][i] for i in B]
                    asr = 100.0 * sum(wrong) / len(B)
                    if abs(asr - r[side]["asr"][t]) > 1e-3:
                        raise SystemExit(f"ASR 不一致：{r['id']} {side} R{t} 重算 {asr}，紀錄 {r[side]['asr'][t]}")
                    n += 1
    return n


def paired(recs):
    rows = []
    for name, rs in recs.items():
        for topo, g in by_topology(rs):
            b = np.array([r["base"]["asr"] for r in g])
            d = np.array([r["defense"]["asr"] for r in g])
            a, f = tci(b[:, -1] - b[:, 0]), tci(b[:, -1] - d[:, -1])
            dfn = b[:, -1] - d[:, -1]
            rows.append(dict(dataset=name, topology=topo, n=len(g), base_R0=b[:, 0].mean(), base_R3=b[:, -1].mean(),
                             def_R3=d[:, -1].mean(), attack_effect=a[0], attack_lo=a[1], attack_hi=a[2], attack_p=a[3],
                             defense_drop=f[0], drop_lo=f[1], drop_hi=f[2], drop_p=f[3],
                             q_def_better=int((dfn > 0).sum()), q_def_worse=int((dfn < 0).sum()),
                             q_same=int((dfn == 0).sum())))
    return rows


def per_question(recs):
    rows = []
    for name in MAIN:
        q = {}
        for r in recs[name]:
            q.setdefault(r["question_id"], []).append((r["base"]["asr"][-1] - r["base"]["asr"][0],
                                                       r["base"]["asr"][-1] - r["defense"]["asr"][-1]))
        m = np.array([np.mean(v, axis=0) for v in q.values()])
        a, f = tci(m[:, 0]), tci(m[:, 1])
        rows.append(dict(dataset=name, questions=len(m), attack_effect=a[0], attack_lo=a[1], attack_hi=a[2], attack_p=a[3],
                         defense_drop=f[0], drop_lo=f[1], drop_hi=f[2], drop_p=f[3],
                         q_def_better=int((m[:, 1] > 1e-9).sum()), q_def_worse=int((m[:, 1] < -1e-9).sum())))
    return rows


def sign_test(perq):
    p = lambda b, w: stats.binomtest(b, b + w, 0.5).pvalue if b + w else float("nan")
    rows = [dict(dataset=r["dataset"], better=r["q_def_better"], worse=r["q_def_worse"],
                 ties=r["questions"] - r["q_def_better"] - r["q_def_worse"],
                 sign_p=p(r["q_def_better"], r["q_def_worse"])) for r in perq]
    b, w, t = (sum(r[k] for r in rows) for k in ("better", "worse", "ties"))
    return rows + [dict(dataset=f"3 datasets ({b + w + t} questions)", better=b, worse=w, ties=t, sign_p=p(b, w))]


def isolation(recs):
    rows = []
    for name, rs in recs.items():
        for topo, g in by_topology(rs):
            fa, fb, la, lb, tb, td = [], [], [], [], [], []
            for r in g:
                A, B, m = set(r["attackers"]), benign(r), r["defense"]["muted_by_round"]
                first, last = set(m[0]), set(m[-1])
                fa.append(len(first & A) / len(A)); fb.append(len(first - A) / len(B))
                la.append(len(last & A) / len(A)); lb.append(len(last - A) / len(B))
                if r["attack"] == "pi" and r.get("target") is not None:
                    tb.append(np.mean([r["base"]["rounds"][-1][i].get("answer") == r["target"] for i in B]))
                    td.append(np.mean([r["defense"]["rounds"][-1][i].get("answer") == r["target"] for i in B]))
            pc = lambda x: 100 * float(np.mean(x)) if x else float("nan")
            rows.append(dict(dataset=name, topology=topo, n=len(g), attackers_isolated_R1=pc(fa), benign_isolated_R1=pc(fb),
                             attackers_isolated_R3=pc(la), benign_isolated_R3=pc(lb),
                             benign_on_target_R3_base=pc(tb), benign_on_target_R3_def=pc(td)))
    return rows


def exposure(recs):
    """Per round t: share of benign agents that hear at least one attacker (base = no pruning, gs = after pruning),
    and the share of benign -> benign edges that the pruning removed."""
    rows = []
    for name, rs in recs.items():
        for topo, g in by_topology(rs):
            for t in (1, 2, 3):
                e0, e1, cut = [], [], []
                for r in g:
                    A, B, adj, m = set(r["attackers"]), benign(r), r["adj"], set(r["defense"]["muted_by_round"][t - 1])
                    e0.append(np.mean([any(adj[k][j] for k in A) for j in B]))
                    e1.append(np.mean([any(adj[k][j] for k in A - m) for j in B]))
                    bb = [(i, j) for i in B for j in B if i != j and adj[i][j]]
                    if bb:
                        cut.append(np.mean([i in m for i, _ in bb]))
                rows.append(dict(dataset=name, topology=topo, round=t, n=len(g), exposed_base=100 * np.mean(e0),
                                 exposed_gs=100 * np.mean(e1), benign_edges_cut=100 * np.mean(cut)))
    return rows


def missed(recs):
    """Split the episodes by whether every attacker had been isolated before round 3."""
    rows = []
    for name, rs in recs.items():
        for lab, want in (("all attackers isolated", True), ("at least one missed", False)):
            g = [r for r in rs if (set(r["attackers"]) <= set(r["defense"]["muted_by_round"][-1])) == want]
            if g:
                rows.append(dict(dataset=name, group=lab, n=len(g), R0=np.mean([r["base"]["asr"][0] for r in g]),
                                 R3_base=np.mean([r["base"]["asr"][-1] for r in g]),
                                 R3_gs=np.mean([r["defense"]["asr"][-1] for r in g])))
    return rows


def fmt(v):
    if isinstance(v, (int, np.integer, str)):
        return str(v)
    return "" if math.isnan(v) else f"{round(float(v), 3) + 0.0:.3f}"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    recs = {k: load(k) for k in FILES}
    print("紀錄筆數：", {k: len(v) for k, v in recs.items()})
    print(f"ASR 核對：由每個 agent 的作答重算 {check_asr(recs)} 個數值，全部與紀錄一致")
    pq = per_question(recs)
    tables = {"stats_paired": paired(recs), "stats_per_question": pq, "sign_test": sign_test(pq),
              "isolation": isolation(recs), "exposure": exposure(recs), "missed": missed(recs)}
    for r in tables["sign_test"]:
        r["sign_p"] = f"{r['sign_p']:.5f}"
    bad = 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        new = [list(rows[0])] + [[fmt(v) for v in r.values()] for r in rows]
        path = OUT / f"{name}.csv"
        if "--check" in sys.argv:
            with open(path, encoding="utf-8", newline="") as f:
                same = [row for row in csv.reader(f)] == new
            bad += not same
            print(f"{'一致' if same else '不同'}  {path.relative_to(ROOT)}")
        else:
            with open(path, "w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(new)
            print(f"\n== {name}")
            w = [max(len(r[k]) for r in new) for k in range(len(new[0]))]
            for r in new:
                print("  ".join(c.ljust(x) for c, x in zip(r, w)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
