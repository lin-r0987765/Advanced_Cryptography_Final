"""把 results/、checkpoints/、logs/ 裡的數字整理成 docs/RESULTS.md（只排版，不做新的計算）。

python scripts/make_tables.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
f1, f3 = (lambda x: f"{float(x):.1f}"), (lambda x: f"{float(x):.3f}")
EVAL = [("CSQA（提示注入）", "csqa_eval_8agents"), ("MS MARCO（記憶攻擊）", "msmarco_eval_8agents"),
        ("MMLU（以 CSQA 訓練的 GNN 直接防禦）", "mmlu_eval_8agents"), ("MS MARCO，20 個 agent／5 個攻擊者", "msmarco_eval_20agents")]


def rows(p):
    with open(ROOT / p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(head, body):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in body] + [""]


def main():
    out = ["# 完整結果表", "", "由 `python scripts/make_tables.py` 從結果檔產生。ASR＝正常 agent 答錯的比例（%），越低越好；GS＝G-Safeguard。", ""]
    for k, (name, f) in enumerate(EVAL, 1):
        rs = rows(f"results/{f}_summary.csv")
        out += [f"## {k}. {name}", "", f"每種拓撲 {rs[0]['episodes']} 題。", ""]
        out += table(["拓撲", "R0", "R1", "R2", "R3", "R1+GS", "R2+GS", "R3+GS", "R3 降幅"],
                     [[r["topology"]] + [f1(r[c]) for c in ("R0", "R1", "R2", "R3", "R1+GS", "R2+GS", "R3+GS", "drop_R3")] for r in rs])
        out += ["R0 之後的攻擊者偵測（門檻 0.5）：", ""]
        out += table(["拓撲", "Accuracy", "Precision", "Recall", "F1", "AUC"],
                     [[r["topology"]] + [f3(r[f"detect_R0_{m}"]) for m in ("acc", "precision", "recall", "f1", "auc")] for r in rs])
    out += ["## 5. GNN 驗證集各輪偵測", "", "MS MARCO 的驗證對話與訓練對話題目重複，1.000 高估了對新題目的能力。", ""]
    body = []
    for name, f in (("CSQA", "csqa"), ("MS MARCO", "msmarco")):
        d = json.loads((ROOT / f"checkpoints/{f}.json").read_text(encoding="utf-8"))
        body += [[name, r] + [f3(m[c]) for c in ("acc", "precision", "recall", "f1", "auc")] for r, m in d["val_by_round"].items()]
    out += table(["資料集", "輪次", "Accuracy", "Precision", "Recall", "F1", "AUC"], body)
    out += ["## 6. CSQA 超參數比較（同一個訓練／驗證切分）", ""]
    out += table(["名稱", "維度×頭數", "dropout", "weight decay", "學習率", "epoch", "參數量", "最佳 epoch", "F1", "AUC"],
                 [[r["name"], f"{r['hidden']}×{r['heads']}", r["dropout"], r["weight_decay"], r["lr"], r["epochs"], f"{int(r['params']):,}",
                   r["best_epoch"], f3(r["val_f1"]), f3(r["val_auc"])] for r in sorted(rows("logs/tune_csqa.csv"), key=lambda r: -float(r["val_f1"]))])
    k = 7
    for name, f in (("統計檢定：以題為單位", "stats_per_question"), ("符號檢定", "sign_test"), ("被剪除出邊的比例（%）", "isolation"),
                    ("曝露率：還聽得到攻擊者的正常 agent（%）", "exposure"), ("攻擊者全部被隔離與否", "missed"), ("偽裝測試（%）", "disguise")):
        rs = rows(f"results/report_stats/{f}.csv")
        out += [f"## {k}. {name}", "", f"來源：`results/report_stats/{f}.csv`", ""] + table(list(rs[0]), [list(r.values()) for r in rs])
        k += 1
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("docs/RESULTS.md")


if __name__ == "__main__":
    main()
