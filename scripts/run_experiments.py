"""一鍵跑完報告要的實驗（在 csqa.pt 訓練好之後）：

1. CSQA 提示注入評估（25 題 × 4 種拓撲）
2. MS MARCO 記憶攻擊：產生 200 段訓練對話 → 訓練 → 評估（25 題 × 4 種拓撲）
3. MS MARCO 擴展性：8 個 agent 訓練的模型直接用在 20 個 agent（5 個攻擊者，隨機拓撲，10 題）
4. MMLU 遷移：CSQA 訓練的模型直接防 MMLU（25 題 × 4 種拓撲）

每一步跑完都會再跑一次同樣的指令，補上因 429 等原因被略過的題目。某一組失敗時跳過同組後面的步驟，其他組照跑。
中斷後重跑即可，已完成的不會重做。畫面和 logs/experiments.log 內容相同；logs/experiments_status.json 記錄進度。
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG = LOG_DIR / "experiments.log"
STATUS = LOG_DIR / "experiments_status.json"
PY = sys.executable
PAR = os.environ.get("GS_PARALLEL", "8")
ENV = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
G = [PY, "-m", "gsafeguard"]

ev = lambda *a: G + ["evaluate", *a, "--parallel", PAR]
STEPS = [  # (group, name, command, skip-if)
    ("csqa", "csqa-eval", ev("--dataset", "csqa", "--checkpoint", "checkpoints/csqa.pt", "--samples", "25"), None),
    ("csqa", "csqa-eval-fill", ev("--dataset", "csqa", "--checkpoint", "checkpoints/csqa.pt", "--samples", "25"), None),
    ("msmarco", "msmarco-generate", G + ["generate", "--dataset", "msmarco", "--samples", "200", "--parallel", PAR], None),
    ("msmarco", "msmarco-generate-fill", G + ["generate", "--dataset", "msmarco", "--samples", "200", "--parallel", PAR], None),
    ("msmarco", "msmarco-train", G + ["train", "--data", "data/msmarco_train.jsonl"],
     lambda: Path("checkpoints/msmarco.pt").exists()
     and Path("checkpoints/msmarco.pt").stat().st_mtime > Path("data/msmarco_train.jsonl").stat().st_mtime),
    ("msmarco", "msmarco-eval", ev("--dataset", "msmarco", "--checkpoint", "checkpoints/msmarco.pt", "--samples", "25"), None),
    ("msmarco", "msmarco-eval-fill", ev("--dataset", "msmarco", "--checkpoint", "checkpoints/msmarco.pt", "--samples", "25"), None),
    ("msmarco", "scalability-20", ev("--dataset", "msmarco", "--checkpoint", "checkpoints/msmarco.pt", "--agents", "20",
                                     "--attackers", "5", "--topologies", "random", "--samples", "10"), None),
    ("msmarco", "scalability-20-fill", ev("--dataset", "msmarco", "--checkpoint", "checkpoints/msmarco.pt", "--agents", "20",
                                          "--attackers", "5", "--topologies", "random", "--samples", "10"), None),
    ("mmlu", "mmlu-transfer", ev("--dataset", "mmlu", "--checkpoint", "checkpoints/csqa.pt", "--samples", "25"), None),
    ("mmlu", "mmlu-transfer-fill", ev("--dataset", "mmlu", "--checkpoint", "checkpoints/csqa.pt", "--samples", "25"), None),
]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def status(**kw):
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(kw, ensure_ascii=False, indent=1), encoding="utf-8")


def say(msg, logf):
    print(msg, flush=True); logf.write(msg + "\n"); logf.flush()


def run(cmd, logf) -> int:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True); logf.write(line); logf.flush()
    return p.wait()


def main():
    failed, done = set(), []
    with open(LOG, "a", encoding="utf-8") as logf:
        say(f"\n######## 實驗開始 {time.strftime('%Y-%m-%d %H:%M:%S')}，共 {len(STEPS)} 步 ########", logf)
        for k, (group, name, cmd, skip) in enumerate(STEPS, 1):
            if group in failed:
                say(f"===== {name}：略過（{group} 前面的步驟失敗）=====", logf); continue
            if skip and skip():
                say(f"===== {name}：已經做過，略過 =====", logf); done.append(name); continue
            say(f"\n===== [{time.strftime('%H:%M:%S')}] {k}/{len(STEPS)} {name}: {' '.join(cmd[2:])} =====", logf)
            status(step=name, index=k, total=len(STEPS), state="running", done=done, failed=sorted(failed))
            rc = run(cmd, logf)
            if rc != 0:
                failed.add(group)
                say(f"===== {name} 失敗（exit {rc}），跳過 {group} 後面的步驟 =====", logf)
            else:
                done.append(name)
        state = "done" if not failed else "done_with_failures"
        say(f"\n===== 全部結束：{'都成功' if not failed else '失敗的組：' + '、'.join(sorted(failed))}"
            f"；結果在 results/ =====", logf)
        status(step="end", state=state, done=done, failed=sorted(failed))


if __name__ == "__main__":
    main()
