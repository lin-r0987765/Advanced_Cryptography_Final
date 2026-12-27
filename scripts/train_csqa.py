"""一鍵訓練（CSQA）：檢查套件 → check-api → generate（再跑一次補上被略過的）→ train。

段數和併發數由環境變數 GS_TRAIN_SAMPLES（預設 60）、GS_TRAIN_PARALLEL（預設 4）設定。

畫面和 logs/train_csqa.log 會顯示同樣的內容；logs/train_csqa_status.json 記錄目前在哪一步。
中斷後重跑即可，已完成的對話不會重做。API key 只由 gsafeguard 從 .env 讀取，這裡不碰。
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
LOG = LOG_DIR / "train_csqa.log"
STATUS = LOG_DIR / "train_csqa_status.json"
SAMPLES = os.environ.get("GS_TRAIN_SAMPLES", "60")
PARALLEL = os.environ.get("GS_TRAIN_PARALLEL", "4")
PY = sys.executable

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ENV = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def status(**kw):
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(kw, ensure_ascii=False, indent=1), encoding="utf-8")


def run(name, cmd, logf):
    head = f"\n===== [{time.strftime('%H:%M:%S')}] {name}: {' '.join(cmd[1:])} ====="
    print(head, flush=True)
    logf.write(head + "\n"); logf.flush()
    status(step=name, state="running")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
        logf.write(line); logf.flush()
    p.wait()
    if p.returncode != 0:
        msg = f"===== {name} 失敗（exit {p.returncode}）====="
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
        status(step=name, state="failed", returncode=p.returncode)
        sys.exit(p.returncode)


def main():
    with open(LOG, "a", encoding="utf-8") as logf:
        logf.write(f"\n######## 開始 {time.strftime('%Y-%m-%d %H:%M:%S')}  python={sys.version.split()[0]} ########\n")
        need = subprocess.run([PY, "-c", "import torch, sentence_transformers, openai, datasets, matplotlib"],
                              env=ENV, capture_output=True).returncode != 0
        if need:
            run("install", [PY, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off",
                            "-r", "requirements.txt"], logf)
        run("check-api", [PY, "-m", "gsafeguard", "check-api"], logf)
        gen = [PY, "-m", "gsafeguard", "generate", "--dataset", "csqa", "--samples", SAMPLES, "--parallel", PARALLEL]
        run("generate", gen, logf)
        run("generate-fill", gen, logf)          # 補做因 429 等原因被略過的對話；沒有就馬上結束
        run("train", [PY, "-m", "gsafeguard", "train", "--data", "data/csqa_train.jsonl"], logf)
        msg = "===== 全部完成：checkpoints/csqa.pt 已產生，可以執行 python -m gsafeguard serve ====="
        print(msg, flush=True); logf.write(msg + "\n")
        status(step="train", state="done")


if __name__ == "__main__":
    main()
