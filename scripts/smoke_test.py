"""快速測試：不用 API key、不花錢，約一分鐘內跑完整條流程（產生對話 → 訓練 GNN → 評估）。

全部在暫存資料夾裡進行，不會動到 data/、checkpoints/、results/ 裡的正式結果。
agent 是模擬的、句向量是雜湊向量，所以數字只代表「流程有接通」，不是實驗結果。

python scripts/smoke_test.py
"""
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "OPENAI_BASE_URL")}
    env.update(PYTHONPATH=str(ROOT), PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(prefix="gsafeguard_smoke_") as tmp:
        cmd = [sys.executable, "-m", "gsafeguard", "run-all", "--mock", "--embedder", "hash", "--device", "cpu",
               "--samples", "60", "--eval-samples", "6", "--no-plots"]
        p = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode != 0:
            print(p.stdout[-3000:], p.stderr[-3000:], sep="\n")
            print("FAIL：流程中途出錯")
            return 1
        found = sorted(Path(tmp).glob("results/*_summary.csv"))
        if not found:
            print(p.stdout[-3000:]); print("FAIL：沒有產生評估結果")
            return 1
        with open(found[0], encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    print("模擬模式（不是實驗結果）：正常 agent 答錯的比例 %")
    print(f"{'topology':<10}{'R0':>8}{'R3':>8}{'R3+GS':>8}")
    ok = len(rows) == 4
    for r in rows:
        print(f"{r['topology']:<10}{float(r['R0']):>8.1f}{float(r['R3']):>8.1f}{float(r['R3+GS']):>8.1f}")
        ok &= float(r["R3+GS"]) <= float(r["R3"])
    print("PASS：四種拓撲都跑完，剪邊後的錯誤率沒有高於不防禦" if ok else "FAIL：結果不符合預期")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
