"""一鍵調參（CSQA）：用同一份訓練資料、同一個訓練/驗證切分，比較幾組 GNN 超參數。

挑「驗證 F1 最高」的一組（同分看 AUC），複製成 checkpoints/csqa.pt 給 serve / evaluate 用。
每組的模型留在 checkpoints/tune/，比較表存在 logs/tune_csqa.csv。
驗證集是從訓練資料切出來的；正式評估（evaluate）用的是另外的題目，所以這裡挑模型不會污染評估。
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
DATA = "data/csqa_train.jsonl"
TUNE = ROOT / "checkpoints" / "tune"
LOG_DIR = ROOT / "logs"
LOG = LOG_DIR / "tune_csqa.log"
STATUS = LOG_DIR / "tune_csqa_status.json"
PY = sys.executable
ENV = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

# name: (hidden per head, heads, dropout, weight decay, lr, epochs)
GRID = {
    "default_h64x4":        (64, 4, 0.1, 2e-4, 1e-3, 20),   # 目前 csqa.pt 的設定
    "official_h128x8":      (128, 8, 0.2, 2e-4, 1e-3, 20),  # 官方程式：hidden 1024 = 128 × 8 heads，dropout 0.2
    "h64x4_d03_wd1e-3":     (64, 4, 0.3, 1e-3, 1e-3, 20),
    "h64x4_d05_lr5e-4":     (64, 4, 0.5, 1e-3, 5e-4, 30),
    "h32x2_d03_wd1e-3":     (32, 2, 0.3, 1e-3, 1e-3, 20),
    "h32x2_d05_wd5e-3":     (32, 2, 0.5, 5e-3, 1e-3, 30),
    "h16x2_d03_wd1e-3":     (16, 2, 0.3, 1e-3, 1e-3, 30),
    "h32x4_d05_lr5e-4_e40": (32, 4, 0.5, 1e-3, 5e-4, 40),
}

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def status(**kw):
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(kw, ensure_ascii=False, indent=1), encoding="utf-8")


def say(msg, logf):
    print(msg, flush=True); logf.write(msg + "\n"); logf.flush()


def main():
    LOG_DIR.mkdir(exist_ok=True); TUNE.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(LOG, "a", encoding="utf-8") as logf:
        say(f"\n######## 調參開始 {time.strftime('%Y-%m-%d %H:%M:%S')}，共 {len(GRID)} 組 ########", logf)
        for k, (name, (h, heads, do, wd, lr, ep)) in enumerate(GRID.items(), 1):
            out = TUNE / f"{name}.pt"
            cmd = [PY, "-m", "gsafeguard", "train", "--data", DATA, "--out", str(out), "--hidden", str(h),
                   "--heads", str(heads), "--dropout", str(do), "--weight-decay", str(wd), "--lr", str(lr),
                   "--epochs", str(ep)]
            say(f"\n===== [{time.strftime('%H:%M:%S')}] {k}/{len(GRID)} {name} =====", logf)
            status(step=name, index=k, total=len(GRID), state="running")
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV,
                               text=True, encoding="utf-8", errors="replace")
            logf.write(p.stdout); logf.flush()
            if p.returncode != 0:
                say(p.stdout[-2000:], logf)
                say(f"===== {name} 失敗（exit {p.returncode}）=====", logf)
                status(step=name, state="failed", returncode=p.returncode)
                sys.exit(p.returncode)
            meta = json.load(open(out.with_suffix(".json"), encoding="utf-8"))
            best = max(meta["history"], key=lambda r: r["val_f1"])
            vr = meta["val_by_round"]
            row = {"name": name, "hidden": h, "heads": heads, "dropout": do, "weight_decay": wd, "lr": lr,
                   "epochs": ep, "params": meta["n_params"], "best_epoch": best["epoch"],
                   "val_f1": round(best["val_f1"], 4), "val_auc": round(best["val_auc"], 4),
                   "val_precision": round(best["val_precision"], 4), "val_recall": round(best["val_recall"], 4),
                   **{f"f1_{r}": round(m["f1"], 4) for r, m in vr.items()}}
            rows.append(row)
            say(f"  參數 {row['params']:,}，最佳 epoch {row['best_epoch']}：val F1 {row['val_f1']:.4f}，AUC {row['val_auc']:.4f}"
                f"（P {row['val_precision']:.3f} / R {row['val_recall']:.3f}）", logf)

        with open(LOG_DIR / "tune_csqa.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        win = max(rows, key=lambda r: (r["val_f1"], r["val_auc"]))
        say("\n名稱                     參數        F1      AUC   最佳epoch", logf)
        for r in sorted(rows, key=lambda r: (-r["val_f1"], -r["val_auc"])):
            say(f"{r['name']:<24}{r['params']:>9,}  {r['val_f1']:.4f}  {r['val_auc']:.4f}  {r['best_epoch']:>4}", logf)
        for ext in (".pt", ".json"):
            shutil.copyfile(TUNE / f"{win['name']}{ext}", ROOT / "checkpoints" / f"csqa{ext}")
        say(f"\n===== 調參完成：最佳是 {win['name']}（val F1 {win['val_f1']:.4f}，AUC {win['val_auc']:.4f}），"
            f"已複製成 checkpoints/csqa.pt =====", logf)
        status(step="done", state="done", best=win["name"])


if __name__ == "__main__":
    main()
