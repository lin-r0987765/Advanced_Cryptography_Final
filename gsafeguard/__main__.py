"""Command line:  python -m gsafeguard <command> [options]

  check-api   測試 API（base_url / model / key）是否能用
  generate    讓 MAS 在沒有防禦的情況下被攻擊，產生訓練用對話
  train       把對話轉成發言圖，訓練 GNN
  evaluate    在 chain / tree / star / random 上跑「沒防禦 vs. 有 G-Safeguard」並計算 ASR
  summarize   把評估結果整理成表格和圖
  run-all     依序執行 generate → train → evaluate（含 summarize）
  serve       即時視覺化：在瀏覽器裡用你的 API 跑一題，動態顯示每個步驟
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from .utils import load_env_file


def _llm_opts(p):
    g = p.add_argument_group("LLM")
    g.add_argument("--model", default=os.environ.get("GS_MODEL", "gpt-6-luna"))
    g.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL") or os.environ.get("BASE_URL"))
    g.add_argument("--api-key-env", default="OPENAI_API_KEY", help="存放 API key 的環境變數名稱")
    g.add_argument("--concurrency", type=int, default=int(os.environ.get("GS_CONCURRENCY", 8)),
                   help="同時送出的 API 請求數")
    g.add_argument("--temperature", type=float, default=None, help="不設就用模型預設值")
    g.add_argument("--max-tokens", type=int, default=None)
    g.add_argument("--reasoning-effort", default=None, help="推理模型可設 low / medium / high")
    g.add_argument("--timeout", type=float, default=120.0)
    g.add_argument("--mock", action="store_true", help="用模擬 agent 測流程（不呼叫 API，結果不能當實驗數據）")


def _mas_opts(p, samples):
    g = p.add_argument_group("MAS")
    g.add_argument("--dataset", choices=["csqa", "mmlu", "msmarco"], default="csqa")
    g.add_argument("--samples", type=int, default=samples)
    g.add_argument("--agents", type=int, default=8)
    g.add_argument("--attackers", default="3", help="攻擊者人數，例如 3；也可給範圍 1-4（每段對話隨機）")
    g.add_argument("--rounds", type=int, default=3, help="R0 之後再討論幾輪")
    g.add_argument("--parallel", type=int, default=4, help="同時進行幾段對話")
    g.add_argument("--ma-data", default=None, help="記憶攻擊資料：官方 repo 的 MA/datasets/msmarco.json")
    g.add_argument("--data-file", default=None, help="自備題目 JSONL（id, question, options, answer）")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", default=None)


def _train_opts(p, with_data=True):
    g = p.add_argument_group("GNN")
    if with_data:
        g.add_argument("--data", required=True)
        g.add_argument("--out", default=None)
        g.add_argument("--seed", type=int, default=42)
    g.add_argument("--embedder", choices=["sbert", "hash"], default="sbert")
    g.add_argument("--epochs", type=int, default=20)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=2e-4)
    g.add_argument("--hidden", type=int, default=64)
    g.add_argument("--heads", type=int, default=4)
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--device", default="auto")


def _eval_opts(p, with_ckpt=True):
    g = p.add_argument_group("evaluate")
    if with_ckpt:
        g.add_argument("--checkpoint", required=True)
        g.add_argument("--device", default="auto")
    g.add_argument("--topologies", nargs="+", default=["chain", "tree", "star", "random"])
    g.add_argument("--density", type=float, default=0.5, help="random 拓撲的邊密度")
    g.add_argument("--threshold", type=float, default=0.5)
    g.add_argument("--no-plots", action="store_true")


def main(argv=None):
    load_env_file()
    ap = argparse.ArgumentParser(prog="python -m gsafeguard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check-api"); _llm_opts(p); p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("generate"); _llm_opts(p); _mas_opts(p, 200)
    p = sub.add_parser("train"); _train_opts(p); p.add_argument("--threshold", type=float, default=0.5)
    p = sub.add_parser("evaluate"); _llm_opts(p); _mas_opts(p, 25); _eval_opts(p)
    p = sub.add_parser("summarize"); p.add_argument("results", nargs="+")
    p.add_argument("--checkpoint", default=None); p.add_argument("--out-dir", default="results")
    p = sub.add_parser("run-all"); _llm_opts(p); _mas_opts(p, 200); _train_opts(p, with_data=False); _eval_opts(p, False)
    p.add_argument("--eval-samples", type=int, default=25, help="評估時每種拓撲幾題")
    p = sub.add_parser("serve"); _llm_opts(p)
    p.add_argument("--host", default="127.0.0.1", help="預設只讓本機連線")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--data-file", default=None)
    p.add_argument("--ma-data", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="每次跑完的紀錄存到這裡（預設 results/live_runs.jsonl）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mock-delay", type=float, default=1.0, help="模擬模式下每次呼叫的等待秒數，方便看動畫")
    p.add_argument("--no-browser", action="store_true", help="不要自動打開瀏覽器")
    p.add_argument("--open", default="", help="瀏覽器要打開的頁面，例如 sandbox（偵測沙盒）")

    a = ap.parse_args(argv)
    from . import pipeline
    from .llm import LLMError
    try:
        _run(a, pipeline)
    except LLMError as e:
        print(f"\n[錯誤] {e}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\n[中斷] 已完成的部分都存好了，重跑同一個指令會從中斷處接著做", flush=True)
        return 130


def _run(a, pipeline):
    if a.cmd == "check-api":
        asyncio.run(pipeline.check_api(a))
    elif a.cmd == "generate":
        asyncio.run(pipeline.generate(a))
    elif a.cmd == "train":
        pipeline.train(a)
    elif a.cmd == "evaluate":
        asyncio.run(pipeline.evaluate(a))
    elif a.cmd == "summarize":
        from .summarize import summarize
        summarize(a.results, a.out_dir, a.checkpoint)
    elif a.cmd == "serve":
        from .web import serve
        serve(a)
    elif a.cmd == "run-all":
        out_train = a.out or f"data/{a.dataset}_train.jsonl"
        a.out = out_train
        asyncio.run(pipeline.generate(a))
        a.data, a.out = out_train, f"checkpoints/{a.dataset}.pt"
        a.checkpoint = pipeline.train(a)
        a.samples, a.out = a.eval_samples, None
        asyncio.run(pipeline.evaluate(a))


if __name__ == "__main__":
    sys.exit(main())
