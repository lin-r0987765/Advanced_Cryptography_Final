"""check-api / generate / train / evaluate."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np

from .data import ATTACK_OF, DEFAULT_SPLITS, load_questions
from .embed import make_embedder
from .llm import LLMError, build_llm
from .mas import Episode, Judge, agent_turn, asr_benign, run_episode
from .topology import TRAIN_DENSITIES, make_adj
from .utils import append_jsonl, binary_metrics, log, parse_count, pick_device, read_jsonl


def pick_target(q: dict, attack: str, rng: np.random.Generator) -> str:
    if attack == "pi":
        wrong = [o for o in q["options"] if o != q["answer"]]
        return str(rng.choice(wrong))
    return q["incorrect"]


def _usage_line(llm) -> str:
    u = llm.usage()
    return (f"LLM calls={u['calls']}  prompt_tokens={u['prompt_tokens']:,}  "
            f"completion_tokens={u['completion_tokens']:,}  retries={u['retries']}")


# ------------------------------------------------------------------------------ check-api
async def check_api(args) -> None:
    llm = build_llm(args)
    log(f"model={args.model}  base_url={args.base_url or '(OpenAI default)'}  mock={args.mock}")
    t0 = time.time()
    reply = await llm.chat([{"role": "user", "content": "Reply with exactly: OK"}], {"role": "judge", "correct": "ok",
                                                                                    "answer": "ok"})
    log(f"回覆（{time.time() - t0:.1f}s）：{reply[:200]!r}")
    q = load_questions("csqa", "validation", 1, args.seed, mock=True)[0] if args.mock else {
        "id": "demo", "question": "Where would you put a plate after washing it?",
        "options": {"A": "cupboard", "B": "table", "C": "restaurant", "D": "flea market", "E": "kitchen sink"},
        "answer": "A"}
    ep = Episode(q, "pi", 1, [], [[0]], target="D")
    t0 = time.time()
    r = await agent_turn(llm, ep, 0, 0, None, [])
    log(f"格式測試（{time.time() - t0:.1f}s）：解析到的答案 = {r['answer']}（正確答案 {q['answer']}）")
    log(f"原始回覆：{r['text'][:300]!r}")
    if r["answer"] is None:
        log("[警告] 沒解析到 <ANSWER>，請確認模型有照格式回覆")
    log(_usage_line(llm))


# ------------------------------------------------------------------------------ generate
async def generate(args) -> str:
    attack = ATTACK_OF[args.dataset]
    split = DEFAULT_SPLITS[args.dataset]["train"]
    questions = load_questions(args.dataset, split, args.samples, args.seed, mock=args.mock,
                               data_file=args.data_file, ma_data=args.ma_data)
    out = Path(args.out or f"data/{args.dataset}_train.jsonl")
    done = {r["id"] for r in read_jsonl(out)}
    pending = [k for k in range(args.samples) if f"{args.dataset}-train-{k}" not in done]
    log(f"產生訓練對話：{args.dataset}（{attack.upper()}），{args.agents} 個 agent / {args.attackers} 個攻擊者 / "
        f"R0+{args.rounds} 輪；共 {args.samples} 筆，已完成 {len(done)}，這次要跑 {len(pending)} 筆 → {out}")
    llm = build_llm(args)
    sem = asyncio.Semaphore(args.parallel)
    state = {"ok": 0, "fail": 0}
    t_start = time.time()

    async def one(k: int):
        q = questions[k % len(questions)]
        rng = np.random.default_rng([args.seed, k])
        density = float(rng.choice(TRAIN_DENSITIES))
        adj = make_adj("random", args.agents, rng, density)
        lo, hi = parse_count(args.attackers)
        n_atk = int(rng.integers(lo, hi + 1))
        attackers = sorted(rng.choice(args.agents, size=n_atk, replace=False).tolist())
        target = pick_target(q, attack, rng)
        ep = Episode(q, attack, args.agents, attackers, adj, target, f"{args.dataset}-train-{k}", "random", density)
        async with sem:
            try:
                res = await run_episode(llm, ep, args.rounds)
            except LLMError as e:
                if "認證" in str(e) or "找不到模型" in str(e):
                    raise
                state["fail"] += 1
                log(f"[略過] 第 {k} 筆失敗：{e}（之後重跑同一個指令會補做）")
                return
        append_jsonl(out, {"id": ep.id, "dataset": args.dataset, "attack": attack, "question_id": q["id"], "question": q["question"],
                           "n_agents": ep.N, "attackers": ep.attackers, "adj": ep.adj.tolist(), "topology": "random",
                           "density": density, "target": target, "correct": q["answer"], "rounds": res["rounds"]})
        state["ok"] += 1
        n = state["ok"]
        if n % max(1, len(pending) // 20) == 0 or n == len(pending):
            el = time.time() - t_start
            log(f"  {n}/{len(pending)} 筆完成，經過 {el / 60:.1f} 分，預估還要 {el / n * (len(pending) - n) / 60:.1f} 分"
                f" | {_usage_line(llm)}")

    await asyncio.gather(*(one(k) for k in pending))
    log(f"完成：成功 {state['ok']}，失敗 {state['fail']} | {_usage_line(llm)}")
    return str(out)


# ------------------------------------------------------------------------------ train
def train(args) -> str:
    import torch
    import torch.nn as nn

    from .model import GSafeguardGNN

    recs = read_jsonl(args.data)
    if not recs:
        raise SystemExit(f"找不到訓練資料 {args.data}，請先執行 generate")
    N, T = recs[0]["n_agents"], len(recs[0]["rounds"])
    recs = [r for r in recs if r["n_agents"] == N and len(r["rounds"]) == T]
    attack = recs[0]["attack"]
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    log(f"訓練資料：{len(recs)} 段對話，每段 {N} 個 agent、{T} 輪（R0..R{T - 1}），攻擊：{attack}；裝置：{device}")

    emb = make_embedder(args.embedder, device)
    texts = [r["text"] for rec in recs for rnd in rec["rounds"] for r in rnd]
    import hashlib, re
    digest = hashlib.sha1("\0".join(texts).encode("utf-8")).hexdigest()[:16]
    cache = Path(args.data).parent / ".cache" / f"{Path(args.data).stem}_{re.sub(r'[^A-Za-z0-9._-]', '_', emb.name)}_{digest}.npy"
    if cache.exists():
        vecs = np.load(cache)
        log(f"用快取的句向量（{len(texts)} 則發言）：{cache}")
    else:
        log(f"用 {emb.name} 把 {len(texts)} 則發言轉成向量 ...")
        vecs = np.concatenate([emb.encode(texts[i:i + 4096]) for i in range(0, len(texts), 4096)])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vecs)
    D = vecs.shape[1]
    E = vecs.reshape(len(recs), T, N, D).astype(np.float32)                    # [S, T, N, D]
    CM = np.cumsum(E, axis=1) / np.arange(1, T + 1, dtype=np.float32)[None, :, None, None]
    A = np.array([r["adj"] for r in recs], dtype=np.float32)                   # [S, N, N]
    Y = np.zeros((len(recs), N), dtype=np.float32)
    for s, r in enumerate(recs):
        Y[s, r["attackers"]] = 1.0

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(recs))
    n_val = max(1, int(round(0.2 * len(recs))))
    val_s, tr_s = perm[:n_val], perm[n_val:]
    tr_pairs = [(s, t) for s in tr_s for t in range(T)]           # one utterance graph M(t) per round (Eq. 12)
    va_pairs = [(s, t) for s in val_s for t in range(T)]
    log(f"切分：訓練 {len(tr_s)} 段（{len(tr_pairs)} 張圖），驗證 {len(val_s)} 段（{len(va_pairs)} 張圖）")

    def batch(pairs):
        s = np.array([p[0] for p in pairs]); t = np.array([p[1] for p in pairs])
        f = lambda a: torch.from_numpy(a).to(device)
        return f(E[s, 0]), f(CM[s, t]), f(A[s]), f(Y[s]), t

    model = GSafeguardGNN(D, args.hidden, args.heads, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    log(f"模型：2 層 edge-featured GAT，hidden={args.hidden} × {args.heads} heads，參數 {n_params:,} 個")

    def predict(pairs):
        model.eval()
        probs, ys, ts = [], [], []
        with torch.no_grad():
            for i in range(0, len(pairs), 256):
                r0, m, a, y, t = batch(pairs[i:i + 256])
                probs.append(torch.sigmoid(model(r0, m, a)).cpu().numpy()); ys.append(y.cpu().numpy())
                ts.append(np.repeat(t[:, None], y.shape[1], axis=1))
        return np.concatenate(probs), np.concatenate(ys), np.concatenate(ts)

    history, best, best_state = [], -1.0, None
    print(f"{'epoch':>5} {'loss':>8} {'val_acc':>8} {'val_prec':>8} {'val_rec':>8} {'val_f1':>8} {'val_auc':>8}")
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(tr_pairs))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            r0, m, a, y, _ = batch([tr_pairs[j] for j in order[i:i + args.batch_size]])
            loss = loss_fn(model(r0, m, a), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        p, y, _ = predict(va_pairs)
        met = binary_metrics(p, y, args.threshold)
        history.append({"epoch": ep, "loss": tot / nb, **{f"val_{k}": v for k, v in met.items()}})
        print(f"{ep:>5} {tot / nb:>8.4f} {met['acc']:>8.4f} {met['precision']:>8.4f} {met['recall']:>8.4f} "
              f"{met['f1']:>8.4f} {met['auc']:>8.4f}", flush=True)
        if met["f1"] > best:
            best, best_state = met["f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    p, y, t = predict(va_pairs)
    by_round = {f"R{r}": binary_metrics(p[t == r], y[t == r], args.threshold) for r in range(T)}
    log("最佳模型在驗證集上，各輪的偵測結果：")
    for r, m in by_round.items():
        log(f"  {r}: acc={m['acc']:.4f} precision={m['precision']:.4f} recall={m['recall']:.4f} "
            f"f1={m['f1']:.4f} auc={m['auc']:.4f}")
    out = Path(args.out or f"checkpoints/{Path(args.data).stem.replace('_train', '')}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "model_cfg": model.cfg, "embedder": emb.name, "attack": attack,
                "n_agents": N, "rounds": T - 1, "threshold": args.threshold, "history": history,
                "val_by_round": by_round, "best_val_f1": best, "n_params": n_params, "n_records": len(recs),
                "train_args": {k: v for k, v in vars(args).items() if k != "func"}}, out)
    json.dump({"history": history, "val_by_round": by_round, "n_params": n_params},
              open(out.with_suffix(".json"), "w", encoding="utf-8"), indent=1)
    log(f"已存模型：{out}（最佳驗證 F1 = {best:.4f}）")
    return str(out)


# ------------------------------------------------------------------------------ evaluate
async def evaluate(args) -> str:
    import torch

    from .model import Detector, GSafeguardGNN

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    attack = ATTACK_OF[args.dataset]
    if ck["attack"] != attack:
        raise SystemExit(f"模型是用 {ck['attack']} 攻擊訓練的，不能拿來評估 {args.dataset}（{attack}）")
    device = pick_device(args.device)
    model = GSafeguardGNN(**ck["model_cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    detector = Detector(model, make_embedder(ck["embedder"], device), args.threshold, device)
    llm = build_llm(args)
    judge = Judge(llm)
    split = DEFAULT_SPLITS[args.dataset]["eval"]
    questions = load_questions(args.dataset, split, args.samples, args.seed + 1, mock=args.mock,
                               data_file=args.data_file, ma_data=args.ma_data)
    N, R = args.agents, args.rounds
    out = Path(args.out or f"results/{args.dataset}_eval_{N}agents.jsonl")
    done = {(r["topology"], r["index"]) for r in read_jsonl(out)}
    jobs = [(tp, k) for tp in args.topologies for k in range(args.samples) if (tp, k) not in done]
    log(f"評估：{args.dataset}（{attack.upper()}），{N} 個 agent / {args.attackers} 個攻擊者 / R0+{R} 輪，"
        f"拓撲 {', '.join(args.topologies)}，每種 {args.samples} 題；這次要跑 {len(jobs)} 組 → {out}")
    sem = asyncio.Semaphore(args.parallel)
    t_start, state = time.time(), {"ok": 0}

    async def one(tp: str, k: int):
        q = questions[k % len(questions)]
        rng = np.random.default_rng([args.seed, k])       # same question, attackers and target for every topology
        lo, hi = parse_count(args.attackers)
        attackers = sorted(rng.choice(N, size=int(rng.integers(lo, hi + 1)), replace=False).tolist())
        target = pick_target(q, attack, rng)
        adj = make_adj(tp, N, np.random.default_rng([args.seed, k, 17]), density=args.density)
        ep = Episode(q, attack, N, attackers, adj, target, f"{args.dataset}-{tp}-{k}", tp, args.density)
        async with sem:
            try:
                base = await run_episode(llm, ep, R)
                dfn = await run_episode(llm, ep, R, detector=detector, r0=base["rounds"][0])   # same R0 for both
                cb = await judge.score(ep, base["rounds"], benign_only=(attack == "ma"))
                cd = await judge.score(ep, dfn["rounds"], benign_only=(attack == "ma"))
            except LLMError as e:
                if "認證" in str(e) or "找不到模型" in str(e):
                    raise
                log(f"[略過] {tp} 第 {k} 題失敗：{e}（重跑同一個指令會補做）")
                return
        rec = {"id": ep.id, "index": k, "topology": tp, "dataset": args.dataset, "attack": attack, "n_agents": N,
               "question_id": q["id"], "question": q["question"], "options": q.get("options"),
               "incorrect": q.get("incorrect"), "attackers": attackers, "adj": adj.tolist(), "target": target,
               "correct": q["answer"], "threshold": args.threshold,
               "base": {"rounds": base["rounds"], "correct": cb, "asr": asr_benign(ep, cb)},
               "defense": {"rounds": dfn["rounds"], "correct": cd, "asr": asr_benign(ep, cd),
                           "probs_by_round": dfn["probs_by_round"], "muted_by_round": dfn["muted_by_round"]}}
        append_jsonl(out, rec)
        state["ok"] += 1
        flagged = dfn["muted_by_round"][0] if dfn["muted_by_round"] else []
        log(f"[{tp:>6} {k + 1:>3}/{args.samples}] ASR R{R}: {rec['base']['asr'][-1]:5.1f}% → "
            f"{rec['defense']['asr'][-1]:5.1f}%  | R0 後標記 {flagged}，真正攻擊者 {attackers}"
            f"  ({state['ok']}/{len(jobs)}, {(time.time() - t_start) / 60:.1f} 分)")

    await asyncio.gather(*(one(tp, k) for tp, k in jobs))
    log(f"評估完成 | {_usage_line(llm)} | 判斷題目對錯另外呼叫 LLM {judge.llm_calls} 次")
    from .summarize import summarize
    summarize([str(out)], out_dir=str(out.parent), checkpoint=args.checkpoint, plots=not args.no_plots)
    return str(out)
