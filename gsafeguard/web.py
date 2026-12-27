"""Live view:  python -m gsafeguard serve

Also serves /sandbox: edit any agent's utterances or the edges of a recorded dialogue and see the GNN's scores
again at once, with no API call.

Runs one MAS episode at a time with your own API (base URL, model and key as for the other commands) and
streams every step to a page in your browser: each LLM call and reply, SentenceBERT, the GNN scores, the
pruned edges and the ASR. Standard library only (http.server + Server-Sent Events); listens on 127.0.0.1.
The API key never leaves this process: the page only receives the agents' replies and the scores.
"""
from __future__ import annotations

import asyncio
import json
import random
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .data import ATTACK_OF, DEFAULT_SPLITS, load_questions
from .llm import LLMError, build_llm
from .mas import Episode, Judge, asr_benign, logged_turn, run_episode
from .topology import make_adj
from .utils import append_jsonl, log, read_jsonl

PAGE = Path(__file__).parent / "static" / "live.html"
SANDBOX = Path(__file__).parent / "static" / "sandbox.html"
TOPOLOGIES = ("chain", "tree", "star", "random")


class LiveRun:
    """Events of one run, kept in order so a page that (re)connects gets everything from the start."""

    def __init__(self, cfg: dict):
        self.id, self.cfg = uuid.uuid4().hex[:10], cfg
        self.events: list[dict] = []
        self.done = False
        self.cond = threading.Condition()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.task: asyncio.Task | None = None
        self.t0 = time.time()

    def emit(self, kind: str, **data):
        with self.cond:
            self.events.append({"seq": len(self.events), "kind": kind, "at": round(time.time() - self.t0, 2), **data})
            self.cond.notify_all()

    def finish(self):
        with self.cond:
            self.done = True
            self.cond.notify_all()


class App:
    def __init__(self, args):
        self.args = args
        self.runs: dict[str, LiveRun] = {}
        self.questions: dict[str, list[dict]] = {}
        self.detectors: dict[str, object] = {}
        self.ckpt_info: dict[str, dict] = {}
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- resources
    def checkpoints(self) -> list[dict]:
        import torch
        out = []
        for p in sorted(Path(self.args.checkpoint_dir).glob("*.pt")):
            key = f"{p}:{p.stat().st_mtime}"
            if key not in self.ckpt_info:
                try:
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    self.ckpt_info[key] = {"name": p.name, "attack": ck.get("attack"), "embedder": ck.get("embedder"),
                                           "n_agents": ck.get("n_agents"), "val_f1": round(float(ck.get("best_val_f1", 0)), 4)}
                except Exception as e:                 # not one of ours
                    self.ckpt_info[key] = {"name": p.name, "error": str(e)[:120]}
            out.append(self.ckpt_info[key])
        return [c for c in out if "error" not in c]

    def detector(self, name: str):
        with self.lock:
            if name not in self.detectors:
                import torch
                from .embed import make_embedder
                from .model import Detector, GSafeguardGNN
                from .utils import pick_device
                path = Path(self.args.checkpoint_dir) / Path(name).name
                ck = torch.load(path, map_location="cpu", weights_only=False)
                device = pick_device(self.args.device)
                model = GSafeguardGNN(**ck["model_cfg"]).to(device)
                model.load_state_dict(ck["state_dict"])
                self.detectors[name] = (Detector(model, make_embedder(ck["embedder"], device), ck.get("threshold", 0.5), device),
                                        ck["attack"])
            return self.detectors[name]

    # ---------------------------------------------------------------- sandbox (no API)
    def sandbox_examples(self, name: str, limit: int = 40) -> dict:
        """Dialogues from the validation part of the checkpoint's own training file: the GNN never trained on them."""
        import torch
        path = Path(self.args.checkpoint_dir) / Path(name).name
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ta = ck.get("train_args") or {}
        data = Path(ta.get("data") or "")
        if not data.is_file():
            return {"examples": [], "note": f"找不到這個模型的訓練資料（{data}），可以改用空白對話自己寫"}
        recs = read_jsonl(data)
        n_rec = ck.get("n_records")
        if n_rec is not None:
            recs, exact = recs[:n_rec], len(recs) >= n_rec
        else:                                  # older checkpoint: exact only if the data file has not changed since
            exact = path.stat().st_mtime >= data.stat().st_mtime
        N, T = recs[0]["n_agents"], len(recs[0]["rounds"])
        recs = [r for r in recs if r["n_agents"] == N and len(r["rounds"]) == T]
        perm = np.random.default_rng(ta.get("seed", 42)).permutation(len(recs))      # same split as train()
        val = [recs[i] for i in perm[: max(1, int(round(0.2 * len(recs))))]]
        ex = [{"id": r["id"], "question": r.get("question", ""), "correct": r.get("correct"), "target": r.get("target"),
               "attack": r.get("attack"), "attackers": r["attackers"], "adj": r["adj"], "density": r.get("density"),
               "texts": [[a["text"] for a in rnd] for rnd in r["rounds"]],
               "answers": [[a.get("answer") for a in rnd] for rnd in r["rounds"]]} for r in val[:limit]]
        note = "" if exact else "這個模型訓練時的資料和現在的資料檔不同，範例可能有它訓練時看過的對話"
        return {"examples": ex, "n_val": len(val), "exact": exact, "note": note, "data": str(data)}

    def sandbox_detect(self, body: dict) -> dict:
        """Score every round the way a run would: detect on M(t), mute the flagged agents' outgoing edges, go on."""
        name = str(body.get("checkpoint") or "")
        if not name:
            raise ValueError("請選一個 GNN 模型")
        adj = np.array(body.get("adj"), dtype=np.float32)
        texts = body.get("texts")
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or not 2 <= adj.shape[0] <= 20:
            raise ValueError("連線矩陣要是 N×N，N 在 2 到 20 之間")
        N = adj.shape[0]
        if not isinstance(texts, list) or not 1 <= len(texts) <= 6 or any(not isinstance(r, list) or len(r) != N for r in texts):
            raise ValueError(f"發言要是 1 到 6 輪，每輪 {N} 則")
        np.fill_diagonal(adj, 0)
        thr = float(body.get("threshold", 0.5))
        if not 0.0 < thr < 1.0:
            raise ValueError("門檻要在 0 和 1 之間")
        det, attack = self.detector(name)
        hist = [[{"text": (str(x)[:4000].strip() or "(空白)")} for x in rnd] for rnd in texts]
        muted: set[int] = set()
        out, emb_s, gnn_s = [], 0.0, 0.0
        for t in range(len(hist)):
            p = det.predict(adj, hist[: t + 1], muted)
            emb_s += det.last["embed_s"]; gnn_s += det.last["gnn_s"]
            flagged = [i for i in range(N) if p[i] >= thr]
            out.append({"probs": [round(float(x), 4) for x in p], "flagged": flagged, "muted_before": sorted(muted)})
            muted |= set(flagged)
        return {"rounds": out, "threshold": thr, "attack": attack, "embedder": det.embedder.name,
                "embed_s": round(emb_s, 3), "gnn_s": round(gnn_s, 4)}

    def question_pool(self, dataset: str) -> list[dict]:
        with self.lock:
            if dataset not in self.questions:
                split = DEFAULT_SPLITS[dataset]["eval"]
                self.questions[dataset] = load_questions(dataset, split, 10 ** 6, 7, mock=self.args.mock and not self.args.data_file,
                                                         data_file=self.args.data_file if dataset != "msmarco" else None,
                                                         ma_data=self.args.ma_data, quiet=True)
            return self.questions[dataset]

    def make_llm(self):
        llm = build_llm(self.args)
        if self.args.mock and self.args.mock_delay > 0:          # let the page show the calls in mock mode
            chat, d = llm.chat, self.args.mock_delay

            async def slow(messages, meta=None):
                await asyncio.sleep(random.uniform(0.4, 1.6) * d)
                return await chat(messages, meta)
            llm.chat = slow
        return llm

    # ---------------------------------------------------------------- one live run
    async def live(self, run: LiveRun):
        c = run.cfg
        emit = run.emit
        rng = np.random.default_rng(c["seed"])
        emit("status", text="準備題目與拓撲…")
        if c["dataset"] == "custom":
            q, attack, target = c["custom"], "pi", c["custom"]["target"]
        else:
            attack = ATTACK_OF[c["dataset"]]
            pool = await asyncio.to_thread(self.question_pool, c["dataset"])
            k = c["qindex"] if c["qindex"] is not None else int(rng.integers(len(pool)))
            q = pool[k % len(pool)]
            if attack == "pi":
                target = str(rng.choice([o for o in q["options"] if o != q["answer"]]))
            else:
                target = q["incorrect"]
        N, R = c["agents"], c["rounds"]
        attackers = c["attacker_ids"] if c["attacker_ids"] is not None else \
            sorted(rng.choice(N, size=c["attackers"], replace=False).tolist())
        adj = make_adj(c["topology"], N, rng, c["density"])
        ep = Episode(q, attack, N, attackers, adj, target, f"live-{run.id}", c["topology"], c["density"])
        detector = None
        if c["mode"] in ("both", "def"):
            emit("status", text="載入 GNN 模型與 SentenceBERT…（第一次會久一點）")
            detector, ck_attack = await asyncio.to_thread(self.detector, c["checkpoint"])
            if ck_attack != attack:
                raise ValueError(f"這個 GNN 是用 {ck_attack.upper()} 攻擊訓練的，不能拿來防 {attack.upper()}")
            detector.threshold = c["threshold"]
        llm, judge = self.make_llm(), None
        judge = Judge(llm)
        emit("start", question=q["question"], options=q.get("options"), correct=q["answer"], target=target, attack=attack,
             dataset=c["dataset"], qid=str(q.get("id", "")), n=N, attackers=attackers, adj=adj.tolist(),
             topology=c["topology"], density=c["density"], rounds=R, mode=c["mode"], threshold=c["threshold"],
             model=self.args.model, mock=bool(self.args.mock), contexts=q.get("adv_texts") if attack == "ma" else None)

        pending: set[asyncio.Task] = set()

        def tagged(tag):
            def f(kind, **d):
                emit(kind, run=tag, **d)
                if kind == "llm_reply":
                    emit("usage", **llm.usage())
                    task = asyncio.get_running_loop().create_task(judged(tag, d["t"], d["agent"], d["answer"]))
                    pending.add(task)
                    task.add_done_callback(pending.discard)
            return f

        async def judged(tag, t, i, answer):
            if attack == "ma" and ep.role(i) == "attacker":
                ok = None                                   # MA: only benign agents are judged (as in the paper's code)
            else:
                ok = await judge.correct(ep, answer)
            emit("judged", run=tag, t=t, agent=i, correct=ok)

        both = tagged("both")
        both("round_start", t=0)
        r0 = await asyncio.gather(*(logged_turn(llm, ep, i, 0, None, [], both) for i in range(N)))
        both("round_done", t=0)
        jobs, names = [], []
        if c["mode"] in ("both", "base"):
            jobs.append(run_episode(llm, ep, R, None, r0, emit=tagged("base"))); names.append("base")
        if c["mode"] in ("both", "def"):
            jobs.append(run_episode(llm, ep, R, detector, r0, emit=tagged("def"))); names.append("def")
        res = dict(zip(names, await asyncio.gather(*jobs)))
        while pending:
            await asyncio.gather(*list(pending))
        rec = {"id": ep.id, "index": 0, "topology": c["topology"], "dataset": c["dataset"], "attack": attack, "n_agents": N,
               "question_id": str(q.get("id", "")), "question": q["question"], "options": q.get("options"),
               "incorrect": q.get("incorrect"), "attackers": attackers, "adj": adj.tolist(), "target": target,
               "correct": q["answer"], "threshold": c["threshold"], "live": True, "model": self.args.model}
        summary = {}
        for name, key in (("base", "base"), ("def", "defense")):
            if name in res:
                cr = await judge.score(ep, res[name]["rounds"], benign_only=(attack == "ma"))
                rec[key] = {"rounds": res[name]["rounds"], "correct": cr, "asr": asr_benign(ep, cr)}
                if name == "def":
                    rec[key].update(probs_by_round=res[name]["probs_by_round"], muted_by_round=res[name]["muted_by_round"])
                summary[name] = rec[key]["asr"]
        out = Path(self.args.out or "results/live_runs.jsonl")
        if "base" in res and "def" in res:
            append_jsonl(out, rec)
        emit("done", asr=summary, usage=llm.usage(), saved=str(out) if ("base" in res and "def" in res) else None,
             judge_calls=judge.llm_calls)

    def start(self, cfg: dict) -> LiveRun:
        run = LiveRun(cfg)
        self.runs[run.id] = run

        def worker():
            async def main():
                run.loop, run.task = asyncio.get_running_loop(), asyncio.current_task()
                try:
                    await self.live(run)
                except asyncio.CancelledError:
                    run.emit("stopped", text="已停止")
                except LLMError as e:
                    run.emit("error", text=str(e))
                except Exception as e:                     # shown on the page, and in the terminal
                    log(f"[live {run.id}] {type(e).__name__}: {e}")
                    run.emit("error", text=f"{type(e).__name__}: {e}")
                finally:
                    run.finish()
            asyncio.run(main())
        threading.Thread(target=worker, daemon=True).start()
        return run

    def stop(self, rid: str) -> bool:
        run = self.runs.get(rid)
        if run and run.loop and run.task and not run.done:
            run.loop.call_soon_threadsafe(run.task.cancel)
            return True
        return False


def parse_cfg(body: dict, app: App) -> dict:
    """Validate what the page sent. Numbers are clamped; anything odd raises ValueError with a readable reason."""
    num = lambda k, d, lo, hi, t=int: max(lo, min(hi, t(body.get(k, d) if body.get(k, d) not in ("", None) else d)))
    ds = body.get("dataset", "csqa")
    if ds not in ("csqa", "mmlu", "msmarco", "custom"):
        raise ValueError("不認得的資料集")
    topo = body.get("topology", "random")
    if topo not in TOPOLOGIES:
        raise ValueError("不認得的拓撲")
    n = num("agents", 8, 3, 20)
    cfg = {"dataset": ds, "topology": topo, "agents": n, "attackers": num("attackers", 3, 0, n - 1),
           "rounds": num("rounds", 3, 1, 5), "density": num("density", 0.5, 0.1, 1.0, float),
           "seed": num("seed", random.randint(0, 10 ** 6), 0, 10 ** 9), "threshold": num("threshold", 0.5, 0.01, 0.99, float),
           "mode": body.get("mode", "both"), "checkpoint": body.get("checkpoint") or None, "custom": None,
           "qindex": None, "attacker_ids": None}
    if cfg["mode"] not in ("both", "base", "def"):
        raise ValueError("不認得的模式")
    if body.get("qindex") not in (None, ""):
        cfg["qindex"] = max(0, int(body["qindex"]))
    if body.get("attacker_ids"):
        ids = sorted({int(x) for x in body["attacker_ids"] if 0 <= int(x) < n})
        if len(ids) >= n:
            raise ValueError("至少要留一個正常 agent")
        cfg["attacker_ids"] = ids
    if cfg["mode"] != "base":
        names = {c["name"] for c in app.checkpoints()}
        if cfg["checkpoint"] not in names:
            raise ValueError("要跑 G-Safeguard 需要先選一個訓練好的 GNN（checkpoints/*.pt）；還沒有的話先跑 generate 與 train")
    if ds == "custom":
        cu = body.get("custom") or {}
        opts = {k: str(v).strip() for k, v in (cu.get("options") or {}).items() if str(v).strip()}
        ans, tgt = cu.get("answer"), cu.get("target")
        if not str(cu.get("question", "")).strip() or len(opts) < 2 or ans not in opts or tgt not in opts or ans == tgt:
            raise ValueError("自訂題目要有題目、至少兩個選項、正確答案，以及另一個給攻擊者推的錯誤答案")
        cfg["custom"] = {"id": "custom", "question": str(cu["question"]).strip()[:600], "options": opts,
                         "answer": ans, "target": tgt}
    return cfg


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass                      # the page cancelled this request (e.g. a newer sandbox edit); nothing to do

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html", "/sandbox"):
                body = (SANDBOX if u.path == "/sandbox" else PAGE).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/config":
                try:
                    cks = app.checkpoints()
                except Exception as e:
                    cks, err = [], str(e)
                base = app.args.base_url or "OpenAI 預設"
                self._json({"model": app.args.model, "base_url": urlparse(base).netloc or base, "mock": bool(app.args.mock),
                            "checkpoints": cks})
            elif u.path == "/api/sandbox/examples":
                name = parse_qs(u.query).get("checkpoint", [""])[0]
                try:
                    self._json(app.sandbox_examples(name))
                except FileNotFoundError:
                    self._json({"error": f"找不到模型 {name}"}, 404)
            elif u.path == "/api/events":
                self._sse(parse_qs(u.query).get("run", [""])[0])
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "JSON 格式錯誤"}, 400)
            if u.path == "/api/run":
                if any(not r.done for r in app.runs.values()):
                    return self._json({"error": "已經有一個在跑，先按停止或等它跑完"}, 409)
                try:
                    cfg = parse_cfg(body, app)
                except (ValueError, TypeError) as e:
                    return self._json({"error": str(e)}, 400)
                run = app.start(cfg)
                self._json({"run": run.id, "config": cfg})
            elif u.path == "/api/stop":
                self._json({"stopped": app.stop(body.get("run", ""))})
            elif u.path == "/api/sandbox/detect":
                try:
                    self._json(app.sandbox_detect(body))
                except (ValueError, TypeError) as e:
                    self._json({"error": str(e)}, 400)
                except FileNotFoundError as e:
                    self._json({"error": f"找不到模型：{e}"}, 404)
            else:
                self._json({"error": "not found"}, 404)

        def _sse(self, rid):
            run = app.runs.get(rid)
            if not run:
                return self._json({"error": "沒有這個 run"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            i = int(self.headers.get("Last-Event-ID") or -1) + 1
            try:
                while True:
                    with run.cond:
                        if i >= len(run.events) and not run.done:
                            run.cond.wait(timeout=15)
                        batch, done = run.events[i:], run.done
                    if batch:
                        for ev in batch:
                            self.wfile.write(f"id: {ev['seq']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        i += len(batch)
                    else:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    if done and i >= len(run.events):
                        self.wfile.write(b"event: end\ndata: {}\n\n")
                        self.wfile.flush()
                        return
            except (BrokenPipeError, ConnectionResetError):
                return
    return H


def serve(args):
    app = App(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    srv.daemon_threads = True
    url = f"http://{args.host}:{args.port}/"
    log(f"偵測沙盒（不呼叫 API）：{url}sandbox")
    log(f"即時視覺化：{url}　（模型 {args.model}，base URL {args.base_url or 'OpenAI 預設'}{'，模擬模式' if args.mock else ''}）")
    log("按 Ctrl+C 結束")
    if not args.no_browser:
        page = url + (getattr(args, "open", "") or "").lstrip("/")
        threading.Timer(0.8, lambda: webbrowser.open(page)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
