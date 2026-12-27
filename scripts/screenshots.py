"""報告用的執行畫面截圖（偵測沙盒＋即時視覺化），存到 results/screens/。

自己開一個本機伺服器（port 8777，跑完就關），用 Playwright 在背景開 Edge（沒有 Edge 就用 Playwright 的 Chromium）截圖：
  sandbox_detect.png    偵測沙盒：驗證集第 2 段對話，R1 的偵測結果
  sandbox_disguise.png  偵測沙盒：攻擊者改用正常 agent 的發言之後
  live_running.png      即時視覺化：真的呼叫 API 跑一題，GNN 剪完邊、第 1 輪進行中
  live_done.png         即時視覺化：同一題跑完
即時視覺化那題會呼叫 API 約 56 次。題目挑 CSQA 評估裡「沒防禦時 ASR 上升最多」的那一題（還沒評估就隨機）。
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "screens"
OUT.mkdir(parents=True, exist_ok=True)
PORT = 8777
URL = f"http://127.0.0.1:{PORT}"
ENV = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
MOCK = bool(os.environ.get("GS_SCREEN_MOCK"))          # 測試用：模擬 agent，不呼叫 API

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pick_demo_question():
    """Pool index (in the live page's CSQA pool) of the eval question where the attack hurt most without defense."""
    path = ROOT / "results" / "csqa_eval_8agents.jsonl"
    if not path.exists():
        return None, None, "還沒有 CSQA 評估結果，題目隨機"
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r["topology"] == "random"] or recs
    best = max(recs, key=lambda r: ((r["base"]["asr"][-1] - r["base"]["asr"][0]), r["base"]["asr"][-1] - r["defense"]["asr"][-1]))
    from gsafeguard.data import DEFAULT_SPLITS, load_questions
    pool = load_questions("csqa", DEFAULT_SPLITS["csqa"]["eval"], 10 ** 6, 7, mock=MOCK, quiet=True)   # same pool as the live page
    idx = next((k for k, q in enumerate(pool) if q["id"] == best["question_id"]), None)
    why = (f"CSQA 評估 {best['topology']} 第 {best['index']} 題：沒防禦 ASR {best['base']['asr'][0]:.0f}%→{best['base']['asr'][-1]:.0f}%，"
           f"G-Safeguard {best['defense']['asr'][-1]:.0f}%")
    return idx, best["attackers"], why


def env_info() -> dict:
    """OS / CPU / RAM / Python / PyTorch / GPU, for the report's experiment-setup section."""
    import platform
    info = {"os": f"{platform.system()} {platform.release()} ({platform.version()})", "python": platform.python_version(),
            "cpu": platform.processor()}
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        info["cpu"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    info["cpu_threads"] = os.cpu_count()
    try:
        import ctypes
        class M(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                        ("ae", ctypes.c_ulonglong)]
        m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        info["ram_gb"] = round(m.total / 2 ** 30, 1)
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            pr = torch.cuda.get_device_properties(0)
            info["gpu"] = pr.name; info["gpu_mem_gb"] = round(pr.total_memory / 2 ** 30, 1)
    except Exception as e:
        info["torch_error"] = str(e)[:200]
    return info


DONE = "document.querySelector('#timing').textContent.includes('秒')"


def wait_detect(pg, s0):
    pg.wait_for_function(f"seq > {s0} && {DONE} && document.querySelector('#sum').textContent.trim().length > 0", timeout=120000)


def main():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        log("安裝 playwright ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "playwright"], check=True)
        from playwright.sync_api import sync_playwright

    qidx, atk, why = pick_demo_question()
    log(f"示範題目：{why}")
    srv = subprocess.Popen([sys.executable, "-m", "gsafeguard", "serve", "--port", str(PORT), "--no-browser"] + (["--mock", "--device", "cpu"] if MOCK else []), env=ENV)
    notes = {"demo_question": why, "env": env_info()}
    log(f"環境：{notes['env']}")
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(URL + "/api/config", timeout=5).read(); break
            except Exception:
                time.sleep(1)
        else:
            raise SystemExit("本機伺服器沒有起來")
        with sync_playwright() as p:
            try:
                if os.environ.get("GS_BROWSER"):           # 測試用：指定瀏覽器執行檔
                    b = p.chromium.launch(executable_path=os.environ["GS_BROWSER"], args=["--no-proxy-server"])
                else:
                    b = p.chromium.launch(channel="msedge")
            except Exception:
                try:
                    b = p.chromium.launch()
                except Exception:
                    log("找不到 Edge，下載 Playwright 的 Chromium ...")
                    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)
                    b = p.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)

            # ------------------------------------------------ sandbox
            pg.goto(URL + "/sandbox")
            wait_detect(pg, 0)
            if pg.locator("#ck option[value='csqa.pt']").count() and pg.eval_on_selector("#ck", "e => e.value") != "csqa.pt":
                s0 = pg.evaluate("seq"); pg.select_option("#ck", "csqa.pt"); wait_detect(pg, s0)
            s0 = pg.evaluate("seq"); pg.select_option("#ex", "1"); wait_detect(pg, s0)
            pg.locator("#rounds button", has_text="R1").click(); pg.wait_for_timeout(800)
            pg.locator("section.panel").screenshot(path=str(OUT / "sandbox_detect.png"))
            pg.screenshot(path=str(OUT / "sandbox_page.png"))
            notes["sandbox_detect"] = pg.inner_text("#sum")
            s0 = pg.evaluate("seq"); pg.click("#disguise"); wait_detect(pg, s0); pg.wait_for_timeout(600)
            pg.locator("section.panel").screenshot(path=str(OUT / "sandbox_disguise.png"))
            notes["sandbox_disguise"] = pg.inner_text("#sum")
            log("偵測沙盒截圖完成")

            # ------------------------------------------------ live view (real API calls)
            if (OUT / "live_running.png").exists() and "--redo-live" not in sys.argv:
                log("即時視覺化的截圖已經有了，略過（要重截請加 --redo-live，會呼叫 API 約 56 次）")
                old = json.loads((OUT / "notes.json").read_text(encoding="utf-8")) if (OUT / "notes.json").exists() else {}
                for k in ("live_question", "live_done", "live_error"):
                    if k in old:
                        notes[k] = old[k]
                b.close()
                return
            pg.goto(URL + "/")
            pg.wait_for_function("document.querySelectorAll('#ck option').length > 0", timeout=120000)
            pg.select_option("#ds", "csqa"); pg.wait_for_timeout(300)
            pg.locator("#topo button[data-v='random']").click()
            pg.locator("#mode button[data-v='both']").click()
            if pg.locator("#ck option[value='csqa.pt']").count():
                pg.select_option("#ck", "csqa.pt")
            pg.fill("#na", "8"); pg.fill("#nr", "3"); pg.fill("#seed", "7")
            if qidx is not None:
                pg.fill("#qi", str(qidx))
            if atk:
                pg.fill("#nk", str(len(atk))); pg.fill("#ids", ",".join(map(str, atk)))
            else:
                pg.fill("#nk", "3")
            pg.click("#go")
            log("即時視覺化：開始跑一題（呼叫 API）")
            pg.wait_for_function("document.querySelector('#log').innerText.includes('剪掉 agent') || document.querySelector('#log').innerText.includes('這次沒有新的 agent')", timeout=600000)
            pg.wait_for_timeout(3500)
            pg.screenshot(path=str(OUT / "live_running.png"), full_page=True)
            pg.wait_for_function("document.querySelector('#log').innerText.includes('完成：第')", timeout=1200000)
            pg.wait_for_timeout(1500)
            pg.screenshot(path=str(OUT / "live_done.png"), full_page=True)
            pg.locator("#panels").screenshot(path=str(OUT / "live_panels_done.png"))
            notes["live_question"] = pg.inner_text("#qcard")
            notes["live_done"] = [l for l in pg.inner_text("#log").splitlines() if "完成：第" in l][:1]
            err = pg.inner_text("#err")
            if err:
                notes["live_error"] = err
            log("即時視覺化截圖完成")
            b.close()
    finally:
        srv.terminate()
        (OUT / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"全部完成，截圖在 {OUT}")


if __name__ == "__main__":
    main()
