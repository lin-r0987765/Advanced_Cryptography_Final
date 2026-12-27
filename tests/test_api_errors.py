"""API 錯誤處理測試：啟動 tests/fake_openai_server.py，用真正的命令列程式連過去（不連外部網路、不花錢）。
Run:  python tests/test_api_errors.py"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "GS_")) and k != "BASE_URL"}
BASE.update(PYTHONPATH=str(ROOT), PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")


def cli(tmp, url, *args, key="sk-test"):
    env = dict(BASE, OPENAI_BASE_URL=url, **({"OPENAI_API_KEY": key} if key else {}))
    p = subprocess.run([sys.executable, "-m", "gsafeguard", *args], cwd=tmp, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=100)
    return p.returncode, p.stdout + p.stderr


def no_key(tmp, url):
    rc, out = cli(tmp, url, "check-api", key=None)
    assert rc != 0 and "OPENAI_API_KEY" in out, out


def wrong_key(tmp, url):
    rc, out = cli(tmp, url, "check-api", key="sk-wrong")
    assert rc != 0 and "認證失敗" in out and "sk-wrong" not in out, out      # and the key is never printed


def wrong_model(tmp, url):
    rc, out = cli(tmp, url, "check-api", "--model", "no-such-model")
    assert rc != 0 and "找不到模型" in out, out


def unsupported_parameters(tmp, url):
    rc, out = cli(tmp, url, "check-api", "--temperature", "0.2", "--max-tokens", "200")
    assert rc == 0 and "解析到的答案" in out, out


def rate_limit_and_resume(tmp, url):
    q = Path(tmp) / "q.jsonl"
    q.write_text("\n".join(json.dumps({"id": f"q{k}", "question": f"Question {k}?", "answer": "A",
                                       "options": {c: f"option {c}{k}" for c in "ABCDE"}}) for k in range(3)), encoding="utf-8")
    args = ("generate", "--dataset", "csqa", "--data-file", str(q), "--samples", "3", "--out", str(Path(tmp) / "out.jsonl"))
    rc, out = cli(tmp, url, *args)
    assert rc == 0, out
    lines = (Path(tmp) / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, out                                   # about 10 % of the 96 calls got a 429 and were retried
    rc, out = cli(tmp, url, *args)
    assert rc == 0 and "這次要跑 0 筆" in out, out                 # rerun: finished dialogues are skipped


TESTS = (no_key, wrong_key, wrong_model, unsupported_parameters, rate_limit_and_resume)


def main():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, str(ROOT / "tests" / "fake_openai_server.py"), str(port)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failed = 0
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close(); break
            except OSError:
                time.sleep(0.1)

        def one(test):
            with tempfile.TemporaryDirectory(prefix="gsafeguard_api_") as tmp:
                try:
                    test(tmp, f"http://127.0.0.1:{port}/v1"); return test.__name__, None
                except Exception as e:
                    return test.__name__, str(e)[-1500:] or repr(e)
        with ThreadPoolExecutor(len(TESTS)) as ex:
            for name, err in ex.map(one, TESTS):
                print(("FAIL " if err else "PASS ") + name + (f"\n{err}" if err else "")); failed += bool(err)
    finally:
        srv.terminate()
    print(f"{len(TESTS) - failed} of {len(TESTS)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
