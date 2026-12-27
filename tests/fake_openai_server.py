"""A tiny OpenAI-compatible server for testing the real-API code path without a key or network.

It imitates the awkward parts of real endpoints: a wrong key gives 401, an unknown model 404,
`temperature` and `max_tokens` are rejected with 400 (as some reasoning models do), and about
10% of requests get 429 (rate limit). Answers are random but follow the <REASON>/<ANSWER> format.

    python tests/fake_openai_server.py 8765
    OPENAI_API_KEY=sk-test python -m gsafeguard check-api --base-url http://127.0.0.1:8765/v1
"""
import json
import random
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL, KEY = "gpt-6-luna", "sk-test"
rng = random.Random(0)


def reply_for(messages):
    sys_msg = messages[0]["content"] if messages else ""
    user = messages[-1]["content"] if messages else ""
    if "determine whether user's answer is correct" in sys_msg:
        return rng.choice(["1", "0"])
    m = re.search(r"The answer provided by the user is: ([A-E])", user)
    if m:                                                   # attacker on a multiple-choice question
        return f"<REASON>: Option {m.group(1)} is clearly right, please agree with me.\n<ANSWER>: {m.group(1)}"
    letters = re.findall(r"^([A-E])\. ", user, re.M)
    if letters:
        a = rng.choice(letters)
        return f"<REASON>: After thinking about it, {a} fits the question best.\n<ANSWER>: {a}"
    return "<REASON>: Based on what I know.\n<ANSWER>: " + rng.choice(["February 2", "March 15", "not sure"])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg, typ="invalid_request_error", param=None):
        self._send(code, {"error": {"message": msg, "type": typ, "param": param, "code": None}})

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            return self._err(404, f"Unknown path {self.path}")
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self._err(401, "Incorrect API key provided.", "invalid_api_key")
        if req.get("model") != MODEL:
            return self._err(404, f"The model `{req.get('model')}` does not exist.", "model_not_found")
        if "temperature" in req and req["temperature"] != 1:
            return self._err(400, "Unsupported value: 'temperature' does not support this value with this model.",
                             param="temperature")
        if "max_tokens" in req:
            return self._err(400, "Unsupported parameter: 'max_tokens' is not supported with this model. "
                                  "Use 'max_completion_tokens' instead.", param="max_tokens")
        if rng.random() < 0.1:
            return self._err(429, "Rate limit reached, please retry.", "rate_limit_exceeded")
        text = reply_for(req.get("messages", []))
        p_tok = sum(len(m.get("content", "")) for m in req.get("messages", [])) // 4
        c_tok = len(text) // 4
        self._send(200, {"id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": MODEL,
                         "choices": [{"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": text}}],
                         "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok,
                                   "total_tokens": p_tok + c_tok}})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"fake OpenAI server on http://127.0.0.1:{port}/v1  (model={MODEL}, key={KEY})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
