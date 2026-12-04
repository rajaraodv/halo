"""Dev-only: an OpenAI-compatible server that answers with the recorded responses.

Indexes every ReAct-model call of the reference run by its exact message list;
a request whose messages match a recorded request gets that recorded response.
Running ao_lite.eval against it end-to-end reproduces the reference run iff the
agent loop, prompts, tools and grading are faithful.
"""

import glob
import hashlib
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RUN = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765


def key(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


INDEX = {}
for f in glob.glob(f"{RUN}/model_call_capture/*.capture.jsonl"):
    for line in open(f):
        x = json.loads(line)
        if x["model_ref"]["name"] != "auto_ontology_reasoning_model" or not x.get("response"):
            continue
        if not x["response"].get("choices"):
            continue  # recorded endpoint errors (re-run as attempt a1)
        INDEX[key(x["request"]["messages"])] = x["response"]
print(f"indexed {len(INDEX)} responses", file=sys.stderr, flush=True)
MISSES = 0


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        global MISSES
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        resp = INDEX.get(key(body["messages"]))
        if resp is None:
            MISSES += 1
            print(f"MISS #{MISSES}: {json.dumps(body['messages'][-1])[:300]}", file=sys.stderr, flush=True)
            resp = {
                "id": "miss", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "MOCK MISS"}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
