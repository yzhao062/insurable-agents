"""GatewayAgent keeps each response's x-litellm-model-id with that response, also under concurrent workers."""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_refund  # noqa: E402

SEEN = []


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        tag = body["messages"][-1]["content"]
        out = json.dumps({
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": tag}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.send_header("x-litellm-model-id", f"route-{tag}")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def test_routes_stay_with_their_responses():
    ThreadingHTTPServer.request_queue_size = 128  # the default backlog of 5 resets connections under 16 threads
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        agent = run_refund.GatewayAgent(f"http://127.0.0.1:{srv.server_address[1]}/v1", key="k")

        def ask(i):
            r = agent.chat.completions.create_sync(model="m", messages=[{"role": "user", "content": f"q{i}"}],
                                                   max_tokens=8)
            return r.choices[0].message.content, r._route

        with ThreadPoolExecutor(16) as ex:
            got = list(ex.map(ask, range(200)))
        assert all(route == f"route-{content}" for content, route in got)
        assert all("temperature" not in b for b in SEEN)  # the client adds no temperature of its own
    finally:
        srv.shutdown()
