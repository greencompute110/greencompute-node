"""The node's inference proxy under a real uvicorn and real sockets (the
review's probe, made a test): a caller hanging up reaches vLLM, for a
stream and for an answer not yet streamed, and one model's slow requests
leave the others served."""
import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

fastapi = pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")

from greencompute_node_agent.transport import routes  # noqa: E402

SECRET = "s"


class VLLM(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _caller_left(self, wait):
        readable, _, _ = select.select([self.connection], [], [], wait)
        return bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)

    def do_GET(self):
        self._json({})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        mode = body.get("mode")
        if mode == "stream":
            self.send_response(200)
            self.send_header("content-type", "text/event-stream; charset=utf-8")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            try:
                for i in range(50):
                    payload = f"data: {{\"i\": {i}}}\n\n".encode()
                    self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
                    self.wfile.flush()
                    if self._caller_left(0.2):
                        self.server.events["stream_abort"].set()
                        return
            except OSError:
                self.server.events["stream_abort"].set()
                return
            self.wfile.write(b"0\r\n\r\n")
        elif mode == "slow":
            deadline = time.monotonic() + float(body.get("secs", 5))
            while time.monotonic() < deadline:
                if self._caller_left(0.05):
                    self.server.events["slow_abort"].set()
                    return
            self._json({"choices": [{"message": {"content": "slow"}}]})
        else:
            self._json({"choices": [{"message": {"content": "fast"}}]})


class Backend:
    def health(self, runtime, timeout=5.0):
        return {"healthy": True}


@pytest.fixture
def node(monkeypatch):
    vllm = ThreadingHTTPServer(("127.0.0.1", 0), VLLM)
    vllm.daemon_threads = True
    vllm.events = {"stream_abort": threading.Event(), "slow_abort": threading.Event()}
    threading.Thread(target=vllm.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{vllm.server_address[1]}"
    runtimes = {d: SimpleNamespace(deployment_id=d, status="ready", runtime_url=url, metadata={}) for d in "AB"}
    routes.set_service(SimpleNamespace(repository=SimpleNamespace(get_runtime=runtimes.get), inference_backend=Backend()),
                       SimpleNamespace(agent_auth_secret=SECRET, inference_auth_secret=None, compute_auth_secret=None))
    app = fastapi.FastAPI()
    app.include_router(routes.router)
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    yield SimpleNamespace(port=port, events=vllm.events)
    server.should_exit = True
    vllm.shutdown()
    routes.set_service(None, None)


def raw_post(port, dep, body):
    s = socket.create_connection(("127.0.0.1", port))
    data = json.dumps(body).encode()
    s.sendall(
        f"POST /inference/{dep}/v1/chat/completions HTTP/1.1\r\nHost: x\r\nX-Agent-Auth: {SECRET}\r\n"
        f"content-type: application/json\r\ncontent-length: {len(data)}\r\n\r\n".encode() + data
    )
    return s


def test_a_caller_hanging_up_mid_stream_reaches_vllm(node):
    s = raw_post(node.port, "A", {"model": "m", "messages": [], "mode": "stream"})
    got = b""
    while got.count(b"data:") < 2:
        got += s.recv(4096)
    s.close()
    assert node.events["stream_abort"].wait(5)


def test_a_caller_hanging_up_before_the_answer_reaches_vllm(node):
    s = raw_post(node.port, "A", {"model": "m", "messages": [], "mode": "slow", "secs": 5})
    time.sleep(0.5)
    s.close()
    assert node.events["slow_abort"].wait(3)


def test_one_models_slow_requests_leave_the_others_served(node, monkeypatch):
    monkeypatch.setattr(routes, "INFERENCE_PER_MODEL_IN_FLIGHT", 2)
    slow = [raw_post(node.port, "A", {"model": "m", "messages": [], "mode": "slow", "secs": 3}) for _ in range(4)]
    time.sleep(0.5)
    started = time.monotonic()
    b = raw_post(node.port, "B", {"model": "m", "messages": [], "mode": "fast"})
    b.settimeout(10)
    answer = b.recv(4096)
    assert answer.split(b" ", 2)[1] == b"200" and time.monotonic() - started < 1.5
    statuses = []
    for s in slow:
        s.settimeout(10)
        statuses.append(s.recv(4096).split(b" ", 2)[1])
        s.close()
    assert sorted(statuses) == [b"200", b"200", b"503", b"503"]  # two ran, two were told "busy" at once
