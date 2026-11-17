"""The node's inference proxy (/inference/{id}/v1/chat/completions) and its
health route, against a stand-in vLLM on a local port.

On 2026-11-17 the proxy called urlopen() on the event loop: one long
completion froze the whole agent (every other request, the gateway's health
probes included), and any vLLM error, a plain 400 for a bad request too,
came back as a 502 that the gateway counted against the model."""
import asyncio
import json
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from greencompute_node_agent.domain.inference import InferenceRuntimeError  # noqa: E402
from greencompute_node_agent.transport import routes  # noqa: E402

SECRET = "node-secret-for-tests"
AUTH = {"X-Agent-Auth": SECRET}


class FakeVLLM(BaseHTTPRequestHandler):
    """POST /v1/chat/completions answers by the body's `mode`; GET /health by
    the server's `health` attribute."""

    def log_message(self, *args):  # quiet
        pass

    def _send(self, status, body, content_type="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        mode = self.server.health
        if mode == "slow":
            time.sleep(3)
        self._send(200 if mode in ("ok", "slow") else 500, {"ok": mode == "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        mode = body.get("mode")
        self.server.seen.append(mode)
        if mode == "bad":
            self._send(400, {"object": "error", "message": "messages must not be empty", "type": "BadRequestError",
                             "param": None, "code": 400})
        elif mode == "boom":
            self._send(500, {"object": "error", "message": "engine crashed", "type": "InternalServerError"})
        elif mode == "slow":
            # Generate for up to 3 s, watching for the caller hanging up the
            # way vLLM does (it aborts the request when the client leaves).
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                readable, _, _ = select.select([self.connection], [], [], 0.05)
                if readable and not self.connection.recv(1, 2):  # MSG_PEEK: EOF = the caller left
                    self.server.aborted.set()
                    return
            self._send(200, {"choices": [{"message": {"content": "slow"}}]})
        elif mode == "dies":  # the engine crashes partway through a streamed answer
            self.protocol_version = "HTTP/1.1"
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            payload = b"data: one\n\n"
            self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
            self.wfile.write(b"40\r\ndata: par")  # a chunk cut off, then the connection drops
            self.wfile.flush()
            self.close_connection = True
        elif mode == "chunked":  # how vLLM (uvicorn) really streams: HTTP/1.1 chunked
            self.protocol_version = "HTTP/1.1"
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            for word in ("one", "two", "three", "[DONE]"):
                payload = (f"data: {word}\n\n").encode()
                self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
                self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n")
            self.close_connection = True
        elif mode == "stream":
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for word in ("one", "two", "three"):
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': word}}]})}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self._send(200, {"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 3}})


@pytest.fixture
def vllm():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
    server.daemon_threads = True
    server.health, server.seen, server.aborted = "ok", [], threading.Event()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


class FakeBackend:
    """DockerInferenceBackend.health's contract: GET {runtime_url}/health."""

    def __init__(self):
        self.hung_checks = 0

    def health(self, runtime):
        if runtime.metadata.get("hung"):  # a model server whose /health never answers
            self.hung_checks += 1
            time.sleep(4)
            return {"status": "unhealthy", "healthy": False}
        try:
            with urllib_request.urlopen(f"{runtime.runtime_url}/health", timeout=5.0) as resp:  # noqa: S310
                return {"status": "ok", "healthy": resp.status == 200}
        except (HTTPError, URLError, TimeoutError):
            return {"status": "unhealthy", "healthy": False}


@pytest.fixture
def node(vllm):
    url = f"http://127.0.0.1:{vllm.server_address[1]}"
    runtimes = {
        "dep-1": SimpleNamespace(status="ready", runtime_url=url, metadata={}),
        "dep-gone": SimpleNamespace(status="ready", runtime_url="http://127.0.0.1:9", metadata={}),
        "dep-starting": SimpleNamespace(status="starting", runtime_url=url, metadata={}),
        "dep-hung": SimpleNamespace(deployment_id="dep-hung", status="ready", runtime_url=url,
                                    metadata={"hung": True}),
    }
    svc = SimpleNamespace(repository=SimpleNamespace(get_runtime=runtimes.get), inference_backend=FakeBackend())
    settings = SimpleNamespace(agent_auth_secret=SECRET, inference_auth_secret=None, compute_auth_secret=None)
    routes.set_service(svc, settings)
    app = fastapi.FastAPI()
    app.include_router(routes.router)
    yield app, svc
    routes.set_service(None, None)


def _chat(client, mode, deployment="dep-1", **extra):
    return client.post(f"/inference/{deployment}/v1/chat/completions", headers=AUTH,
                       json={"model": "m", "messages": [], "mode": mode, **extra})


def test_a_bad_request_comes_back_as_the_model_servers_own_400(node):
    res = _chat(TestClient(node[0]), "bad")
    assert res.status_code == 400
    assert res.json()["message"] == "messages must not be empty"  # vLLM's body, unchanged
    assert res.headers["x-upstream-status"] == "400"
    assert "x-gc-node-error" not in res.headers


def test_a_model_server_error_is_a_502_that_keeps_its_body(node):
    res = _chat(TestClient(node[0]), "boom")
    assert res.status_code == 502
    assert res.json()["message"] == "engine crashed"
    assert res.headers["x-upstream-status"] == "500"


def test_an_unreachable_model_server_is_said_by_the_node(node):
    res = _chat(TestClient(node[0]), "ok", deployment="dep-gone")
    assert res.status_code == 502
    assert res.headers["x-gc-node-error"] == "model_unreachable"
    assert res.json()["reason"] == "model_unreachable"


def test_a_runtime_that_isnt_ready_is_404(node):
    assert _chat(TestClient(node[0]), "ok", deployment="dep-starting").status_code == 404
    assert _chat(TestClient(node[0]), "ok", deployment="nope").status_code == 404


def test_the_proxy_still_needs_the_node_secret(node):
    res = TestClient(node[0]).post("/inference/dep-1/v1/chat/completions", json={"model": "m", "messages": []})
    assert res.status_code == 401


def test_an_answer_passes_through(node):
    res = _chat(TestClient(node[0]), "ok")
    assert res.status_code == 200
    assert res.json()["choices"][0]["message"]["content"] == "hello"


def test_a_stream_is_relayed_as_it_arrives(node):
    with TestClient(node[0]).stream("POST", "/inference/dep-1/v1/chat/completions", headers=AUTH,
                                   json={"model": "m", "messages": [], "mode": "stream"}) as res:
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        text = "".join(res.iter_text())
    assert text.count("data: ") == 4 and text.rstrip().endswith("data: [DONE]")
    for word in ("one", "two", "three"):
        assert word in text


def test_a_chunked_stream_is_relayed_unchunked(node):
    with TestClient(node[0]).stream("POST", "/inference/dep-1/v1/chat/completions", headers=AUTH,
                                   json={"model": "m", "messages": [], "mode": "chunked"}) as res:
        assert res.status_code == 200
        text = "".join(res.iter_text())
    assert text == "data: one\n\ndata: two\n\ndata: three\n\ndata: [DONE]\n\n"


def test_a_long_request_never_blocks_the_rest_of_the_node(node, vllm):
    """While one request waits 3 s on the model, the agent keeps answering:
    the health probe and another model request come back at once."""
    app, _ = node

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://node") as client:
            started = time.monotonic()
            slow = asyncio.create_task(client.post("/inference/dep-1/v1/chat/completions", headers=AUTH,
                                                   json={"model": "m", "messages": [], "mode": "slow"}))
            await asyncio.sleep(0.3)  # the slow one is now waiting on the model
            health = await client.get("/inference/dep-1/healthz", headers=AUTH)
            other = await client.post("/inference/dep-1/v1/chat/completions", headers=AUTH,
                                      json={"model": "m", "messages": [], "mode": "ok"})
            took = time.monotonic() - started
            slow_res = await slow
            return health.status_code, other.status_code, took, slow_res.status_code

    health, other, took, slow = asyncio.run(scenario())
    assert (health, other, slow) == (200, 200, 200)
    assert took < 1.5, f"the node was blocked for {took:.1f} s"  # the slow one takes 3 s


def test_a_caller_who_hangs_up_stops_the_models_work(node, vllm):
    """The gateway gives up (its timeout) or its client leaves: the request to
    vLLM is closed at once, so vLLM aborts it instead of generating for nobody."""
    app, _ = node
    body = json.dumps({"model": "m", "messages": [], "mode": "slow"}).encode()

    async def scenario():
        sent: list[dict] = []
        state = {"body_sent": False}

        async def receive():
            if not state["body_sent"]:
                state["body_sent"] = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.sleep(0.3)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/inference/dep-1/v1/chat/completions", "raw_path": b"/inference/dep-1/v1/chat/completions",
            "query_string": b"", "root_path": "", "server": ("node", 80), "client": ("gw", 1234),
            "headers": [(b"x-agent-auth", SECRET.encode()), (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode())],
        }
        started = time.monotonic()
        await app(scope, receive, send)
        return time.monotonic() - started, sent

    took, _ = asyncio.run(scenario())
    assert vllm.aborted.wait(2), "vLLM never saw the caller leave"
    assert took < 2.0


def test_health_follows_the_model_server(node, vllm):
    client = TestClient(node[0])
    assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 200
    vllm.health = "dead"
    res = client.get("/inference/dep-1/healthz", headers=AUTH)
    assert res.status_code == 503 and "health check" in res.json()["detail"]
    # An agent record alone ("ready") isn't enough when vLLM is gone.
    assert client.get("/inference/dep-gone/healthz", headers=AUTH).status_code == 503
    assert client.get("/inference/dep-starting/healthz", headers=AUTH).status_code == 503


def test_one_hung_model_server_doesnt_make_the_others_look_dead(node):
    """The gateway probes before every request. A model server whose /health
    hangs ties up one health check at a time, so the other models' probes
    still answer (a full pool made them all 503, and FAILED after three)."""
    app, svc = node

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://node") as client:
            hung = [client.get("/inference/dep-hung/healthz", headers=AUTH) for _ in range(40)]
            hung_task = asyncio.gather(*hung)
            await asyncio.sleep(0.2)
            healthy = await asyncio.gather(*[client.get("/inference/dep-1/healthz", headers=AUTH) for _ in range(5)])
            return [r.status_code for r in await hung_task], [r.status_code for r in healthy]

    hung, healthy = asyncio.run(scenario())
    assert set(hung) == {503}
    assert healthy == [200] * 5
    assert svc.inference_backend.hung_checks == 1  # 40 probes, one check


def test_a_model_server_that_dies_mid_stream_breaks_the_stream(node):
    """Ending it cleanly looked like a finished answer: the gateway billed it
    as a success and cleared the model's failure count."""
    with pytest.raises(Exception):  # noqa: B017 - the connection breaks (the exact error is the client's)
        with TestClient(node[0]).stream("POST", "/inference/dep-1/v1/chat/completions", headers=AUTH,
                                       json={"model": "m", "messages": [], "mode": "dies"}) as res:
            "".join(res.iter_text())


def test_a_slow_health_check_is_unhealthy_in_time_for_the_gateways_probe(node, vllm):
    vllm.health = "slow"
    started = time.monotonic()
    res = TestClient(node[0]).get("/inference/dep-1/healthz", headers=AUTH)
    assert res.status_code == 503
    assert time.monotonic() - started < 2.0  # the gateway's probe gives up at 2 s


@pytest.mark.parametrize("status, expected", [(400, 400), (422, 422), (500, 502), (None, 502)])
def test_the_agent_chat_alias_keeps_a_4xx_and_runs_off_the_event_loop(node, status, expected):
    app, svc = node

    def invoke(deployment_id, payload):
        raise InferenceRuntimeError("the model server answered", failure_class="x", stage="invoke_inference",
                                    status_code=status)
    svc.invoke_inference = invoke
    res = TestClient(app).post("/agent/v1/deployments/dep-1/chat/completions", headers=AUTH, json={"model": "m"})
    assert res.status_code == expected
    import inspect
    assert not inspect.iscoroutinefunction(routes.chat_completions)
