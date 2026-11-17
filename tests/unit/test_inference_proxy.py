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
from greencompute_node_agent.domain.inference import DockerInferenceBackend, InferenceRuntimeError  # noqa: E402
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
        self.server.health_hits += 1
        if mode == "stall":  # vLLM's event loop busy for a moment (a huge prompt, images)
            time.sleep(1.7)
        elif mode == "hang":  # accepts the connection, never answers in time
            time.sleep(4)
        self._send(200 if mode in ("ok", "stall", "hang") else 500, {"ok": mode == "ok"})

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
    server.health, server.health_hits, server.seen, server.aborted = "ok", 0, [], threading.Event()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def docker_backend():
    """The real DockerInferenceBackend (its health check is what matters
    here), without the docker probing its constructor does."""
    backend = DockerInferenceBackend.__new__(DockerInferenceBackend)
    backend.backend_name = "docker"
    return backend


@pytest.fixture
def other_vllm():
    """A second model server on the same machine."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
    server.daemon_threads = True
    server.health, server.health_hits, server.seen, server.aborted = "ok", 0, [], threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def node(vllm, other_vllm, monkeypatch):
    monkeypatch.setattr(routes, "MODEL_HEALTH_CHECK_SECONDS", 2.5)  # a hang (4 s) outlasts one check
    for memory in (routes._HEALTH_CHECKS, routes._LAST_CHECK, routes._BUSY_SINCE):
        memory.clear()
    url = f"http://127.0.0.1:{vllm.server_address[1]}"
    other = f"http://127.0.0.1:{other_vllm.server_address[1]}"
    runtimes = {
        "dep-1": SimpleNamespace(deployment_id="dep-1", status="ready", runtime_url=url, metadata={}, container_id="c1"),
        "dep-gone": SimpleNamespace(deployment_id="dep-gone", status="ready", runtime_url="http://127.0.0.1:9",
                                    metadata={}, container_id="c2"),
        "dep-starting": SimpleNamespace(deployment_id="dep-starting", status="starting", runtime_url=url,
                                        metadata={}, container_id=None),
        "dep-2": SimpleNamespace(deployment_id="dep-2", status="ready", runtime_url=other, metadata={},
                                 container_id="c3"),
    }
    monkeypatch.setattr(DockerInferenceBackend, "_container_gone", staticmethod(lambda cid: False))
    svc = SimpleNamespace(repository=SimpleNamespace(get_runtime=runtimes.get), inference_backend=docker_backend())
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
    res = client.get("/inference/dep-1/healthz", headers=AUTH)
    assert res.status_code == 200 and res.json()["status"] == "ok"
    vllm.health = "dead"  # a dead engine answers its /health with a 5xx
    res = client.get("/inference/dep-1/healthz", headers=AUTH)
    assert res.status_code == 503 and "health check" in res.json()["detail"]
    # An agent record alone ("ready") isn't enough when nothing listens.
    assert client.get("/inference/dep-gone/healthz", headers=AUTH).status_code == 503
    assert client.get("/inference/dep-starting/healthz", headers=AUTH).status_code == 503


def test_a_stalled_health_check_is_busy_not_down(node, vllm):
    """Review H1: vLLM's /health took 1.7 s (its event loop busy) while three
    requests arrived; all three probes said down and the shared model went
    FAILED. Connected but slow is busy: up, answered in time for the
    gateway's 2 s probe."""
    app, _ = node
    vllm.health = "stall"

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://node") as client:
            started = time.monotonic()
            answers = await asyncio.gather(*[client.get("/inference/dep-1/healthz", headers=AUTH) for _ in range(3)])
            return answers, time.monotonic() - started

    answers, took = asyncio.run(scenario())
    assert [r.status_code for r in answers] == [200, 200, 200]
    assert all(r.json()["status"] == "busy" and r.headers["x-gc-model-busy"] == "1" for r in answers)
    assert took < 2.0
    assert vllm.health_hits == 1  # one check for all three


def test_busy_with_a_dead_container_is_down(node, vllm, monkeypatch):
    vllm.health = "hang"
    monkeypatch.setattr(DockerInferenceBackend, "_container_gone", staticmethod(lambda cid: True))
    # The first answer is busy (the check is still waiting); once the check
    # runs out of time and finds the container gone, down.
    with TestClient(node[0]) as client:  # one event loop, as under uvicorn
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 200
        time.sleep(1.3)
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 503


def test_busy_for_too_long_is_down(node, vllm, monkeypatch):
    """A server that accepts connections but never answers is wedged, not busy."""
    monkeypatch.setattr(routes, "MODEL_BUSY_LIMIT_SECONDS", 0.5)
    vllm.health = "hang"
    with TestClient(node[0]) as client:
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 200  # busy
        time.sleep(0.2)
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 503  # busy for longer than the limit
        vllm.health = "ok"
        time.sleep(3)  # the hung check ends; the next one answers
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 200


def test_one_hung_model_server_doesnt_make_the_others_look_dead(node, vllm, other_vllm):
    """The gateway probes before every request. A model server whose /health
    hangs ties up one health check at a time, so the other models' probes
    still answer (a full pool made them all 503, and FAILED after three)."""
    app, _ = node
    vllm.health = "hang"

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://node") as client:
            hung = [client.get("/inference/dep-1/healthz", headers=AUTH) for _ in range(40)]
            hung_task = asyncio.gather(*hung)
            await asyncio.sleep(0.2)
            healthy = await asyncio.gather(*[client.get("/inference/dep-2/healthz", headers=AUTH) for _ in range(5)])
            return [r.status_code for r in await hung_task], [r.json()["status"] for r in healthy]

    hung, healthy = asyncio.run(scenario())
    assert set(hung) == {200}  # busy
    assert healthy == ["ok"] * 5
    assert vllm.health_hits == 1  # 40 probes, one check


def test_a_model_server_that_dies_mid_stream_breaks_the_stream(node):
    """Ending it cleanly looked like a finished answer: the gateway billed it
    as a success and cleared the model's failure count."""
    with pytest.raises(Exception):  # noqa: B017 - the connection breaks (the exact error is the client's)
        with TestClient(node[0]).stream("POST", "/inference/dep-1/v1/chat/completions", headers=AUTH,
                                       json={"model": "m", "messages": [], "mode": "dies"}) as res:
            "".join(res.iter_text())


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


def test_one_model_cant_take_every_proxy_thread(node, monkeypatch):
    """Review H3: with every proxy thread held by one model's long requests,
    every other model on the machine waited. Each model now has its own cap;
    over it, 503 model_busy at once (the gateway tries another replica)."""
    app, _ = node
    monkeypatch.setattr(routes, "INFERENCE_PER_MODEL_IN_FLIGHT", 2)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://node", timeout=10) as client:
            def post(dep, mode):
                return client.post(f"/inference/{dep}/v1/chat/completions", headers=AUTH,
                                   json={"model": "m", "messages": [], "mode": mode})
            slow = [asyncio.create_task(post("dep-1", "slow")) for _ in range(2)]
            await asyncio.sleep(0.3)
            started = time.monotonic()
            third = await post("dep-1", "ok")
            other = await post("dep-2", "ok")
            took = time.monotonic() - started
            return third, other, took, [r.status_code for r in await asyncio.gather(*slow)]

    third, other, took, slow = asyncio.run(scenario())
    assert third.status_code == 503 and third.headers["x-gc-node-error"] == "model_busy"
    assert third.headers["retry-after"] == "2"
    assert other.status_code == 200 and took < 1.5
    assert slow == [200, 200]
    assert routes._IN_FLIGHT == {}  # every place given back


def test_a_streams_place_is_given_back_when_it_ends(node):
    with TestClient(node[0]) as client:
        with client.stream("POST", "/inference/dep-1/v1/chat/completions", headers=AUTH,
                           json={"model": "m", "messages": [], "mode": "chunked"}) as res:
            "".join(res.iter_text())
    import gc
    gc.collect()
    assert routes._IN_FLIGHT == {}


def test_one_busy_probe_after_a_quiet_gap_is_busy_not_down(node, vllm, monkeypatch):
    """Review round 2, M1: a busy streak's start stayed until a probe that
    wasn't busy, so one busy probe minutes after a burst read as busy for
    minutes: down. A check that ends "ok" ends the streak, and so does a
    gap of more than 30 s since the last busy answer."""
    from types import SimpleNamespace

    with TestClient(node[0]) as client:
        vllm.health = "stall"  # /health takes 1.7 s: busy, then answers
        assert client.get("/inference/dep-1/healthz", headers=AUTH).json()["status"] == "busy"
        time.sleep(2.0)  # that check finishes "ok"
        real = time.monotonic
        monkeypatch.setattr(routes, "time", SimpleNamespace(monotonic=lambda: real() + 400))  # 400 s of quiet
        res = client.get("/inference/dep-1/healthz", headers=AUTH)
        assert res.status_code == 200 and res.json()["status"] == "busy"


def test_a_busy_streak_ends_after_a_gap_even_without_an_answer(node, vllm, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(routes, "MODEL_BUSY_LIMIT_SECONDS", 60.0)
    vllm.health = "hang"  # every check runs out of time: busy
    offset = [0.0]
    real = time.monotonic
    monkeypatch.setattr(routes, "time", SimpleNamespace(monotonic=lambda: real() + offset[0]))
    with TestClient(node[0]) as client:
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 200
        offset[0] = 400.0  # nobody asked for 400 s
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 200  # a new streak
        for later in (425.0, 450.0):  # asked every 25 s, busy each time
            offset[0] = later
            assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 200
        offset[0] = 470.0  # busy without a break for 70 s, past the 60 s limit: down
        assert client.get("/inference/dep-1/healthz", headers=AUTH).status_code == 503


def test_the_per_model_cap_is_256_and_0_turns_it_off(node, monkeypatch):
    assert routes.INFERENCE_PER_MODEL_IN_FLIGHT == 256  # vLLM's own max_num_seqs
    monkeypatch.setattr(routes, "INFERENCE_PER_MODEL_IN_FLIGHT", 0)
    slots = [routes._claim_in_flight("dep-x") for _ in range(1000)]
    assert all(slot is not None for slot in slots)
    for slot in slots:
        slot.release()
    assert routes._IN_FLIGHT == {}
