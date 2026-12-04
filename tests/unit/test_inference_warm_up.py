"""A model is reported ready only after its slow first request.

4 December 2026: vLLM answered /health as soon as it listened, and the first
request to each freshly loaded catalog model then took 38 seconds (0.3 for
the second). The validator's first probe of every new replica timed out at
30 seconds, and a customer's first request waited as long.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from greencompute_node_agent.domain.inference import DockerInferenceBackend
from greencompute_protocol import UnifiedRuntimeRecord, WorkloadKind


@pytest.fixture()
def model():
    """A stand-in for a vLLM server. `model.chat_status` is what it answers a
    chat completion with; `model.seen` is every request it got."""
    state = type("State", (), {"seen": [], "chat_status": 200, "models": [{"id": "Qwen/Qwen2.5-7B-Instruct"}]})()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _answer(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            state.seen.append(("GET", self.path, None))
            self._answer(200, {"data": state.models})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.seen.append(("POST", self.path, body))
            self._answer(state.chat_status, {"choices": [{"message": {"content": "H"}}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()


def _runtime(url):
    return UnifiedRuntimeRecord(deployment_id="d1", workload_id="w1", hotkey="h", node_id="n",
                                workload_kind=WorkloadKind.INFERENCE, model_identifier="m", runtime_url=url)


def _backend():
    return DockerInferenceBackend(default_image="vllm", health_timeout_seconds=60.0)


def test_the_first_request_is_ours(model, caplog):
    caplog.set_level("INFO")
    _backend()._warm_up(_runtime(model.url))
    # It asks the server what it serves, then sends that model one token's worth of work.
    assert model.seen == [
        ("GET", "/v1/models", None),
        ("POST", "/v1/chat/completions", {"model": "Qwen/Qwen2.5-7B-Instruct",
                                          "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}),
    ]
    assert "warmed up for d1" in caplog.text


@pytest.mark.parametrize("break_it", ["no chat template", "serves nothing", "not listening"])
def test_a_warm_up_that_fails_never_fails_a_healthy_model(model, caplog, break_it):
    url = model.url
    if break_it == "no chat template":
        model.chat_status = 400
    elif break_it == "serves nothing":
        model.models = []
    else:
        url = "http://127.0.0.1:9"   # nothing listens there
    _backend()._warm_up(_runtime(url))   # returns: the model is reported ready as it always was
    assert "warm-up for d1 did not finish" in caplog.text


def test_it_can_be_switched_off(model, monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_INFERENCE_WARMUP_TIMEOUT_SECONDS", "0")
    _backend()._warm_up(_runtime(model.url))
    assert model.seen == []


def test_a_model_is_warmed_up_after_it_is_healthy_and_before_it_is_ready():
    """In `start_runtime`, the warm-up sits between the health wait and the
    return (the return is what reports the model ready)."""
    import inspect

    source = inspect.getsource(DockerInferenceBackend.start_runtime)
    health, warm, done = (source.rindex(mark) for mark in (
        "self._wait_for_health(runtime)", "self._warm_up(runtime)", "return runtime"))
    assert health < warm < done
