"""The gateway's signed call passes: good for this machine, one request and a
minute; nothing else gets in once passes are this machine's only credential."""
import base64
import hashlib
import json
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("nacl")
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI, Header, WebSocket  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from greencompute_node_agent.transport import call_pass  # noqa: E402
from greencompute_node_agent.transport.security import validate_auth  # noqa: E402
from nacl.signing import SigningKey  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

GATEWAY = SigningKey.generate()
BASE = "http://203.0.113.7:8007"


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def make_pass(method="GET", selector="/pods/d1/stats", body=b"", *, aud="203.0.113.7:8007", key=GATEWAY,
              now=None, lifetime=60, nonce=None):
    issued = int(time.time() if now is None else now)
    claims = {"aud": aud, "bh": hashlib.sha256(body).hexdigest(), "exp": issued + lifetime, "iat": issued,
              "m": method, "n": nonce or b64(hashlib.sha256(f"{time.time_ns()}".encode()).digest()[:9]), "p": selector}
    signed = call_pass.PREFIX + b64(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode())
    return f"{signed}.{b64(key.sign(signed.encode()).signature)}"


@pytest.fixture(autouse=True)
def machine(monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_GATEWAY_PUBLIC_KEY", base64.b64encode(bytes(GATEWAY.verify_key)).decode())
    monkeypatch.setenv("GREENCOMPUTE_MINER_API_BASE_URL", BASE)
    monkeypatch.delenv("GREENCOMPUTE_NODE_CALL_AUDIENCES", raising=False)
    call_pass.forget()
    yield
    call_pass.forget()


def check(token, **kw):
    args = dict(method="GET", selector="/pods/d1/stats", body=b"")
    args.update(kw)
    call_pass.verify(token, **args)


def test_a_pass_for_this_request_is_accepted_once():
    token = make_pass()
    check(token)
    with pytest.raises(call_pass.PassRefused, match="already used"):
        check(token)


@pytest.mark.parametrize("change, why", [
    (dict(aud="198.51.100.9:8007"), "another machine"),
    (dict(method="POST"), "another request"),
    (dict(selector="/pods/d2/stats"), "another request"),
    (dict(selector="/pods/d1/stats?tail=5"), "another request"),
    (dict(body=b'{"command":"id"}'), "another body"),
    (dict(now=time.time() - 200), "expired"),
    (dict(now=time.time() + 200), "not valid yet"),
    (dict(lifetime=3600), "lifetime too long"),
    (dict(key=SigningKey.generate()), "bad signature"),
])
def test_a_pass_made_for_something_else_is_refused(change, why):
    with pytest.raises(call_pass.PassRefused, match=why):
        check(make_pass(**change))


def test_tampering_and_junk_are_refused():
    token = make_pass()
    signed, _, signature = token.rpartition(".")
    claims = json.loads(base64.urlsafe_b64decode(signed[len(call_pass.PREFIX):] + "=="))
    claims["aud"] = "203.0.113.7:8007"
    claims["p"] = "/pods/d9/exec"
    forged = call_pass.PREFIX + b64(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode())
    for bad in (f"{forged}.{signature}", signed, "gct1..", "gct1.e30.AAAA", "gct1.!!!.???", token[:-3] + "AAA"):
        with pytest.raises(call_pass.PassRefused):
            check(bad, selector="/pods/d9/exec")


def test_no_key_means_no_pass_is_good(monkeypatch):
    monkeypatch.delenv("GREENCOMPUTE_GATEWAY_PUBLIC_KEY")
    with pytest.raises(call_pass.PassRefused, match="no gateway key"):
        check(make_pass())


def test_a_second_key_is_trusted_while_one_is_replaced(monkeypatch):
    new = SigningKey.generate()
    both = ",".join(base64.b64encode(bytes(k.verify_key)).decode() for k in (GATEWAY, new))
    monkeypatch.setenv("GREENCOMPUTE_GATEWAY_PUBLIC_KEY", both)
    check(make_pass(key=new))
    check(make_pass())


def app_with(cfg):
    app = FastAPI()

    @app.post("/pods/{deployment_id}/exec")
    def run(deployment_id: str, payload: dict, x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth")):
        validate_auth(x_agent_auth, cfg, sensitive=True)
        return {"ran": payload["command"], "saw_pass": x_agent_auth == call_pass.LOCAL_PASS}

    @app.get("/healthz/{deployment_id}")
    def health(deployment_id: str, x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth")):
        validate_auth(x_agent_auth, cfg, sensitive=False)
        return {"ok": True}

    @app.websocket("/pods/{deployment_id}/terminal")
    async def terminal(websocket: WebSocket, deployment_id: str):
        try:
            validate_auth(websocket.headers.get("x-agent-auth"), cfg, sensitive=True)
        except fastapi.HTTPException:
            await websocket.close(code=4401)
            return
        await websocket.accept()
        await websocket.send_text("ready")
        await websocket.close()

    app.add_middleware(call_pass.CallPassMiddleware)
    return TestClient(app)


NO_SECRET = SimpleNamespace(agent_auth_secret=None, inference_auth_secret=None, compute_auth_secret=None)
OLD_SECRET = SimpleNamespace(agent_auth_secret=None, inference_auth_secret="old-shared-secret", compute_auth_secret=None)


def test_routes_run_on_a_good_pass_and_see_the_body():
    client = app_with(NO_SECRET)
    body = json.dumps({"command": "nvidia-smi"}).encode()
    answer = client.post("/pods/d1/exec", content=body, headers={
        "X-Agent-Auth": make_pass("POST", "/pods/d1/exec", body), "content-type": "application/json"})
    assert answer.status_code == 200 and answer.json() == {"ran": "nvidia-smi", "saw_pass": True}


def test_passes_only_machine_refuses_everything_else():
    client = app_with(NO_SECRET)
    body = json.dumps({"command": "id"}).encode()
    json_type = {"content-type": "application/json"}
    assert client.post("/pods/d1/exec", content=body, headers=json_type).status_code == 401
    assert client.get("/healthz/d1").status_code == 401
    for presented in ("old-shared-secret", call_pass.PREFIX + "junk.junk", make_pass("POST", "/pods/d2/exec", body),
                      make_pass("POST", "/pods/d1/exec", b'{"command": "rm -rf /"}')):
        refused = client.post("/pods/d1/exec", content=body, headers={"X-Agent-Auth": presented, **json_type})
        assert refused.status_code == 401, presented[:20]
    # the old secret as a fallback is worth nothing once the machine holds none
    refused = client.post("/pods/d1/exec", content=body, headers={
        "X-Agent-Auth": make_pass("POST", "/pods/d9/exec", body), "X-Agent-Auth-Fallback": "old-shared-secret", **json_type})
    assert refused.status_code == 401


def test_a_replayed_pass_is_refused_by_the_route():
    client = app_with(NO_SECRET)
    token = make_pass("GET", "/healthz/d1")
    assert client.get("/healthz/d1", headers={"X-Agent-Auth": token}).status_code == 200
    assert client.get("/healthz/d1", headers={"X-Agent-Auth": token}).status_code == 401


def test_while_the_old_secret_is_still_set_both_work():
    client = app_with(OLD_SECRET)
    body = json.dumps({"command": "id"}).encode()
    json_type = {"content-type": "application/json"}
    assert client.post("/pods/d1/exec", content=body, headers={"X-Agent-Auth": "old-shared-secret", **json_type}).status_code == 200
    good = client.post("/pods/d1/exec", content=body, headers={"X-Agent-Auth": make_pass("POST", "/pods/d1/exec", body), **json_type})
    assert good.status_code == 200 and good.json()["saw_pass"] is True
    # a pass this machine can't accept, with the old secret beside it
    aside = client.post("/pods/d1/exec", content=body, headers={
        "X-Agent-Auth": make_pass("POST", "/pods/d1/exec", body, aud="other:8007"),
        "X-Agent-Auth-Fallback": "old-shared-secret", **json_type})
    assert aside.status_code == 200 and aside.json()["saw_pass"] is False
    wrong = client.post("/pods/d1/exec", content=body, headers={
        "X-Agent-Auth": make_pass("POST", "/pods/d1/exec", body, aud="other:8007"),
        "X-Agent-Auth-Fallback": "wrong", **json_type})
    assert wrong.status_code == 401
    # the fallback header alone is not a credential
    assert client.post("/pods/d1/exec", content=body, headers={"X-Agent-Auth-Fallback": "old-shared-secret", **json_type}).status_code == 401


def test_the_local_pass_cannot_be_guessed_from_outside():
    client = app_with(NO_SECRET)
    assert client.get("/healthz/d1", headers={"X-Agent-Auth": "x" * len(call_pass.LOCAL_PASS)}).status_code == 401
    assert len(call_pass.LOCAL_PASS) >= 40


def test_terminal_socket_needs_a_pass_for_its_own_address():
    client = app_with(NO_SECRET)
    selector = "/pods/d1/terminal?cols=80&rows=24&shell=auto"
    with client.websocket_connect(selector, headers={"X-Agent-Auth": make_pass("GET", selector)}) as ws:
        assert ws.receive_text() == "ready"
    for presented in (None, "old-shared-secret", make_pass("GET", "/pods/d2/terminal?cols=80&rows=24&shell=auto")):
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(selector, headers={"X-Agent-Auth": presented} if presented else {}) as ws:
                ws.receive_text()
        assert closed.value.code == 4401


def test_machine_without_key_or_secret_keeps_its_old_behaviour(monkeypatch):
    monkeypatch.delenv("GREENCOMPUTE_GATEWAY_PUBLIC_KEY")
    client = app_with(NO_SECRET)
    assert client.get("/healthz/d1").status_code == 200
    assert client.post("/pods/d1/exec", json={"command": "id"}).status_code == 503


def test_a_restart_takes_these_settings_from_the_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GREENCOMPUTE_INFERENCE_AUTH_SECRET", "baked-into-the-container")
    monkeypatch.setenv("GREENCOMPUTE_MINER_HOTKEY", "unchanged")
    monkeypatch.delenv("GREENCOMPUTE_GATEWAY_PUBLIC_KEY")
    monkeypatch.setenv("GREENCOMPUTE_NODE_CALL_AUDIENCES", "")
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "GREENCOMPUTE_MINER_HOTKEY=from-the-file\n"
        "export GREENCOMPUTE_GATEWAY_PUBLIC_KEY=\"abc=\"\n"
        "GREENCOMPUTE_INFERENCE_AUTH_SECRET=\n"
        "GREENCOMPUTE_NODE_CALL_AUDIENCES = 'a:1, b:2'\n"
        "not a setting line\n"
    )
    import os
    taken = call_pass.apply_settings_file(str(env))
    assert sorted(taken) == sorted(call_pass.RESTART_SETTINGS)
    assert os.environ["GREENCOMPUTE_GATEWAY_PUBLIC_KEY"] == "abc="
    assert os.environ["GREENCOMPUTE_INFERENCE_AUTH_SECRET"] == ""
    assert os.environ["GREENCOMPUTE_NODE_CALL_AUDIENCES"] == "a:1, b:2"
    assert os.environ["GREENCOMPUTE_MINER_HOTKEY"] == "unchanged"
    assert call_pass.apply_settings_file(str(tmp_path / "missing")) == []


def test_local_caller_is_loopback_only():
    from types import SimpleNamespace

    def request(host):
        return SimpleNamespace(client=SimpleNamespace(host=host) if host is not None else None)

    assert call_pass.local_caller(request("127.0.0.1"))
    assert call_pass.local_caller(request("::1"))
    assert not call_pass.local_caller(request("203.0.113.7"))
    assert not call_pass.local_caller(request("172.17.0.1"))
    assert not call_pass.local_caller(request("testclient"))
    assert not call_pass.local_caller(request(""))
    assert not call_pass.local_caller(request(None))
