"""Unified node agent routes — agent lifecycle + inference + compute endpoints."""

from __future__ import annotations

import asyncio
import http.client
import inspect
import json
import logging
import os
import socket
import threading
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Header, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse

from greencompute_protocol import (
    WorkloadKind,
    CapacityUpdate,
    Heartbeat,
    MinerRegistration,
)

from greencompute_node_agent.transport.redaction import redact
from greencompute_node_agent.transport.security import validate_auth

router = APIRouter()
logger = logging.getLogger(__name__)

# Service instance — set by main.py during app startup
_service = None
_settings = None


def set_service(svc: Any, settings: Any) -> None:
    global _service, _settings
    _service = svc
    _settings = settings


def _svc():
    if _service is None:
        raise HTTPException(status_code=503, detail="service not initialized")
    return _service


def _cfg():
    if _settings is None:
        raise HTTPException(status_code=503, detail="settings not initialized")
    return _settings


def _runtime_public_dump(runtime: Any) -> dict:
    """Serialize a runtime record with secret metadata fields redacted."""
    return redact(runtime.model_dump(mode="json"))


# --- Agent lifecycle endpoints ---


@router.post("/agent/v1/register")
def register(
    payload: MinerRegistration,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    result = _svc().onboard(payload)
    return result.model_dump(mode="json")


@router.post("/agent/v1/capacity")
def publish_capacity(
    payload: CapacityUpdate,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    result = _svc().publish_capacity(payload)
    return result.model_dump(mode="json")


@router.post("/agent/v1/heartbeat")
def publish_heartbeat(
    payload: Heartbeat,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    result = _svc().publish_heartbeat(payload)
    return result.model_dump(mode="json")


@router.get("/agent/v1/leases/{hotkey}")
def list_leases(
    hotkey: str,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> list[dict]:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    leases = _svc().sync_leases(hotkey)
    if leases is None:
        raise HTTPException(status_code=502, detail="the control plane didn't return a lease list")
    return [lease.model_dump(mode="json") for lease in leases]


@router.post("/agent/v1/reconcile/{hotkey}")
def reconcile(
    hotkey: str,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    _svc().reconcile_once(hotkey)
    return {"status": "ok"}


@router.post("/agent/v1/recovery/{hotkey}")
def recovery(
    hotkey: str,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    return _svc().recover_runtime_state(hotkey)


# --- Runtime observability ---


@router.get("/agent/v1/runtimes")
def list_runtimes(
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> list[dict]:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    return [_runtime_public_dump(rt) for rt in _svc().repository.snapshot_runtimes()]


@router.get("/agent/v1/runtimes/summary")
def runtime_summary(
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    return _svc().runtime_summary()


@router.get("/agent/v1/runtimes/{deployment_id}")
def get_runtime(
    deployment_id: str,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    runtime = _svc().repository.get_runtime(deployment_id)
    if runtime is None:
        raise HTTPException(status_code=404, detail="runtime not found")
    return _runtime_public_dump(runtime)


@router.post("/agent/v1/deployments/{deployment_id}/chat/completions")
def chat_completions(
    deployment_id: str,
    payload: dict,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    # Fail-closed: the gateway reaches inference via /inference/{id}/v1/chat/completions,
    # not this /agent/v1 alias, so closing it removes a second unauthenticated entrypoint.
    # A plain `def`: the call to the model blocks for as long as it generates,
    # so it runs on the threadpool, never on the event loop every route shares.
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    from greencompute_node_agent.domain.inference import InferenceRuntimeError

    try:
        result = _svc().invoke_inference(deployment_id, payload)
    except ValueError as exc:  # the body isn't a chat request (pydantic)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except InferenceRuntimeError as exc:
        status = getattr(exc, "status_code", None)
        raise HTTPException(status_code=status if status and 400 <= status < 500 else 502, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="inference deployment not found or not ready")
    return result.model_dump(mode="json") if hasattr(result, "model_dump") else result


@router.get("/inference/{deployment_id}/healthz")
async def inference_healthz(
    deployment_id: str,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    """Whether this inference runtime can serve: it is ready here AND its
    model server (vLLM) answers its own health check. The gateway probes
    this before routing to a deployment and after a request to it fails,
    and counts it toward FAILED (then a replacement) only when it fails, so
    it has to see a crashed model server, not just this agent's record."""
    validate_auth(x_agent_auth, _cfg(), sensitive=False)
    runtime = await asyncio.to_thread(_svc().repository.get_runtime, deployment_id)
    if runtime is None or runtime.status != "ready" or not runtime.runtime_url:
        raise HTTPException(status_code=503, detail="not ready")
    state = await _model_server_state(runtime)
    if state == "down":
        raise HTTPException(status_code=503, detail="the model server isn't answering its health check")
    if state == "busy":
        # Connected, just slow to answer (its event loop is busy with a big
        # prompt): up. Reporting it down let one stall fail a shared model.
        return JSONResponse({"status": "busy", "deployment_id": deployment_id}, headers={"X-GC-Model-Busy": "1"})
    return {"status": "ok", "deployment_id": deployment_id}


#: The health check of each deployment's model server that is running now.
#: Probes of one deployment share it, so a hung model server ties up one
#: health thread, never all of them: the gateway probes before every request,
#: and a full pool made every other model on the machine look dead.
_HEALTH_CHECKS: dict[str, asyncio.Future] = {}


#: Each deployment's busy streak: (since, last busy answer). Busy without a
#: break for MODEL_BUSY_LIMIT_SECONDS is down.
_BUSY_SINCE: dict[str, tuple[float, float]] = {}
#: Each deployment's last finished health check: (state, when). A probe that
#: gives up waiting on a running check uses it when it is recent and "down".
_LAST_CHECK: dict[str, tuple[str, float]] = {}


def _check_health(backend: Any, runtime: Any) -> str:
    """"ok", "busy" (connected, slow to answer) or "down" (refused, an
    error status, a dead container)."""
    try:
        if "timeout" in inspect.signature(backend.health).parameters:
            result = backend.health(runtime, timeout=MODEL_HEALTH_CHECK_SECONDS)
        else:
            result = backend.health(runtime)
    except Exception:  # noqa: BLE001 - the backend raising: not healthy
        return "down"
    if not isinstance(result, dict):
        return "ok" if result else "down"
    if result.get("busy") or result.get("status") == "busy":
        return "busy"
    return "ok" if result.get("healthy", result.get("status") == "ok") else "down"


async def _model_server_state(runtime: Any) -> str:
    """The model server's state for the healthz route, within
    MODEL_HEALTH_TIMEOUT_SECONDS: a check still running then is "busy"
    (slow, but connected), not down. Busy for longer than
    MODEL_BUSY_LIMIT_SECONDS without a break is down (a wedged server)."""
    backend = getattr(_svc(), "inference_backend", None)
    if backend is None:
        return "ok"
    key = getattr(runtime, "deployment_id", None) or str(id(runtime))
    loop = asyncio.get_running_loop()
    check = _HEALTH_CHECKS.get(key)
    if check is None or check.done() or check.get_loop() is not loop:
        check = loop.run_in_executor(_HEALTH_POOL, _check_health, backend, runtime)
        _HEALTH_CHECKS[key] = check

        def finished(done: asyncio.Future, key: str = key) -> None:
            if _HEALTH_CHECKS.get(key) is done:
                _HEALTH_CHECKS.pop(key, None)
            if not done.cancelled() and done.exception() is None:
                _LAST_CHECK[key] = (done.result(), time.monotonic())
                if done.result() == "ok":
                    _BUSY_SINCE.pop(key, None)  # it answered in time after all: the streak is over
        check.add_done_callback(finished)
    try:
        state = await asyncio.wait_for(asyncio.shield(check), MODEL_HEALTH_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        state = "busy"  # still waiting on an answer: connected, slow
        last = _LAST_CHECK.get(key)
        if last is not None and last[0] == "down" and time.monotonic() - last[1] <= MODEL_HEALTH_CHECK_SECONDS:
            state = "down"  # the check that just ended said so
    except Exception:  # noqa: BLE001
        state = "down"
    now = time.monotonic()
    if state != "busy":
        _BUSY_SINCE.pop(key, None)
        return state
    since, last = _BUSY_SINCE.get(key, (now, now))
    if now - last > MODEL_BUSY_STREAK_GAP_SECONDS:
        since = now  # the last busy answer was long ago: a new streak
    _BUSY_SINCE[key] = (since, now)
    if MODEL_BUSY_LIMIT_SECONDS and now - since > MODEL_BUSY_LIMIT_SECONDS:
        return "down"
    return "busy"


@router.post("/pods/{deployment_id}/exec")
def pod_exec(
    deployment_id: str,
    body: dict,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    """Run a command in the pod, as root, from /workspace: {command,
    timeout_seconds (1-120)}. Only with the node secret (sensitive)."""
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    from greencompute_node_agent.domain.pod_exec import MAX_COMMAND_CHARS, MAX_TIMEOUT_SECONDS, run_in_pod

    command = body.get("command") if isinstance(body, dict) else None
    if not isinstance(command, str) or not command.strip() or len(command) > MAX_COMMAND_CHARS or "\x00" in command:
        raise HTTPException(status_code=400, detail=f"command must be 1-{MAX_COMMAND_CHARS} characters")
    timeout = body.get("timeout_seconds", 60)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= MAX_TIMEOUT_SECONDS:
        raise HTTPException(status_code=400, detail=f"timeout_seconds must be 1-{MAX_TIMEOUT_SECONDS}")
    runtime = _svc().repository.get_runtime(deployment_id)
    if runtime is None or not runtime.container_id or runtime.status != "ready":
        raise HTTPException(status_code=409, detail="the pod isn't running")
    if runtime.workload_kind not in ("pod", WorkloadKind.POD):
        raise HTTPException(status_code=409, detail="commands run only in rentals (pods)")
    from greencompute_node_agent.domain.pod_exec import BusyError

    try:
        return run_in_pod(runtime.container_id, command, timeout_seconds=timeout)
    except BusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "5"}) from exc


@router.get("/pods/{deployment_id}/logs")
def pod_logs(
    deployment_id: str,
    lines: int = 200,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    """The pod's recent output: its start command's log and its container
    log, the last `lines` lines of each (at most 2000). A job's output can
    hold secrets, so only with the node secret (sensitive)."""
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    runtime = _svc().repository.get_runtime(deployment_id)
    if runtime is None or not runtime.container_id:
        raise HTTPException(status_code=404, detail="runtime not found")
    from greencompute_node_agent.domain.pod_logs import collect_pod_logs

    env = runtime.metadata.get("env_vars") or {}
    return collect_pod_logs(runtime.container_id, lines=lines,
                            has_command=isinstance(env, dict) and bool(env.get("GC_START_COMMAND_B64")))


@router.get("/pods/{deployment_id}/stats")
def pod_stats(
    deployment_id: str,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    """Live resource stats for a running pod/inference runtime.

    Best-effort — any probe that fails is omitted from the response so the UI
    can show partial data. Returns at most a few dozen bytes of JSON.
    """
    validate_auth(x_agent_auth, _cfg(), sensitive=False)
    runtime = _svc().repository.get_runtime(deployment_id)
    if runtime is None or not runtime.container_id:
        raise HTTPException(status_code=404, detail="runtime not found")
    if runtime.status != "ready":
        # Runtime exists but not running — return empty stats rather than 404
        # so the UI can keep polling without flipping into an error state.
        return {}
    from greencompute_node_agent.domain.pod_stats import collect_pod_stats
    gpu_devices = runtime.metadata.get("gpu_devices") or []
    try:
        gpu_device_ids = [int(d) for d in gpu_devices]
    except (TypeError, ValueError):
        gpu_device_ids = []
    return collect_pod_stats(
        container_id=runtime.container_id,
        gpu_device_ids=gpu_device_ids,
        workspace_path="/workspace",
    )


#: Hard stop for one terminal, over the gateway's own 4-hour limit: if the
#: gateway lost track of a session, this machine still ends it.
TERMINAL_MAX_SECONDS = 5 * 3600
#: Keystrokes waiting for the pod to read them. Past this, new input is
#: dropped (with a notice) rather than waited for: the socket is always read,
#: so a hang-up is noticed even while the program in the pod reads nothing.
TERMINAL_INPUT_BUFFER_BYTES = 1024 * 1024
#: At most this many size changes a second reach the pod (each one is a call
#: to the docker daemon every renter on the machine shares).
TERMINAL_RESIZES_PER_SECOND = 10
_INPUT_DROPPED = json.dumps({
    "type": "notice", "code": "input_dropped",
    "message": "The program in your terminal isn't reading input, so some of what you typed or pasted was "
               "dropped. Press Ctrl-C to stop it, or wait for it to finish."})


async def _terminal_refuse(websocket: WebSocket, close_code: int, code: str, message: str) -> None:
    """Tell the gateway why (an `error` message, then a 4xxx close code)."""
    with suppress(Exception):
        await websocket.accept()
        await websocket.send_text(json.dumps({"type": "error", "code": code, "message": message}))
        await websocket.close(code=close_code, reason=code)


@router.websocket("/pods/{deployment_id}/terminal")
async def pod_terminal(websocket: WebSocket, deployment_id: str) -> None:
    """An interactive root shell in the pod, from /workspace, for the
    website's terminal (relayed by the gateway). Only with the node secret
    (sensitive), only in running pods. Query: cols, rows, shell (auto, bash
    or sh). Binary frames are terminal bytes both ways; text frames are JSON:
    in, {"type": "resize", "cols", "rows"}, {"type": "input", "data"} and
    {"type": "ping"}; out, {"type": "ready"}, {"type": "exit", "code"},
    {"type": "error", "code", "message"} and {"type": "pong"}."""
    try:
        validate_auth(websocket.headers.get("x-agent-auth"), _cfg(), sensitive=True)
    except HTTPException:
        # Before accepting: the handshake itself is refused (HTTP 403).
        await websocket.close(code=4401)
        return
    from greencompute_node_agent.domain.pod_terminal import SHELLS, BusyError, Terminal

    shell = websocket.query_params.get("shell") or "auto"
    if shell not in SHELLS:
        await _terminal_refuse(websocket, 4400, "invalid_request", f"shell must be one of {', '.join(SHELLS)}")
        return
    runtime = await asyncio.to_thread(_svc().repository.get_runtime, deployment_id)
    if runtime is None:
        await _terminal_refuse(websocket, 4404, "not_found", "no such pod on this machine")
        return
    if runtime.workload_kind not in ("pod", WorkloadKind.POD):
        await _terminal_refuse(websocket, 4409, "conflict", "terminals open only in rentals (pods)")
        return
    if runtime.status != "ready" or not runtime.container_id:
        await _terminal_refuse(websocket, 4409, "conflict", "the pod isn't running")
        return
    try:
        term = Terminal(runtime.container_id, cols=websocket.query_params.get("cols"),
                        rows=websocket.query_params.get("rows"), shell=shell)
        await asyncio.to_thread(term.start)
    except BusyError as exc:
        await _terminal_refuse(websocket, 4429, "terminal_limit", str(exc))
        return
    except (OSError, ValueError):
        logger.exception("terminal: couldn't start one in %s", deployment_id)
        await _terminal_refuse(websocket, 4503, "unavailable", "couldn't start a shell in the pod")
        return
    try:
        await websocket.accept()
        await websocket.send_text(json.dumps({"type": "ready"}))
        await _terminal_session(websocket, term)
    finally:
        await term.close()


async def _terminal_session(websocket: WebSocket, term: Any) -> None:
    pending: deque[bytes] = deque()  # input not yet written to the terminal
    queued = 0  # its bytes, including the chunk being written
    has_input, has_resize = asyncio.Event(), asyncio.Event()
    size: list[Any] = [None, None]
    warned = False  # an input_dropped notice since the input last caught up

    async def output() -> None:
        while chunk := await term.read():
            await websocket.send_bytes(chunk)

    async def feed() -> None:
        """Writes queued input at the speed the pod reads it."""
        nonlocal queued, warned
        while True:
            await has_input.wait()
            while pending:
                chunk = pending[0]
                await term.write(chunk)
                pending.popleft()
                queued -= len(chunk)
            has_input.clear()  # no await since `pending` emptied: nothing slipped in
            warned = False

    async def resizer() -> None:
        while True:
            await has_resize.wait()
            has_resize.clear()
            term.resize(*size)
            await asyncio.sleep(1 / TERMINAL_RESIZES_PER_SECOND)  # later ones in this gap: only the last counts

    async def keystrokes() -> None:
        async def put(data: bytes) -> None:
            nonlocal queued, warned
            if not data:
                return
            if queued + len(data) > TERMINAL_INPUT_BUFFER_BYTES:
                if not warned:
                    warned = True
                    await websocket.send_text(_INPUT_DROPPED)
                return  # the whole message, never part of one: no cut-off command runs
            pending.append(data)
            queued += len(data)
            has_input.set()

        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                await put(msg["bytes"])
                continue
            try:
                ctl = json.loads(msg.get("text") or "")
            except ValueError:
                continue
            if not isinstance(ctl, dict):
                continue
            if ctl.get("type") == "resize":
                size[:] = [ctl.get("cols"), ctl.get("rows")]
                has_resize.set()
            elif ctl.get("type") == "input" and isinstance(ctl.get("data"), str):
                await put(ctl["data"].encode("utf-8", "replace"))  # a lone surrogate isn't an error
            elif ctl.get("type") == "ping":
                await websocket.send_text('{"type": "pong"}')

    out_task, in_task = asyncio.create_task(output()), asyncio.create_task(keystrokes())
    helpers = {asyncio.create_task(feed()), asyncio.create_task(resizer())}
    try:
        done, _ = await asyncio.wait({out_task, in_task, *helpers}, timeout=TERMINAL_MAX_SECONDS,
                                     return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Cancel them all and let them finish (asyncio.wait: a cancelled
        # gather can escape the server's cancel scope as a stray CancelledError).
        everything = {out_task, in_task, *helpers}
        for task in everything:
            task.cancel()
        await asyncio.wait(everything)
    failed = {t: t.exception() for t in (out_task, in_task, *helpers) if not t.cancelled()}  # retrieved: not logged
    if done & helpers:
        return  # writing to or resizing the terminal failed: it is closed below
    if in_task in done:
        return  # the gateway hung up: nobody to tell
    if out_task in done:
        if failed.get(out_task) is not None:
            return  # the gateway's socket broke mid-send
        code = await term.close()  # the shell ended by itself: say how
        message, close_code = {"type": "exit", "code": code}, 1000
    else:
        message = {"type": "error", "code": "terminal_session_limit", "message": "the terminal reached its time limit"}
        close_code = 4410
    with suppress(Exception):
        await websocket.send_text(json.dumps(message))
        await websocket.close(code=close_code)


# --- Inference proxy ---
#
# Every call to a model server runs on a thread of its own pool. The proxy
# used to call urlopen() on the event loop, so one long completion (a large
# max_tokens, not streamed) froze this whole agent for up to 120 s: every
# other request to the machine, other customers' models and the gateway's
# health probes included, stalled or failed, and three failed probes marked
# the models FAILED (2026-11-17).

#: How long a model server may stay silent (not one byte) before a request
#: is given up. Above the gateway's own limit (120 s), so the gateway decides
#: when a caller's request times out; this only ends ones nobody waits for.
INFERENCE_PROXY_TIMEOUT_SECONDS = float(os.getenv("GREENCOMPUTE_INFERENCE_PROXY_TIMEOUT_SECONDS", "600"))
#: Requests in progress to one deployment's model server at once; more get a
#: 503 (model_busy, Retry-After) at once, so one model can't take all the
#: proxy threads below (and with them every other model on the machine).
#: 256 is vLLM's own default batch (max_num_seqs), so nothing a model would
#: run at once is turned away; 0 turns the cap off.
INFERENCE_PER_MODEL_IN_FLIGHT = int(os.getenv("GREENCOMPUTE_INFERENCE_PER_MODEL_IN_FLIGHT", "256"))
_IN_FLIGHT: dict[str, int] = {}
_IN_FLIGHT_LOCK = threading.Lock()
#: Requests to model servers in flight at once, every model on the machine
#: together (a stream holds its thread while it runs); more wait for a free
#: thread, never on the event loop. vLLM itself batches up to 256 per model.
INFERENCE_PROXY_THREADS = int(os.getenv("GREENCOMPUTE_INFERENCE_PROXY_THREADS", "256"))
#: The healthz route answers within this (under the gateway's 2 s probe
#: timeout): a model server that hasn't answered its own health check by
#: then is "busy" (up), not down.
MODEL_HEALTH_TIMEOUT_SECONDS = 1.5
#: How long one health check of a model server may wait for its answer;
#: running out is "busy" too (connected, slow).
MODEL_HEALTH_CHECK_SECONDS = 10.0
#: Busy this long without a break (a model server that accepts connections
#: but never answers) counts as down; 0 never does.
MODEL_BUSY_LIMIT_SECONDS = float(os.getenv("GREENCOMPUTE_MODEL_BUSY_LIMIT_SECONDS", "120"))
#: A busy streak whose last busy answer is older than this has ended (nobody
#: asked in between, or it answered): the next busy one starts a new streak.
MODEL_BUSY_STREAK_GAP_SECONDS = 30.0
#: Reads of a response body, at most this many bytes at a time.
_READ_CHUNK = 64 * 1024

_UPSTREAM_POOL = ThreadPoolExecutor(max_workers=INFERENCE_PROXY_THREADS, thread_name_prefix="inference-proxy")
# Reads of answers already streaming: their own threads, so requests waiting
# on long completions can't stall streams that are under way.
_STREAM_POOL = ThreadPoolExecutor(max_workers=INFERENCE_PROXY_THREADS, thread_name_prefix="inference-stream")
# Health checks: their own threads too, so a busy proxy can't make a healthy
# model look dead.
_HEALTH_POOL = ThreadPoolExecutor(max_workers=32, thread_name_prefix="model-health")


async def _on_proxy_thread(fn: Any, *args: Any, pool: ThreadPoolExecutor = _UPSTREAM_POOL) -> Any:
    return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)


class _ModelRequest:
    """One POST to a model server, made on a proxy thread and abortable from
    the event loop: shutting the socket down wakes the thread blocked on it,
    and tells vLLM the caller left, so it stops generating for nobody."""

    def __init__(self, url: str, body: bytes, timeout: float) -> None:
        parts = urlsplit(url)
        self._https = parts.scheme == "https"
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port
        self._path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        self._body = body
        self._timeout = timeout
        self._sock: socket.socket | None = None
        self._aborted = False

    def open(self) -> http.client.HTTPResponse:
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        conn = cls(self._host, self._port, timeout=self._timeout)
        try:
            conn.connect()
            self._sock = conn.sock
            if self._aborted:
                raise ConnectionAbortedError("the caller went away")
            conn.request("POST", self._path, body=self._body,
                         headers={"content-type": "application/json", "connection": "close"})
            return conn.getresponse()
        except BaseException:
            conn.close()  # never leave the socket open behind a failed request
            raise

    @property
    def aborted(self) -> bool:
        return self._aborted

    def abort(self) -> None:
        self._aborted = True
        sock = self._sock
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)


async def _abort_when_caller_leaves(req: Request, upstream: _ModelRequest) -> None:
    """While the model works on a request whose answer isn't streamed yet:
    if the caller hangs up (the gateway timed out, or its client left), stop
    the model's work on it."""
    while True:
        message = await req.receive()
        if message.get("type") == "http.disconnect":
            upstream.abort()
            return


def _read_all(resp: http.client.HTTPResponse) -> bytes:
    try:
        return resp.read()
    finally:
        resp.close()


def _node_error(status: int, reason: str, message: str, headers: dict | None = None) -> JSONResponse:
    """An error this agent answers for the model server (it couldn't be
    reached, went silent, or has as many requests as it takes).
    `X-GC-Node-Error` tells the gateway it wasn't the model server's own
    answer."""
    return JSONResponse({"detail": message, "reason": reason}, status_code=status,
                        headers={"X-GC-Node-Error": reason, **(headers or {})})


class _InFlight:
    """One request in progress to a deployment's model server; release() is
    idempotent."""

    def __init__(self, deployment_id: str) -> None:
        self.deployment_id = deployment_id
        self._released = False

    def release(self) -> None:
        with _IN_FLIGHT_LOCK:
            if self._released:
                return
            self._released = True
            left = _IN_FLIGHT.get(self.deployment_id, 1) - 1
            if left > 0:
                _IN_FLIGHT[self.deployment_id] = left
            else:
                _IN_FLIGHT.pop(self.deployment_id, None)


def _claim_in_flight(deployment_id: str) -> _InFlight | None:
    """A place for one more request to this deployment, or None when it has
    INFERENCE_PER_MODEL_IN_FLIGHT already: one model can't take every proxy
    thread on the machine (and so every other model's requests)."""
    with _IN_FLIGHT_LOCK:
        held = _IN_FLIGHT.get(deployment_id, 0)
        if INFERENCE_PER_MODEL_IN_FLIGHT > 0 and held >= INFERENCE_PER_MODEL_IN_FLIGHT:
            return None
        _IN_FLIGHT[deployment_id] = held + 1
    return _InFlight(deployment_id)


async def _relay(resp: http.client.HTTPResponse, upstream: _ModelRequest, slot: _InFlight | None = None):
    """A streamed answer, passed on as it arrives. Each read waits on a proxy
    thread; when the caller hangs up, Starlette cancels this, and the
    `finally` stops the model's work on it. If the model server drops the
    stream partway, the error is raised, so the caller's connection breaks
    too: ending it cleanly made a crashed model look like a finished answer."""
    try:
        while True:
            try:
                chunk = await _on_proxy_thread(resp.read1, _READ_CHUNK, pool=_STREAM_POOL)
            except (OSError, http.client.HTTPException, ValueError):
                if upstream.aborted:
                    break  # we hung up on it ourselves
                logger.warning("model server dropped a stream partway")
                raise
            if not chunk:
                break
            yield chunk
    finally:
        upstream.abort()
        resp.close()
        if slot is not None:
            slot.release()


@router.post("/inference/{deployment_id}/v1/chat/completions")
async def inference_proxy(
    deployment_id: str,
    req: Request,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> Response:
    """Proxy /v1/chat/completions to the runtime's vLLM container.

    Requires the same `X-Agent-Auth` header all other node-agent routes
    expect. Without this check, anyone reachable on port 8007 (especially
    over a public IP) could bypass the gateway's balance / rate-limit
    enforcement and invoke models directly via the deployment_id.

    The model server's own answer comes back as it sent it: its 4xx (a bad
    request: empty `messages`, too many tokens, tools it wasn't started for)
    with its status and JSON body, so the gateway hands the caller the reason
    instead of counting it against the model; its 5xx as a 502 with its
    body. When it can't be reached, or goes silent, this agent says so itself
    (502 / 504 with `X-GC-Node-Error`).
    """
    validate_auth(x_agent_auth, _cfg(), sensitive=False)
    runtime = await asyncio.to_thread(_svc().repository.get_runtime, deployment_id)
    if runtime is None or runtime.status != "ready" or not runtime.runtime_url:
        raise HTTPException(status_code=404, detail="inference runtime not found or not ready")
    slot = _claim_in_flight(deployment_id)
    if slot is None:
        return _node_error(503, "model_busy",
                           f"this model has {INFERENCE_PER_MODEL_IN_FLIGHT} requests in progress, the most at once",
                           {"Retry-After": "2"})
    handed_off = False
    try:
        response = await _proxy(req, runtime, slot)
        handed_off = isinstance(response, StreamingResponse)
        return response
    finally:
        if not handed_off:
            slot.release()


async def _proxy(req: Request, runtime: Any, slot: _InFlight) -> Response:
    body = await req.body()
    upstream = _ModelRequest(f"{runtime.runtime_url}/v1/chat/completions", body, INFERENCE_PROXY_TIMEOUT_SECONDS)
    watcher = asyncio.create_task(_abort_when_caller_leaves(req, upstream))
    try:
        try:
            resp = await _on_proxy_thread(upstream.open)
        except TimeoutError:
            return _node_error(504, "model_timeout",
                               f"the model server sent nothing for {INFERENCE_PROXY_TIMEOUT_SECONDS:.0f} s")
        except (OSError, http.client.HTTPException) as exc:
            return _node_error(502, "model_unreachable", f"couldn't reach the model server: {exc}")
        content_type = resp.getheader("content-type") or "application/json"
        streamed = resp.status < 400 and "text/event-stream" in content_type
        if not streamed:
            try:
                payload = await _on_proxy_thread(_read_all, resp)
            except TimeoutError:
                return _node_error(504, "model_timeout",
                                   f"the model server sent nothing for {INFERENCE_PROXY_TIMEOUT_SECONDS:.0f} s")
            except (OSError, http.client.HTTPException) as exc:
                return _node_error(502, "model_unreachable", f"the model server dropped the connection: {exc}")
            if resp.status >= 400:
                return Response(payload, status_code=resp.status if resp.status < 500 else 502,
                                media_type=content_type, headers={"X-Upstream-Status": str(resp.status)})
            return Response(payload, status_code=resp.status, media_type=content_type)
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await watcher
    relay = _relay(resp, upstream, slot)
    # Freed when the stream ends, or if it is dropped without being read.
    weakref.finalize(relay, slot.release)
    return _ClosingStreamingResponse(relay, status_code=resp.status, media_type=content_type)


class _ClosingStreamingResponse(StreamingResponse):
    """Always closes its body when done, a caller hanging up included:
    Starlette leaves an unfinished one to the garbage collector, and one in a
    reference cycle would keep the model server working (and the in-flight
    place taken) for nobody."""

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                import anyio

                with anyio.CancelScope(shield=True), suppress(Exception):
                    await aclose()


@router.get("/agent/v1/deployments/{deployment_id}/ssh")
def get_ssh_access(
    deployment_id: str,
    include_private_key: bool = False,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    access = _svc().get_ssh_access(deployment_id, include_private_key=include_private_key)
    if access is None:
        raise HTTPException(status_code=404, detail="SSH access not available for this deployment")
    return access.model_dump(mode="json")


@router.delete("/agent/v1/deployments/{deployment_id}/terminate")
def terminate_deployment(
    deployment_id: str,
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    return _svc().terminate_deployment(deployment_id)


@router.get("/agent/v1/gpu-status")
def gpu_status(
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    return _svc().gpu_allocator.status()


@router.get("/agent/v1/fleet")
def fleet_status(
    x_agent_auth: str | None = Header(default=None, alias="X-Agent-Auth"),
) -> dict:
    validate_auth(x_agent_auth, _cfg(), sensitive=True)
    return _svc().fleet_status()
