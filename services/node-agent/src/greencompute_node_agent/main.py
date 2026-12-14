"""FastAPI application entry point for the unified greencompute node agent."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException, Request, status

from greencompute_protocol import Heartbeat, MinerRegistration, WorkloadKind

from greencompute_node_agent.application.services import NodeAgentService
from greencompute_node_agent.config import load_settings
from greencompute_node_agent.transport.call_pass import CallPassMiddleware, apply_settings_file, local_caller
from greencompute_node_agent.transport.routes import router, set_service

logger = logging.getLogger(__name__)

apply_settings_file()
settings = load_settings()
service = NodeAgentService(settings)


def _warn_unreachable_ssh_host() -> None:
    """A pod's SSH endpoint is built as ssh://root@{ssh_host}:{port}. If ssh_host
    is a loopback/bind-all/empty address, pods come up `ready` but hand the user
    an UNREACHABLE endpoint (and /ssh returns a key that can never connect).
    Warn loudly at startup so a misconfigured box is caught before it serves pods."""
    if "pod" not in [k.strip().lower() for k in settings.supported_workload_kinds]:
        return
    host = (settings.ssh_host or "").strip()
    if host in ("", "127.0.0.1", "0.0.0.0", "localhost", "::1"):
        logger.warning(
            "GREENCOMPUTE_SSH_HOST=%r is not a routable address — pod SSH endpoints "
            "(ssh://root@%s:PORT) will be UNREACHABLE to clients. Set it to this "
            "node's public IP/hostname.",
            host or "<unset>",
            host or "<unset>",
        )


_warn_unreachable_ssh_host()

if settings.node_id == "node-01":
    logger.warning(
        "GREENCOMPUTE_MINER_NODE_ID is the compose default node-01; machines "
        "sharing a node_id overwrite each other's capacity"
    )

_worker_state: dict[str, object | None] = {
    "running": False,
    "last_iteration": None,
    "bootstrapped": False,
    "last_recovery_at": None,
    "resumed_runtimes": 0,
    "terminated_stale_runtimes": 0,
}


def _supported_kinds() -> list[WorkloadKind]:
    """Settings kinds → WorkloadKind list, dropping (and logging) unknown
    tokens instead of failing registration over an env typo. Empty result
    falls back to the protocol default rather than registering with []."""
    kinds: list[WorkloadKind] = []
    for raw in settings.supported_workload_kinds:
        token = raw.strip().lower()
        if not token:
            continue
        try:
            kinds.append(WorkloadKind(token))
        except ValueError:
            logger.warning("ignoring unknown workload kind %r in GREENCOMPUTE_SUPPORTED_WORKLOAD_KINDS", raw)
    return kinds or [WorkloadKind.INFERENCE]


def _bootstrap() -> None:
    # supported_workload_kinds was previously never sent, so every miner row
    # held the protocol default ["inference"] regardless of what the box
    # actually serves — keep the persisted record truthful.
    registration = MinerRegistration(
        hotkey=settings.miner_hotkey,
        payout_address=settings.miner_payout_address,
        auth_secret=settings.miner_auth_secret,
        api_base_url=settings.miner_api_base_url,
        validator_url=settings.miner_validator_url,
        supported_workload_kinds=_supported_kinds(),
    )
    service.onboard(registration)
    service.publish_heartbeat(Heartbeat(hotkey=settings.miner_hotkey, healthy=True))
    capacity = service.build_capacity_update()
    service.publish_capacity(capacity)
    recovery = service.recover_runtime_state(settings.miner_hotkey)
    _worker_state["last_recovery_at"] = recovery["last_recovery_at"]
    _worker_state["resumed_runtimes"] = recovery["resumed_runtimes"]
    _worker_state["terminated_stale_runtimes"] = recovery["terminated_stale_runtimes"]
    _worker_state["bootstrapped"] = True


def _heartbeat_tick() -> None:
    """Send heartbeat + capacity update. Must stay fast — no heavy I/O."""
    service.publish_heartbeat(Heartbeat(hotkey=settings.miner_hotkey, healthy=True))
    capacity = service.build_capacity_update()
    service.publish_capacity(capacity)


def _reconcile_tick() -> None:
    """Reconcile workloads — may take minutes (docker pull, health checks)."""
    service.reconcile_once(settings.miner_hotkey)
    _worker_state["last_iteration"] = datetime.now(UTC).isoformat()


async def _heartbeat_loop() -> None:
    """Dedicated heartbeat loop — keeps the miner alive regardless of reconciliation."""
    loop = asyncio.get_running_loop()
    while True:
        try:
            if settings.bootstrap_miner and _worker_state["bootstrapped"]:
                await loop.run_in_executor(None, _heartbeat_tick)
        except Exception:
            logger.exception("heartbeat loop error")
        await asyncio.sleep(settings.worker_poll_interval_seconds)


async def _worker_loop() -> None:
    _worker_state["running"] = True
    loop = asyncio.get_running_loop()
    while True:
        try:
            if settings.bootstrap_miner and not _worker_state["bootstrapped"]:
                await loop.run_in_executor(None, _bootstrap)
            if settings.bootstrap_miner:
                await loop.run_in_executor(None, _reconcile_tick)
        except Exception:
            logger.exception("worker loop error")
        await asyncio.sleep(settings.worker_poll_interval_seconds)


@asynccontextmanager
async def lifespan(_: FastAPI):
    set_service(service, settings)
    tasks: list[asyncio.Task] = []
    if settings.enable_background_workers:
        tasks.append(asyncio.create_task(_worker_loop()))
        tasks.append(asyncio.create_task(_heartbeat_loop()))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(
    title="GreenCompute Node Agent",
    version="0.1.0",
    description="Unified GPU node agent — inference, pod, and VM workloads.",
    lifespan=lifespan,
    # The agent serves its own machine and the gateway, not browsers.
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.include_router(router)
app.add_middleware(CallPassMiddleware)


@app.get("/healthz")
def healthcheck() -> dict:
    return {
        "status": "ok",
        "service": settings.service_name,
        "workers_enabled": settings.enable_background_workers,
    }


@app.get("/livez")
def liveness() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readiness(request: Request) -> dict:
    payload: dict = {
        "status": "ok",
        "service": settings.service_name,
        "bootstrapped": bool(_worker_state["bootstrapped"]) if settings.bootstrap_miner else True,
    }
    # Worker and workload detail is for the machine itself; other callers get
    # the status alone.
    if settings.enable_background_workers and local_caller(request):
        payload["workers_enabled"] = True
        payload["worker_running"] = bool(_worker_state["running"])
        payload["worker_last_iteration"] = _worker_state["last_iteration"]
        summary = service.runtime_summary()
        payload["runtime_count"] = summary["total"]
        payload["runtime_status_breakdown"] = summary["by_status"]
        payload["runtime_kind_breakdown"] = summary["by_kind"]
        payload["failed_runtime_count"] = summary["failed"]
        payload["last_recovery_at"] = _worker_state["last_recovery_at"]
        payload["resumed_runtimes"] = _worker_state["resumed_runtimes"]
        payload["terminated_stale_runtimes"] = _worker_state["terminated_stale_runtimes"]
    return payload
