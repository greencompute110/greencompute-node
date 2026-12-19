"""UnifiedNodeAgentService — single service handling inference, pod, and VM workloads."""

from __future__ import annotations

import http.client
import json
import logging
import threading
from urllib.error import URLError
from datetime import UTC, datetime, timedelta
from typing import Any

from greencompute_protocol import (
    CapacityUpdate,
    ControlPlaneHTTPClient,
    ControlPlaneHTTPError,
    DeploymentState,
    DeploymentStatusUpdate,
    Heartbeat,
    LeaseAssignment,
    MinerRegistration,
    NodeCapability,
    SSHAccessRecord,
    UnifiedRuntimeRecord,
    VolumeRecord,
    WorkloadKind,
    WorkloadSpec,
)

from greencompute_node_agent.config import Settings
from greencompute_node_agent.domain.inference import (
    ArtifactBundle,
    DockerInferenceBackend,
    InferenceRuntimeError,
    LocalArtifactInferenceBackend,
    ProcessInferenceBackend,
    StagedArtifactStore,
    resolve_tensor_parallel_size,
)
from greencompute_node_agent.domain.multinode_launch import is_worker_runtime
from greencompute_node_agent.domain.gpu_allocator import GpuAllocationError, GpuAllocator
from greencompute_node_agent.domain.disk import detect_disk_mode
from greencompute_node_agent.domain.pod import PodError, ProcessPodBackend, StubPodBackend
from greencompute_node_agent.domain.ssh import SSHError, build_ssh_access, choose_free_port, is_port_free, pod_ssh_keys, pod_start_env
from greencompute_node_agent.domain.vm import FirecrackerVMBackend, StubVMBackend
from greencompute_node_agent.domain.volume import LocalVolumeManager, VolumeError
from greencompute_node_agent.infrastructure.repository import NodeAgentRepository

logger = logging.getLogger(__name__)


class ControlPlaneUnavailable(ControlPlaneHTTPError):
    """The control plane couldn't be reached or gave an answer that doesn't
    parse: no connection, a timeout, a reply cut short or not JSON, a
    payload this node's protocol can't read. Raised only by the node's
    control-plane client (so a timeout elsewhere on the node, a registry
    pull or docker, is never mistaken for it). A 503 ControlPlaneHTTPError,
    so every existing "keep going" handler for those catches it too."""

    def __init__(self, detail: str) -> None:
        super().__init__(503, detail)


class _NodeControlPlaneClient(ControlPlaneHTTPClient):
    """The protocol client, with transport failures and unreadable answers
    as ControlPlaneUnavailable (an HTTP error status stays ControlPlaneHTTPError)."""

    def _request(self, method: str, path: str, body: bytes | None = None) -> Any:
        try:
            return super()._request(method, path, body)
        except ControlPlaneHTTPError:
            raise
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:  # URLError, timeouts, SSL…
            raise ControlPlaneUnavailable(f"{method} {path}: {exc}") from exc

    def _parsed(self, call, *args):
        try:
            return call(*args)
        except ControlPlaneHTTPError:
            raise
        except ValueError as exc:  # pydantic ValidationError: protocol skew, not a verdict on the deployment
            raise ControlPlaneUnavailable(f"unreadable answer: {exc}") from exc

    def list_leases(self, hotkey: str):
        return self._parsed(super().list_leases, hotkey)

    def get_workload(self, workload_id: str):
        return self._parsed(super().get_workload, workload_id)

    def get_deployment(self, deployment_id: str):
        return self._parsed(super().get_deployment, deployment_id)


def _control_plane_unavailable(exc: BaseException) -> bool:
    """Whether `exc` means the control plane couldn't answer for now (not
    reachable, or a 5xx or 429). Such an error says nothing about the
    deployment and must never become a verdict on it (FAILED, orphaned)."""
    return isinstance(exc, ControlPlaneHTTPError) and (exc.status >= 500 or exc.status == 429)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class NodeAgentService:
    """Unified node agent service — dispatches workloads by kind."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.repository = NodeAgentRepository(state_path=settings.runtime_state_path)
        self.control_plane = _NodeControlPlaneClient(
            base_url=settings.control_plane_url,
            hotkey=settings.miner_hotkey,
            auth_secret=settings.miner_auth_secret,
            coldkey_name=settings.coldkey_name,
            hotkey_name=settings.hotkey_name,
            auth_mode=settings.auth_mode,
        )

        # Disk enforcement — auto-detect the strongest mode this host supports.
        # Operator can override via GREENCOMPUTE_DISK_ENFORCEMENT_MODE env var.
        self.disk_mode = detect_disk_mode(settings.disk_enforcement_mode)
        if self.disk_mode.value == "none":
            logger.warning(
                "disk quotas disabled — pod /workspace is unbounded; "
                "run node-agent as root or set up sudoers/XFS-pquota to enforce"
            )
        else:
            logger.info("disk enforcement mode: %s", self.disk_mode.value)

        # Pod backend
        if settings.pod_backend == "process":
            self.pod_backend: ProcessPodBackend | StubPodBackend = ProcessPodBackend(disk_mode=self.disk_mode)
        elif settings.pod_backend == "stub":
            logger.warning("GREENCOMPUTE_POD_BACKEND=stub: pods are recorded, not started (development only)")
            self.pod_backend = StubPodBackend()
        else:
            raise ValueError(f"unknown GREENCOMPUTE_POD_BACKEND {settings.pod_backend!r} (process | stub)")
        self.volume_manager = LocalVolumeManager(settings.volume_base_dir, disk_mode=self.disk_mode)

        # Inference backend
        fallback = LocalArtifactInferenceBackend()
        if settings.inference_backend == "docker":
            self.inference_backend: DockerInferenceBackend | ProcessInferenceBackend | LocalArtifactInferenceBackend = DockerInferenceBackend()
        elif settings.inference_backend == "process":
            self.inference_backend = ProcessInferenceBackend(
                fallback_backend=fallback if settings.allow_runtime_fallback else None,
            )
        else:
            self.inference_backend = fallback
        self.artifact_store = StagedArtifactStore(settings.artifact_cache_dir)

        # VM backend
        if settings.vm_backend == "firecracker":
            self.vm_backend: StubVMBackend | FirecrackerVMBackend = FirecrackerVMBackend()
        else:
            self.vm_backend = StubVMBackend()

        # GPU device allocator
        self.gpu_allocator = GpuAllocator(settings.gpu_count)

        # Serializes the compound reconcile/recover flow. The per-operation
        # locks on GpuAllocator/NodeAgentRepository only guard single calls;
        # the snapshot→allocate→docker-run→upsert sequence must be atomic as a
        # whole, or the worker loop and the manual /reconcile + /recovery routes
        # (all run in the threadpool) can both observe a lease as unstarted and
        # each allocate GPUs for it — leaking allocations and orphaning a
        # container on the docker-name collision.
        self._reconcile_lock = threading.Lock()

        # Rebuild allocator state from persisted runtimes — prevents double-
        # allocation across node-agent restarts. Running containers from
        # before the restart still hold their GPUs via --gpus; the allocator
        # must know about them so it doesn't hand the same cards to a new
        # workload.
        self._rehydrate_gpu_allocator()

        # Track volume records for cleanup
        self._volume_records: dict[str, VolumeRecord] = {}

    def _rehydrate_gpu_allocator(self) -> None:
        active_states = {"accepted", "preparing", "starting", "ready"}
        for rt in self.repository.snapshot_runtimes():
            if rt.status not in active_states:
                continue
            devices = rt.metadata.get("gpu_devices") or []
            if not devices:
                continue
            try:
                # Force allocator to treat these devices as taken by this
                # deployment. We bypass the normal allocate() path because
                # we already know which specific devices were assigned.
                self.gpu_allocator.rehydrate(rt.deployment_id, {int(d) for d in devices})
                logger.info(
                    "rehydrated GPU allocation: %s → %s",
                    rt.deployment_id, sorted(devices),
                )
            except (TypeError, ValueError):
                logger.warning(
                    "could not rehydrate GPUs for %s (bad metadata: %r)",
                    rt.deployment_id, devices,
                )

    # --- Agent lifecycle ---

    def onboard(self, registration: MinerRegistration) -> MinerRegistration:
        logger.info("registering miner %s with control-plane at %s", registration.hotkey, self.settings.control_plane_url)
        return self.control_plane.register_miner(registration)

    def publish_heartbeat(self, heartbeat: Heartbeat) -> Heartbeat:
        return self.control_plane.record_heartbeat(heartbeat)

    def publish_capacity(self, update: CapacityUpdate) -> CapacityUpdate:
        return self.control_plane.update_capacity(update)

    def _foreign_busy_devices(self) -> set[int]:
        """GPU device indices physically in use by a NON-GreenCompute process
        (another process on the machine): busy per nvidia-smi but NOT in our own
        allocation set. Best-effort — an empty set (probe unavailable) preserves
        the legacy behavior. We must neither advertise nor allocate these."""
        try:
            from greencompute_node_agent.domain.gpu_probe import busy_gpu_devices
            return busy_gpu_devices() - self.gpu_allocator.allocated_devices()
        except Exception:
            logger.debug("foreign-GPU probe failed; assuming none", exc_info=True)
            return set()

    def build_capacity_update(self) -> CapacityUpdate:
        """What this machine reports. gpu_model, gpu_count and vram_gb_per_gpu
        are the operator's settings (GREENCOMPUTE_GPU_MODEL / GPU_COUNT /
        VRAM_GB_PER_GPU), not read from the hardware. nvidia-smi is used only
        to leave out GPUs busy with processes this agent did not start (see
        gpu_probe), so available_gpus never counts a card that cannot be handed
        over. The update is signed by the miner hotkey when
        GREENCOMPUTE_AUTH_MODE=hotkey. The control plane stores it as the
        machine's inventory, and the validator reads gpu_count from it as
        on-demand evidence (greencompute-api capacity_evidence.listed_machines).
        What checks it: the validator's nonce canary probes on models the
        machine serves."""
        s = self.settings
        # Derive available GPUs from the allocator's whole-device truth, NOT from
        # the overloaded gpu_fraction field (which the node-agent populates with a
        # whole device COUNT, not a 0..1 share — see _start_*_runtime). The
        # allocator and metadata["gpu_devices"] both count whole devices, so this
        # matches gpu_allocator.free_count exactly and is robust regardless of
        # what gpu_fraction holds.
        reserved_gpus = 0
        for rt in self.repository.snapshot_runtimes():
            if rt.status in ("accepted", "preparing", "starting", "ready"):
                devices = rt.metadata.get("gpu_devices") or []
                reserved_gpus += len(devices) or int(rt.metadata.get("gpu_count", 1) or 1)
        # Exclude GPUs a process outside Green Compute is using (nvidia-smi shows
        # VRAM in use on a card the allocator has not assigned). Those cards
        # are subtracted from the advertised count so the scheduler does not
        # place work on them. Best-effort: if nvidia-smi can't be read,
        # nothing is subtracted.
        foreign = self._foreign_busy_devices()
        if foreign:
            logger.warning(
                "%d GPU(s) %s on %s are in use by non-GreenCompute processes — "
                "excluding from advertised capacity",
                len(foreign), sorted(foreign), s.node_id,
            )
        available_gpus = max(0, s.gpu_count - reserved_gpus - len(foreign))

        # The scheduler's workload_kinds filter reads this label (exact
        # comma-separated tokens; absent = node accepts everything). Without
        # it a pod/vm rental could be placed on an inference-only node.
        kinds = ",".join(
            k.strip().lower() for k in s.supported_workload_kinds if k.strip()
        )
        # Operator-supplied labels (cluster_ip / interconnect_domain /
        # interconnect_gbps drive distributed-inference placement) merge with the
        # built-in workload_kinds label.
        labels: dict[str, str] = dict(s.node_labels)
        if kinds:
            labels["workload_kinds"] = kinds
        node = NodeCapability(
            hotkey=s.miner_hotkey,
            node_id=s.node_id,
            # This box's own agent API: boxes share a hotkey, so the gateway
            # finds stats, logs and commands here by node, not by hotkey.
            api_base_url=s.miner_api_base_url,
            gpu_model=s.gpu_model,
            gpu_count=s.gpu_count,
            available_gpus=available_gpus,
            vram_gb_per_gpu=s.vram_gb_per_gpu,
            cpu_cores=s.cpu_cores,
            memory_gb=s.memory_gb,
            performance_score=s.performance_score,
            security_tier=s.security_tier,
            labels=labels,
        )
        return CapacityUpdate(hotkey=s.miner_hotkey, nodes=[node])

    # --- Lease sync & reconciliation ---

    def sync_leases(self, hotkey: str) -> list[LeaseAssignment] | None:
        """This node's leases, or None when the control plane didn't give a
        list. None is never "no leases": if an error came back as [], the
        orphan clean-up would remove every pod and model on the machine as
        if its lease had ended. Without a list, nothing is judged an orphan."""
        try:
            return self.control_plane.list_leases(hotkey)
        except Exception as exc:  # noqa: BLE001 - HTTP, transport or a malformed answer: no list
            logger.warning("failed to sync leases for %s: %s", hotkey, exc)
            return None

    def reconcile_once(self, hotkey: str) -> None:
        """Serialize the reconcile flow against the worker loop and the manual
        /reconcile + /recovery routes. If a pass is already running we skip
        rather than race into a double GPU allocation; the next tick (or a
        retry of the manual trigger) picks it up."""
        if not self._reconcile_lock.acquire(blocking=False):
            logger.info("reconcile already in progress — skipping this trigger")
            return
        try:
            self._reconcile_once_locked(hotkey)
        finally:
            self._reconcile_lock.release()

    def _reconcile_once_locked(self, hotkey: str) -> None:
        """Main reconciliation loop: sync leases, dispatch workloads, cleanup orphans."""
        all_leases = self.sync_leases(hotkey)
        if all_leases is None:
            # Without a lease list nothing can be judged an orphan: keep
            # everything as it is and try again next tick.
            logger.warning("no lease list from the control plane: skipping this reconcile pass")
            return
        # Multi-box-per-hotkey: the control-plane returns EVERY lease for the
        # hotkey, but each lease is placed on a specific node_id. Without this
        # filter, every box sharing the hotkey would run every deployment —
        # duplicating work and leaking GPU capacity across the fleet. Only act
        # on leases assigned to THIS box's node_id. A lease with no node_id is
        # treated as ours (single-box / legacy back-compat) but logged so the
        # gap is visible.
        my_node = self.settings.node_id
        leases = []
        for lease in all_leases:
            lease_node = getattr(lease, "node_id", None)
            if lease_node and lease_node != my_node:
                continue
            if not lease_node:
                logger.warning(
                    "lease %s has no node_id — running on %s by back-compat; "
                    "control-plane should pin it to a node",
                    lease.deployment_id, my_node,
                )
            leases.append(lease)
        active_deployment_ids = {lease.deployment_id for lease in leases}
        # Every lease for this hotkey across the WHOLE fleet, regardless of
        # node_id. Used by orphan-cleanup to tell "this deployment's lease is
        # gone everywhere" (safe to report TERMINATED) apart from "this is a
        # duplicate we ran for another box — its lease is alive on that box"
        # (tear down locally, but DON'T report or we'd kill the real pod).
        fleet_deployment_ids = {lease.deployment_id for lease in all_leases}
        self._resend_pending_reports(leases, fleet_deployment_ids)

        # Pods whose container is up but whose SSH server isn't confirmed yet:
        # one look each per tick, never a blocking wait, which stalled every
        # other lease on this node for as long as apt-get took.
        for deployment_id, runtime in self.repository.snapshot_runtime_items():
            if (
                deployment_id in active_deployment_ids
                and runtime.status == "starting"
                and runtime.current_stage == self.AWAIT_SSH
            ):
                try:
                    self._check_pod_ssh(runtime)
                except Exception:
                    logger.exception("SSH check failed for pod %s", deployment_id)

        # Start new workloads from leases
        for lease in leases:
            existing = self.repository.get_runtime(lease.deployment_id)

            # --- Pod-safe SUSPEND/RESUME ---
            # SAFETY (load-bearing): we only EVER suspend a runtime when the
            # control-plane has EXPLICITLY marked this lease status='suspended'.
            # Any other status, a missing/unknown status, or (handled in
            # sync_leases) a control-plane that is unreachable => the lease does
            # not reach this branch and the runtime KEEPS RUNNING by default.
            # This is what guarantees the live tenant pods (lease.status='active')
            # are never stopped by deploying this change.
            lease_status = (getattr(lease, "status", None) or "").lower()
            if lease_status == "suspended":
                # Control-plane has explicitly suspended this lease. Stop the
                # runtime in place (docker stop, NOT rm) and free its GPUs.
                if existing is not None and existing.status in ("ready", "starting"):
                    self._suspend_runtime(existing)
                # If no live runtime exists (already suspended, or never started),
                # there is nothing to do — never dispatch a fresh runtime for a
                # suspended lease.
                continue
            if existing is not None and existing.status == "suspended":
                # Lease is NOT suspended (handled above) but the local runtime is
                # — the control-plane has resumed it (status back to active).
                # Restart the SAME container and re-acquire its GPU allocation.
                self._resume_runtime(existing)
                continue

            if existing is not None:
                if existing.status == "starting" and existing.current_stage == self.AWAIT_SSH:
                    continue  # container up; SSH is being confirmed each tick (above)
                # If the runtime was saved but never reached ready/failed, retry it
                if existing.status in ("accepted", "starting"):
                    # Tear down locally FIRST (release GPUs + stop any launched
                    # container) before remove+re-dispatch — otherwise the old
                    # allocation/container leaks. Use
                    # report=False: the lease is still active and we're about to
                    # re-create the runtime, so a TERMINATED report would race the
                    # fresh record. A READY runtime never reaches this branch (it
                    # hits the else: continue below), so healthy pods are untouched.
                    logger.info(
                        "retrying stuck runtime %s (status=%s) — local teardown then re-dispatch",
                        lease.deployment_id, existing.status,
                    )
                    self._terminate_runtime(existing, reason="stuck_retry", report=False)
                    self.repository.remove_runtime(lease.deployment_id)
                elif self._placed_here_again(existing, lease_status):
                    logger.info("deployment %s is placed on this machine again — starting it", lease.deployment_id)
                    self.repository.remove_runtime(lease.deployment_id)
                else:
                    self._answer_waiting_lease(existing, lease_status)
                    continue  # Already completed (ready/failed/terminated)
            try:
                self._reconcile_workload(lease)
            except Exception as exc:
                if _control_plane_unavailable(exc):
                    # The control plane failed to answer, not the deployment:
                    # FAILED is final there, so never report it for this.
                    # The next tick tries again.
                    logger.warning("lease %s: control plane unavailable (%s); retrying next tick",
                                   lease.deployment_id, exc)
                    continue
                logger.exception("failed to reconcile lease %s", lease.deployment_id)
                # Report failure to control plane so deployment doesn't stay SCHEDULED forever
                failed = DeploymentStatusUpdate(
                    deployment_id=lease.deployment_id,
                    state=DeploymentState.FAILED,
                    error="node-agent reconciliation failed (check node-agent logs)",
                )
                runtime = self.repository.get_runtime(lease.deployment_id)
                if runtime is not None:
                    runtime = runtime.model_copy(update={"status": "failed", "updated_at": _utcnow()})
                    self.repository.upsert_runtime(runtime)
                    self._send_status(runtime, failed)
                else:
                    try:
                        self.control_plane.update_deployment_status(failed)
                    except Exception:
                        logger.exception("failed to report reconciliation failure for %s", lease.deployment_id)

        # Clean up runtimes that are no longer ours to run.
        for deployment_id, runtime in self.repository.snapshot_runtime_items():
            if deployment_id in active_deployment_ids:
                continue
            if runtime.status == "terminated":
                continue
            if runtime.status == "suspended":
                # Pod-safe SUSPEND: a suspended runtime is an
                # INTENTIONALLY stopped-but-preserved container. Lease ABSENCE
                # alone must NEVER destroy it: it goes only once the control
                # plane says the deployment ended (the credit-exhaustion
                # reaper, an operator, a delete). An unreachable control plane
                # keeps it on disk for a later `docker start` resume.
                if self._deployment_gone(runtime):
                    logger.info("reaping suspended runtime %s — the deployment has ended", deployment_id)
                    self._terminate_runtime(runtime, reason="lease_terminated", report=False)
                    self.repository.remove_runtime(deployment_id)
                continue
            if deployment_id in fleet_deployment_ids:
                # Lease still exists, just pinned to ANOTHER node_id. This box
                # ran it as a duplicate (pre-filter back-compat). Reclaim our
                # local GPUs/container but do NOT report TERMINATED — the
                # deployment is alive and healthy on its real node, and a
                # spurious report would mark it dead and tear down the tenant's
                # actual pod on the other box.
                logger.info(
                    "shedding duplicate runtime %s (lease pinned to another node) "
                    "— local teardown only, not reporting",
                    deployment_id,
                )
                self._terminate_runtime(runtime, reason="foreign_node_duplicate", report=False)
            else:
                # The lease is missing fleet-wide. Like a suspended runtime,
                # a running one is destroyed only once the control plane says
                # the deployment ended or isn't this machine's any more: a
                # lease list that is empty or partial for any other reason must
                # never wipe customers' pods (a pod the control plane still
                # runs, and bills, stays). Nothing is reported: the control
                # plane already knows, and a TERMINATED could race a new
                # placement of the same deployment.
                if not self._deployment_gone(runtime):
                    continue
                logger.info("terminating orphaned runtime %s (status=%s)", deployment_id, runtime.status)
                self._terminate_runtime(runtime, reason="lease_expired", report=False)

    #: Lease states in which the control plane is waiting for this machine to
    #: start the deployment.
    _LEASE_WAITING = frozenset({"assigned", "activating"})
    #: How long a running runtime's lease may keep waiting before READY goes again.
    _READY_AGAIN_EVERY = timedelta(seconds=60)

    def _placed_here_again(self, runtime: UnifiedRuntimeRecord, lease_status: str) -> bool:
        """True when the lease waits for a start and this machine took the
        runtime down as no longer its own (nothing was reported then): the
        control plane has since placed the deployment here again, and without
        a fresh start it would wait until the lease ran out. A runtime that
        was ended and reported (a stop the user asked for) never restarts."""
        return (
            runtime.status == "terminated"
            and lease_status in self._LEASE_WAITING
            and bool(runtime.metadata.get("local_teardown"))
        )

    def _answer_waiting_lease(self, runtime: UnifiedRuntimeRecord, lease_status: str, *,
                              now: datetime | None = None) -> None:
        """A runtime that is running while its lease still waits for a start:
        the control plane placed the deployment here again while it was
        running, or never took the first report. READY is sent again once the
        lease has waited _READY_AGAIN_EVERY, then at that pace. The first
        sighting only starts the clock, so a report sent a moment ago is not
        repeated."""
        since = runtime.metadata.get("lease_waiting_since")
        if runtime.status != "ready" or lease_status not in self._LEASE_WAITING:
            if since:
                self.repository.upsert_runtime(runtime.model_copy(update={
                    "metadata": {k: v for k, v in runtime.metadata.items() if k != "lease_waiting_since"}}))
            return
        if runtime.metadata.get("pending_report"):
            return  # a report is already on its way (_resend_pending_reports)
        now = now or _utcnow()
        due = False
        if since:
            try:
                due = now - datetime.fromisoformat(since) >= self._READY_AGAIN_EVERY
            except ValueError:
                due = True
            if not due:
                return
        runtime = runtime.model_copy(update={"metadata": {**runtime.metadata, "lease_waiting_since": now.isoformat()}})
        self.repository.upsert_runtime(runtime)
        if due:
            logger.warning("runtime %s is running but its lease is still %s — reporting it ready again",
                           runtime.deployment_id, lease_status)
            self._report_deployment_ready(runtime)

    #: How often a runtime without a lease is checked with the control plane.
    _GONE_CHECK_EVERY = timedelta(seconds=60)

    def _deployment_gone(self, runtime: UnifiedRuntimeRecord, *, now: datetime | None = None) -> bool:
        """True when the control plane says the runtime's deployment has ended
        (terminated, failed) or isn't this machine's (deleted, or moved).
        False when it is live there, or couldn't be asked: then the runtime is
        kept, and asked about again after _GONE_CHECK_EVERY, not every tick."""
        now = now or _utcnow()
        checked = runtime.metadata.get("gone_checked_at")
        if checked:
            try:
                if now - datetime.fromisoformat(checked) < self._GONE_CHECK_EVERY:
                    return False
            except ValueError:
                pass
        try:
            dep = self.control_plane.get_deployment(runtime.deployment_id)
        except Exception as exc:  # noqa: BLE001 - couldn't ask: keep it
            logger.warning("could not confirm deployment %s with the control plane (%s) — keeping its runtime",
                           runtime.deployment_id, exc)
            dep, gone = None, False
        else:
            gone = dep is None or dep.state in (DeploymentState.TERMINATED, DeploymentState.FAILED)
        if not gone:
            if dep is not None:
                logger.warning("runtime %s has no lease but the control plane has it %s — keeping it",
                               runtime.deployment_id, dep.state.value)
            self.repository.upsert_runtime(runtime.model_copy(update={
                "metadata": {**runtime.metadata, "gone_checked_at": now.isoformat()}}))
        return gone

    def _reconcile_workload(self, lease: LeaseAssignment) -> None:
        """Dispatch a new lease to the appropriate runtime handler based on workload kind."""
        logger.info("reconciling lease %s (workload=%s)", lease.deployment_id, lease.workload_id)
        workload = self.control_plane.get_workload(lease.workload_id)
        if workload is None:
            logger.warning("workload %s not found for lease %s — reporting failure", lease.workload_id, lease.deployment_id)
            self.control_plane.update_deployment_status(DeploymentStatusUpdate(
                deployment_id=lease.deployment_id,
                state=DeploymentState.FAILED,
                error=f"workload {lease.workload_id} not found on control plane",
            ))
            return

        runtime = UnifiedRuntimeRecord(
            deployment_id=lease.deployment_id,
            workload_id=lease.workload_id,
            hotkey=lease.hotkey,
            node_id=lease.node_id,
            workload_kind=workload.kind,
            status="accepted",
            current_stage="accepted",
            # A distributed replica's rank role arrives on the LEASE (each rank
            # shares one workload but has its own role/rank/head_host). Stash it
            # so _start_inference_runtime can hand it to the launcher.
            metadata={
                **({"multi_node": lease.multi_node} if lease.multi_node else {}),
                **({"deployment_name": lease.deployment_name} if getattr(lease, "deployment_name", None) else {}),
            },
        )
        self.repository.upsert_runtime(runtime)

        kind = workload.kind
        if kind == WorkloadKind.INFERENCE:
            self._start_inference_runtime(runtime, workload)
        elif kind == WorkloadKind.POD:
            self._start_pod_runtime(runtime, workload)
        elif kind == WorkloadKind.VM:
            self._start_vm_runtime(runtime, workload)
        else:
            logger.error("unsupported workload kind: %s", kind)
            self._fail_runtime(runtime, f"unsupported workload kind: {kind}")

    # --- Workload-specific handlers ---

    def _start_inference_runtime(self, runtime: UnifiedRuntimeRecord, workload: WorkloadSpec) -> None:
        """Start an inference workload (model serving)."""
        model_id = workload.runtime.model_identifier if workload.runtime else workload.image
        gpu_count = workload.requirements.gpu_count if workload.requirements else 1
        logger.info("starting inference runtime for %s (model: %s, gpus: %d)", runtime.deployment_id, model_id, gpu_count)

        # Allocate specific GPU devices
        try:
            gpu_devices = self.gpu_allocator.allocate(runtime.deployment_id, gpu_count, avoid=self._foreign_busy_devices())
        except GpuAllocationError as exc:
            logger.error("GPU allocation failed for %s: %s", runtime.deployment_id, exc)
            self._fail_runtime(runtime, f"GPU allocation failed: {exc}")
            return

        runtime = runtime.model_copy(update={
            "gpu_fraction": gpu_count,
            "metadata": {**runtime.metadata, "gpu_devices": gpu_devices, "gpu_count": gpu_count},
        })

        # Stage artifact
        build_id = workload.metadata.get("build_id", runtime.deployment_id)
        image = workload.image or "unknown"
        artifact_uri = workload.metadata.get("artifact_uri", f"local://{image}")
        artifact_digest = workload.metadata.get("artifact_digest", f"sha256:{runtime.deployment_id[:16]}")

        # Resolve runtime_kind from the most trustworthy source available.
        # The gateway's build_*_workload helpers set this on
        # `workload.runtime.runtime_kind` (pydantic field); legacy workloads
        # may have it in `workload.metadata["runtime_kind"]`; as a last
        # resort we fall back to image-name heuristics so a mislabeled
        # deployment still goes down the right code path.
        runtime_kind: str | None = None
        if getattr(workload, "runtime", None) is not None:
            rk = getattr(workload.runtime, "runtime_kind", None)
            if rk:
                runtime_kind = str(rk)
        if not runtime_kind:
            runtime_kind = workload.metadata.get("runtime_kind")
        if not runtime_kind and image:
            image_lower = image.lower()
            if "diffusion" in image_lower:
                runtime_kind = "diffusion"
            elif "vllm" in image_lower:
                runtime_kind = "vllm"
        if not runtime_kind:
            runtime_kind = "hf-causal-lm"

        runtime_manifest = {
            "runtime_kind": runtime_kind,
            "model_identifier": model_id,
            # vLLM is started with `--model <model_identifier>` (the HF repo
            # path like "meta-llama/Llama-3.2-1B-Instruct") so it loads
            # weights from the right place. But the gateway forwards
            # /v1/chat/completions with the workload's slug name (e.g.
            # "meta-llama-Llama-3.2-1B-Instruct"); without an alias vLLM
            # 404s on the slug. Surface workload.name here so inference.py
            # can pass it as --served-model-name and accept both.
            "serve_as_name": workload.name,
            "model_revision": workload.metadata.get("model_revision"),
            "tokenizer_identifier": workload.metadata.get("tokenizer_identifier"),
            "seed_corpus": workload.metadata.get("seed_corpus", [
                f"{image} serves greencompute inference requests",
                "miners keep deployments healthy with recovery failover and streaming completions",
            ]),
        }
        logger.info(
            "resolved runtime_kind=%s for %s (image=%s)",
            runtime_kind, runtime.deployment_id, image,
        )
        payload = {
            "build_id": build_id,
            "image": image,
            "docker_image": image,
            "runtime_manifest": runtime_manifest,
            # Shard the model across every GPU we just allocated. Without this
            # vLLM falls back to its TP=1 default and loads the whole model onto
            # a single card — the other allocated GPUs stay idle and any model
            # that needed them OOMs. Derived from the devices actually handed to
            # the container; workload metadata can override.
            "tensor_parallel_size": resolve_tensor_parallel_size(
                len(gpu_devices), workload.metadata.get("tensor_parallel_size")
            ),
        }
        # One rank of a distributed replica: the launcher reads this to decide
        # head-vs-worker, Ray coordinates, and the parallelism degrees.
        mn = (runtime.metadata or {}).get("multi_node")
        if isinstance(mn, dict) and mn:
            payload["multi_node"] = mn
        # User-supplied HuggingFace token (gated models). When present, the
        # node-agent injects it into the container env in preference to the
        # miner operator's own HF_TOKEN — lets a user deploy a gated model
        # even when the miner hasn't pre-configured creds for that repo.
        hf_token = workload.metadata.get("hf_token")
        if isinstance(hf_token, str) and hf_token.strip():
            payload["hf_token"] = hf_token.strip()

        try:
            artifact = self.artifact_store.stage_artifact(
                deployment_id=runtime.deployment_id,
                build_id=build_id,
                image=image,
                artifact_uri=artifact_uri,
                artifact_digest=artifact_digest,
                registry_manifest_uri=workload.metadata.get("registry_manifest_uri"),
                context_manifest_uri=workload.metadata.get("context_manifest_uri"),
                dockerfile_path=workload.metadata.get("dockerfile_path"),
                payload=payload,
            )
        except InferenceRuntimeError:
            logger.exception("artifact staging failed for %s", runtime.deployment_id)
            self._fail_runtime(runtime, "artifact staging failed")
            return

        # Prepare runtime directory
        runtime_dir = self.artifact_store.runtime_dir(runtime.deployment_id)
        runtime = runtime.model_copy(update={
            "status": "starting",
            "current_stage": "start_inference_backend",
            "model_identifier": model_id,
            "image": image,
            "runtime_mode": self.settings.inference_backend,
            "staged_artifact_path": artifact.staged_artifact_path,
            "runtime_dir": runtime_dir,
            "updated_at": _utcnow(),
        })
        self.repository.upsert_runtime(runtime)

        # Start inference process: downloading the image first, then the
        # (often long) weights download + load once the container is up.
        self._report_progress(runtime, DeploymentState.PULLING)
        started_runtime = runtime
        try:
            runtime = self.inference_backend.start_runtime(
                runtime, artifact,
                on_started=lambda: self._report_progress(started_runtime, DeploymentState.STARTING),
            )
        except InferenceRuntimeError as exc:
            logger.exception("inference start failed for %s", runtime.deployment_id)
            self._fail_runtime(runtime, str(exc))
            return

        # A worker rank of a distributed replica is READY (its GPUs have joined
        # the head's Ray cluster) but must never be advertised as routable — it
        # runs no API server. The gateway only considers deployments with an
        # endpoint, so leaving it None is what keeps inference off the workers;
        # only the head rank serves.
        is_worker = is_worker_runtime(runtime.metadata)
        runtime = runtime.model_copy(update={
            "status": "ready",
            "current_stage": "ready",
            "endpoint": (
                None if is_worker
                else f"{self.settings.miner_api_base_url}/inference/{runtime.deployment_id}"
            ),
            "updated_at": _utcnow(),
        })
        self.repository.upsert_runtime(runtime)
        self._report_deployment_ready(runtime)

    def _start_pod_runtime(self, runtime: UnifiedRuntimeRecord, workload: WorkloadSpec) -> None:
        """Start a pod workload (Docker container with SSH)."""
        s = self.settings
        template_name = workload.metadata.get("template")
        logger.info("starting pod runtime for %s (template: %s)", runtime.deployment_id, template_name)

        # Pick an SSH port; generate a keypair only if the workload brought no
        # keys of its own.
        try:
            ssh_port = choose_free_port(s.ssh_port_range_start, s.ssh_port_range_end)
            private_key, ssh_public_keys = pod_ssh_keys(workload.metadata.get("ssh_public_keys"))
        except SSHError:
            logger.exception("SSH setup failed for %s", runtime.deployment_id)
            self._fail_runtime(runtime, "SSH setup failed")
            return

        # Allocate additional user-exposed TCP ports. User requests a list of
        # container ports; we pick free host ports from the user range.
        requested_ports_raw = workload.metadata.get("requested_ports") or []
        # Normalize + dedupe + cap at 10
        seen: set[int] = set()
        requested_ports: list[int] = []
        for p in requested_ports_raw:
            try:
                pi = int(p)
            except (TypeError, ValueError):
                continue
            if 1 <= pi <= 65535 and pi != 22 and pi not in seen:
                seen.add(pi)
                requested_ports.append(pi)
            if len(requested_ports) >= 10:
                break
        # Vast-style: prefer same-number mapping when the container port falls
        # inside our host-port range and the host port is actually free. Fall
        # back to random allocation otherwise.
        port_allocations: dict[int, int] = {}
        used_host_ports: set[int] = set()
        for container_port in requested_ports:
            in_range = s.user_port_range_start <= container_port <= s.user_port_range_end
            if in_range and container_port not in used_host_ports and is_port_free(container_port):
                host_port = container_port
            else:
                try:
                    host_port = choose_free_port(s.user_port_range_start, s.user_port_range_end)
                    while host_port in used_host_ports:
                        host_port = choose_free_port(s.user_port_range_start, s.user_port_range_end)
                except SSHError:
                    logger.warning(
                        "exhausted user port range for %s — allocated %d/%d requested",
                        runtime.deployment_id, len(port_allocations), len(requested_ports),
                    )
                    break
            port_allocations[container_port] = host_port
            used_host_ports.add(host_port)

        # Allocate specific GPU devices. Honor no-GPU templates (e.g.
        # ubuntu-ssh, gpu_fraction=0.0): a CPU-only pod must NOT reserve a whole
        # physical GPU. WorkloadRequirements.gpu_count is floored at 1 by the
        # protocol, so the template's gpu_fraction is the only signal that the
        # tenant asked for a CPU pod.
        gpu_count = workload.requirements.gpu_count if workload.requirements else 1
        if template_name:
            from greencompute_node_agent.domain.templates import get_template
            tpl = get_template(template_name)
            if tpl is not None and tpl.gpu_fraction == 0.0:
                gpu_count = 0
                logger.info(
                    "pod %s uses no-GPU template %r — skipping GPU allocation",
                    runtime.deployment_id, template_name,
                )
        try:
            gpu_devices = self.gpu_allocator.allocate(runtime.deployment_id, gpu_count, avoid=self._foreign_busy_devices())
        except GpuAllocationError as exc:
            logger.error("GPU allocation failed for %s: %s", runtime.deployment_id, exc)
            self._fail_runtime(runtime, f"GPU allocation failed: {exc}")
            return

        # Create persistent volume
        gpu_fraction = gpu_count
        volume_size_gb = int(workload.metadata.get("volume_size_gb", 50))
        try:
            volume = self.volume_manager.create_volume(
                deployment_id=runtime.deployment_id,
                hotkey=runtime.hotkey,
                node_id=runtime.node_id,
                size_gb=volume_size_gb,
            )
            self._volume_records[runtime.deployment_id] = volume
        except VolumeError:
            logger.exception("volume creation failed for %s", runtime.deployment_id)
            self._fail_runtime(runtime, "volume creation failed")
            return

        # Resolve image from template or workload
        image = workload.image
        if not image and template_name:
            from greencompute_node_agent.domain.templates import get_template
            tpl = get_template(template_name)
            if tpl:
                image = tpl.image

        # Compute per-pod CPU + RAM allocation proportional to GPU share
        # (RunPod-style: 1/N GPUs of host → 1/N of CPU and RAM). If the
        # workload explicitly requests a smaller slice, honor that; otherwise
        # cap at the fair share.
        host_gpus = max(s.gpu_count, 1)
        # CPU-only pods (gpu_count==0) still get one GPU-slot's worth of CPU/RAM
        # rather than the degenerate 1-core/1GB floor a 0 numerator would yield.
        sizing_gpu_units = gpu_count if gpu_count > 0 else 1
        gpu_fraction_of_host = sizing_gpu_units / host_gpus
        max_cpu = max(1.0, round(s.cpu_cores * gpu_fraction_of_host, 2))
        max_mem_gb = max(1, int(s.memory_gb * gpu_fraction_of_host))
        req_cpu = float(getattr(workload.requirements, "cpu_cores", 0) or 0) if workload.requirements else 0.0
        req_mem = int(getattr(workload.requirements, "memory_gb", 0) or 0) if workload.requirements else 0
        cpu_cores_allocated = min(max_cpu, req_cpu) if req_cpu > 0 else max_cpu
        memory_gb_allocated = min(max_mem_gb, req_mem) if req_mem > 0 else max_mem_gb
        logger.info(
            "pod %s allocated: gpus=%d/%d cpu=%.2f cores (max %.2f) memory=%dGB (max %dGB)",
            runtime.deployment_id, gpu_count, host_gpus,
            cpu_cores_allocated, max_cpu, memory_gb_allocated, max_mem_gb,
        )

        runtime = runtime.model_copy(update={
            "status": "starting",
            "current_stage": "start_pod",
            "template": template_name,
            "gpu_fraction": gpu_fraction,
            "cpu_cores_allocated": cpu_cores_allocated,
            "memory_gb_allocated": memory_gb_allocated,
            "ssh_host": s.ssh_host,
            "ssh_port": ssh_port,
            "ssh_username": "root",
            "ssh_fingerprint": None,
            "volume_path": volume.path,
            "volume_size_gb": volume_size_gb,
            "metadata": {
                **runtime.metadata,
                "image": image,
                "ssh_public_keys": ssh_public_keys,
                "ssh_private_key": private_key,
                # The workload's env vars and start command (docker -e).
                "env_vars": pod_start_env(
                    workload.metadata, runtime.deployment_id, runtime.metadata.get("deployment_name"),
                ),
                "gpu_devices": gpu_devices,
                "gpu_count": gpu_count,
                "port_allocations": port_allocations,
            },
            "updated_at": _utcnow(),
        })
        self.repository.upsert_runtime(runtime)

        # Start container (downloading the image if it isn't cached yet)
        self._report_progress(runtime, DeploymentState.PULLING)
        try:
            runtime = self.pod_backend.start_pod(runtime, workload)
        except PodError as exc:
            logger.exception("pod start failed for %s", runtime.deployment_id)
            self._fail_runtime(runtime, str(exc))
            return
        self._report_progress(runtime, DeploymentState.STARTING)
        self._finish_pod_start(runtime)

    #: A starting pod stays in this stage, `starting` to the customer, until
    #: its SSH server is confirmed. Checked once per reconcile tick.
    AWAIT_SSH = "await_ssh"
    _SSH_CHECK_EVERY_SECONDS = 3.0

    def _finish_pod_start(self, runtime: UnifiedRuntimeRecord) -> None:
        """Hand a started pod to the per-tick SSH check, and take the first
        look right away so a warm image is ready within the same tick.

        Ready means the customer can connect: billing starts at ready, and a
        pod that refuses SSH isn't what they're paying for. On a cold image the
        entrypoint first apt-installs openssh-server, which can take minutes;
        reporting ready after a fixed timeout would hand out pods that still
        refuse SSH. The pod stays `starting` until sshd is seen, and if it
        can't come up at all it fails, unbilled, with the reason."""
        if not hasattr(self.pod_backend, "ssh_status"):
            self._report_pod_ready(runtime)
            return
        deadline = _utcnow() + timedelta(seconds=self.settings.pod_ssh_ready_timeout_seconds)
        runtime = runtime.model_copy(update={
            "status": "starting",
            "current_stage": self.AWAIT_SSH,
            "metadata": {**runtime.metadata, "ssh_deadline": deadline.isoformat()},
            "updated_at": _utcnow(),
        })
        self.repository.upsert_runtime(runtime)
        self._check_pod_ssh(runtime)

    def _check_pod_ssh(self, runtime: UnifiedRuntimeRecord, *, now: datetime | None = None) -> None:
        """One look at a pod awaiting SSH: report it ready, fail it with the
        reason, fail it at the deadline, or leave it for the next tick. A few
        docker calls per look, so at most one look every few seconds."""
        now = now or _utcnow()
        checked_at = runtime.metadata.get("ssh_checked_at")
        if checked_at and (now - datetime.fromisoformat(checked_at)).total_seconds() < self._SSH_CHECK_EVERY_SECONDS:
            return
        status, reason = self.pod_backend.ssh_status(runtime)
        if status == "up":
            self._report_pod_ready(runtime)
            return
        if status == "failed":
            self._abort_pod(runtime, f"SSH setup failed: {reason}")
            return
        deadline = runtime.metadata.get("ssh_deadline")
        if deadline and now >= datetime.fromisoformat(deadline):
            minutes = max(1, int(self.settings.pod_ssh_ready_timeout_seconds // 60))
            self._abort_pod(
                runtime,
                f"the SSH server did not come up within {minutes} minutes (the image may be very large, "
                "or its package mirror slow). Try again, or use an image with openssh-server preinstalled",
            )
            return
        self.repository.upsert_runtime(runtime.model_copy(update={
            "metadata": {**runtime.metadata, "ssh_checked_at": now.isoformat()},
        }))

    def _with_host_keys(self, runtime: UnifiedRuntimeRecord) -> UnifiedRuntimeRecord:
        """`runtime` with its pod's SSH host keys in metadata, sent with every
        ready report so the API can publish them. Reading none (the pod
        couldn't be asked, or had nothing readable) changes nothing: the keys
        already known stay, and the control plane keeps what it has."""
        read = getattr(self.pod_backend, "ssh_host_keys", None)
        if read is None:
            return runtime
        try:
            keys = list(read(runtime) or [])
        except Exception:  # noqa: BLE001 - never hold up a ready report for this
            logger.exception("could not read the SSH host keys of pod %s", runtime.deployment_id)
            keys = []
        if not keys:
            return runtime
        return runtime.model_copy(update={"metadata": {**runtime.metadata, "ssh_host_keys": keys}})

    def _report_pod_ready(self, runtime: UnifiedRuntimeRecord) -> None:
        ssh_endpoint = f"ssh://{runtime.ssh_username}@{runtime.ssh_host}:{runtime.ssh_port}"
        runtime = self._with_host_keys(runtime).model_copy(update={
            "status": "ready",
            "current_stage": "ready",
            "endpoint": ssh_endpoint,
            "updated_at": _utcnow(),
        })
        self.repository.upsert_runtime(runtime)
        self._report_deployment_ready(runtime)

    def _abort_pod(self, runtime: UnifiedRuntimeRecord, error: str) -> None:
        """A pod whose container is up but that can never be used: remove the
        container and its disk, then fail the deployment with `error` as the
        customer sees it. Nothing is billed for a deployment that never became
        ready."""
        logger.warning("pod %s: %s", runtime.deployment_id, error)
        try:
            self.pod_backend.stop_pod(runtime)
        except Exception:  # noqa: BLE001 - the failure report matters more than a clean stop
            logger.exception("could not remove the container of failed pod %s", runtime.deployment_id)
        volume = self._volume_records.pop(runtime.deployment_id, None)
        if volume:
            try:
                self.volume_manager.delete_volume(volume)
            except Exception:  # noqa: BLE001
                logger.exception("could not delete the volume of failed pod %s", runtime.deployment_id)
        self._fail_runtime(
            runtime.model_copy(update={"container_id": None, "current_stage": "ssh"}),
            error,
            failure_class="pod_start_failure",
        )

    def _start_vm_runtime(self, runtime: UnifiedRuntimeRecord, workload: WorkloadSpec) -> None:
        """VM workloads are not supported yet: the VM backends are placeholders
        that do not boot a VM, so a VM lease is failed here rather than
        reported ready."""
        self._fail_runtime(runtime, "VM workloads are not supported on this node yet")

    # --- Access helpers ---

    def get_ssh_access(self, deployment_id: str, include_private_key: bool = False) -> SSHAccessRecord | None:
        runtime = self.repository.get_runtime(deployment_id)
        if runtime is None or runtime.workload_kind not in (WorkloadKind.POD, "pod"):
            return None
        private_key = runtime.metadata.get("ssh_private_key") if include_private_key else None
        return build_ssh_access(runtime, include_private_key=include_private_key, private_key=private_key)

    def invoke_inference(self, deployment_id: str, payload: Any) -> Any:
        """Invoke chat completions on an inference runtime."""
        from greencompute_protocol import ChatCompletionRequest
        runtime = self.repository.get_runtime(deployment_id)
        if runtime is None:
            return None
        if runtime.workload_kind not in (WorkloadKind.INFERENCE, "inference"):
            return None
        if runtime.status != "ready":
            return None
        request = ChatCompletionRequest(**payload) if isinstance(payload, dict) else payload
        return self.inference_backend.invoke(runtime, request)

    # --- Runtime lifecycle helpers ---

    def _report_progress(self, runtime: UnifiedRuntimeRecord, state: DeploymentState) -> None:
        """Tell the control plane which step a start is on (PULLING: getting
        the image; STARTING: container up, waiting for SSH or the model to
        load), so the customer sees progress rather than one long 'scheduled'.
        Best effort: a failed report never affects the start itself."""
        try:
            self.control_plane.update_deployment_status(DeploymentStatusUpdate(
                deployment_id=runtime.deployment_id, state=state,
            ))
        except Exception:
            logger.warning("could not report %s for %s", state.value, runtime.deployment_id, exc_info=True)

    _RESEND_EVERY = timedelta(seconds=30)
    _REPORT_FITS_STATUS = {"ready": "ready", "failed": "failed", "suspended": "suspended", "terminated": "terminated"}

    def _resend_pending_reports(self, my_leases: list[LeaseAssignment], fleet_ids: set[str], *,
                                now: datetime | None = None) -> None:
        """Send again the status reports that didn't land (the control plane
        was down or busy), at most every _RESEND_EVERY each, and only while
        they still fit: the runtime is still in that state, and the lease
        says the same (a READY or FAILED only while this machine holds the
        lease; a SUSPENDED only while the lease is suspended; a TERMINATED
        unless the deployment now runs on another machine). A report that no
        longer fits is dropped, so an old one never undoes a resume, a
        re-placement or a termination the control plane has decided since."""
        now = now or _utcnow()
        mine = {lease.deployment_id: (getattr(lease, "status", None) or "").lower() for lease in my_leases}
        for dep_id, runtime in self.repository.snapshot_runtime_items():
            pending = runtime.metadata.get("pending_report")
            if not pending:
                continue
            try:
                update = DeploymentStatusUpdate.model_validate(pending)
            except ValueError:
                self._mark_pending(runtime, None)
                continue
            state = update.state.value
            lease = mine.get(dep_id)
            fits = self._REPORT_FITS_STATUS.get(state) == runtime.status and {
                "ready": lease is not None and lease != "suspended",
                "failed": lease is not None and lease != "suspended",
                "suspended": lease == "suspended",
                "terminated": lease is not None or dep_id not in fleet_ids,
            }.get(state, False)
            if not fits:
                logger.info("dropping the undelivered %s report for %s: things have moved on", state, dep_id)
                self._mark_pending(runtime, None)
                continue
            tried = runtime.metadata.get("pending_tried_at")
            if tried:
                try:
                    if now - datetime.fromisoformat(tried) < self._RESEND_EVERY:
                        continue
                except ValueError:
                    pass
            runtime = runtime.model_copy(update={"metadata": {**runtime.metadata, "pending_tried_at": now.isoformat()}})
            self.repository.upsert_runtime(runtime)
            self._send_status(runtime, update)

    def _mark_pending(self, runtime: UnifiedRuntimeRecord, update: DeploymentStatusUpdate | None) -> UnifiedRuntimeRecord:
        """Keep `update` on the runtime to send again (None: nothing waiting).
        Callers pass the runtime they have just saved."""
        want = update.model_dump(mode="json") if update is not None else None
        if runtime.metadata.get("pending_report") == want:
            return runtime
        meta = {k: v for k, v in runtime.metadata.items() if k not in ("pending_report", "pending_tried_at")}
        if want is not None:
            meta["pending_report"] = want
        runtime = runtime.model_copy(update={"metadata": meta})
        self.repository.upsert_runtime(runtime)
        return runtime

    def _send_status(self, runtime: UnifiedRuntimeRecord, update: DeploymentStatusUpdate) -> bool:
        """Send a status report about `runtime`. If the control plane can't
        take it now, it waits on the runtime and goes again at the start of
        each reconcile pass until it lands; one the control plane refuses
        (4xx) is logged and dropped, never retried forever. True if it landed."""
        try:
            self.control_plane.update_deployment_status(update)
        except Exception as exc:  # noqa: BLE001 - a report must never take the reconcile down
            if _control_plane_unavailable(exc):
                logger.warning("%s report for %s didn't land (%s); sending it again next tick",
                               update.state.value, runtime.deployment_id, exc)
                self._mark_pending(runtime, update)
            else:
                logger.exception("control plane refused the %s report for %s", update.state.value, runtime.deployment_id)
                self._mark_pending(runtime, None)
            return False
        self._mark_pending(runtime, None)
        return True

    def _report_deployment_ready(self, runtime: UnifiedRuntimeRecord) -> None:
        """Tell the control plane the runtime is ready (resent until it lands,
        so a busy control plane never leaves it `starting` or fails it)."""
        self._send_status(runtime, DeploymentStatusUpdate(
            deployment_id=runtime.deployment_id,
            state=DeploymentState.READY,
            endpoint=runtime.endpoint,
            ssh_private_key=runtime.metadata.get("ssh_private_key"),
            port_mappings=runtime.port_mappings or None,
            ssh_host_keys=runtime.metadata.get("ssh_host_keys"),
            ready_instances=1,
        ))

    def _fail_runtime(
        self, runtime: UnifiedRuntimeRecord, error: str, *, failure_class: str = "workload_dispatch",
    ) -> None:
        # Release GPU allocation on failure
        self.gpu_allocator.release(runtime.deployment_id)

        runtime = runtime.model_copy(update={
            "status": "failed",
            "last_error": error,
            "failure_class": failure_class,
            "updated_at": _utcnow(),
        })
        self.repository.upsert_runtime(runtime)
        self._send_status(runtime, DeploymentStatusUpdate(
            deployment_id=runtime.deployment_id,
            state=DeploymentState.FAILED,
            error=error,
        ))

    def _terminate_runtime(self, runtime: UnifiedRuntimeRecord, reason: str = "terminated", *, report: bool = True) -> None:
        """Tear down a runtime locally. When `report` is False we DON'T tell the
        control-plane it terminated — used for foreign-node duplicates (a lease
        that belongs to another box but ran here): we want to free our local
        GPUs/container without marking the real deployment (alive on its own
        node) as dead."""
        # Release GPU allocation
        self.gpu_allocator.release(runtime.deployment_id)

        # Stop the actual backend workload
        kind = runtime.workload_kind
        try:
            if kind in (WorkloadKind.INFERENCE, "inference") and (runtime.process_id or runtime.container_id):
                self.inference_backend.stop_runtime(runtime)
                if runtime.runtime_dir:
                    self.artifact_store.delete_runtime_dir(runtime.runtime_dir)
                if runtime.staged_artifact_path:
                    self.artifact_store.delete_staged_artifact(runtime.staged_artifact_path)
            elif kind in (WorkloadKind.POD, "pod") and runtime.container_id:
                self.pod_backend.stop_pod(runtime)
                volume = self._volume_records.pop(runtime.deployment_id, None)
                if volume:
                    self.volume_manager.delete_volume(volume)
            elif kind in (WorkloadKind.VM, "vm") and runtime.vm_id:
                self.vm_backend.stop_vm(runtime)
        except Exception:
            logger.exception("backend cleanup failed for %s", runtime.deployment_id)

        # A teardown that isn't reported leaves its reason on the record: the
        # control plane may place the deployment here again (_placed_here_again).
        metadata = {k: v for k, v in runtime.metadata.items() if k not in ("local_teardown", "lease_waiting_since")}
        if not report:
            metadata["local_teardown"] = reason
        runtime = runtime.model_copy(update={
            "status": "terminated",
            "current_stage": "terminated",
            "updated_at": _utcnow(),
            "metadata": metadata,
        })
        self.repository.upsert_runtime(runtime)
        if report:
            self._send_status(runtime, DeploymentStatusUpdate(
                deployment_id=runtime.deployment_id,
                state=DeploymentState.TERMINATED,
            ))
        else:
            self._mark_pending(runtime, None)  # nothing about it is to be sent any more

    def _suspend_runtime(self, runtime: UnifiedRuntimeRecord) -> None:
        """Pod-safe SUSPEND. Stop the runtime in place and free GPUs,
        WITHOUT tearing it down. This is NOT a terminate:
          - POD: `docker stop` the container (pause_pod) — filesystem, volumes,
            SSH keys and port mappings are all preserved on disk so a later
            resume can `docker start` the SAME container. We NEVER `docker rm -f`.
          - INFERENCE: stop the (stateless, recreatable) serving container so the
            GPUs free up; on resume it is re-dispatched fresh from the workload.
          - VM: stop the VM; recreated on resume.
        In every case we release the GPU allocation and report SUSPENDED back to
        the control-plane. We do NOT report TERMINATED — the lease lives on.
        Only ever called for a lease the control-plane has EXPLICITLY marked
        status='suspended'."""
        logger.info(
            "suspending runtime %s (kind=%s) — docker stop / release GPUs, container preserved",
            runtime.deployment_id, runtime.workload_kind,
        )
        # Release the GPU allocation so the freed cards become schedulable.
        self.gpu_allocator.release(runtime.deployment_id)

        kind = runtime.workload_kind
        try:
            if kind in (WorkloadKind.POD, "pod"):
                # docker stop — preserves the container (NOT rm). pause_pod sets
                # status='suspended' and KEEPS container_id for resume.
                runtime = self.pod_backend.pause_pod(runtime)
            elif kind in (WorkloadKind.INFERENCE, "inference"):
                # Inference replicas are recreatable; stop_runtime tears the
                # container down (rm) but that is safe — there is no tenant state
                # to preserve. We then mark the record suspended so resume knows
                # to re-dispatch it fresh.
                if runtime.process_id or runtime.container_id:
                    runtime = self.inference_backend.stop_runtime(runtime)
                runtime = runtime.model_copy(update={
                    "status": "suspended",
                    "current_stage": "suspended",
                    "metadata": {**runtime.metadata, "suspended_at": _utcnow().isoformat()},
                    "updated_at": _utcnow(),
                })
            elif kind in (WorkloadKind.VM, "vm"):
                if runtime.vm_id:
                    self.vm_backend.stop_vm(runtime)
                runtime = runtime.model_copy(update={
                    "status": "suspended",
                    "current_stage": "suspended",
                    "metadata": {**runtime.metadata, "suspended_at": _utcnow().isoformat()},
                    "updated_at": _utcnow(),
                })
            else:
                runtime = runtime.model_copy(update={
                    "status": "suspended",
                    "current_stage": "suspended",
                    "updated_at": _utcnow(),
                })
        except Exception:
            logger.exception("backend suspend failed for %s — marking suspended anyway", runtime.deployment_id)
            runtime = runtime.model_copy(update={
                "status": "suspended",
                "current_stage": "suspended",
                "updated_at": _utcnow(),
            })

        self.repository.upsert_runtime(runtime)
        self._send_status(runtime, DeploymentStatusUpdate(
            deployment_id=runtime.deployment_id,
            state=DeploymentState.SUSPENDED,
        ))

    def _resume_runtime(self, runtime: UnifiedRuntimeRecord) -> None:
        """Pod-safe RESUME. Bring a suspended runtime back online:
          - re-acquire the GPU allocation (fails the resume if no capacity);
          - POD: `docker start` the SAME container (resume_pod) — original data,
            SSH keys and packages survive; report STARTING then READY;
          - INFERENCE/VM: the container/VM was removed on suspend, so re-dispatch
            it fresh from the workload spec.
        Only ever called when a previously-suspended runtime's lease has returned
        to a non-suspended (active) status."""
        gpu_count = int(runtime.metadata.get("gpu_count", runtime.gpu_fraction or 1) or 1)
        _is_pod = runtime.workload_kind in (WorkloadKind.POD, "pod")
        _original_devices = runtime.metadata.get("gpu_devices") or []
        try:
            if _is_pod and _original_devices:
                # A pod's container is pinned to its ORIGINAL --gpus devices, so it
                # MUST resume on exactly those cards — not a fresh free[:n] slice,
                # or the allocator's record would diverge from the container's
                # reality. Stays suspended if those exact cards aren't free.
                gpu_devices = self.gpu_allocator.allocate_specific(
                    runtime.deployment_id, _original_devices
                )
            else:
                gpu_devices = self.gpu_allocator.allocate(runtime.deployment_id, gpu_count, avoid=self._foreign_busy_devices())
        except GpuAllocationError as exc:
            # No capacity to resume — leave it suspended; the control-plane will
            # retry. Do NOT fail/terminate (that would destroy the preserved pod).
            logger.warning(
                "cannot resume %s — GPU re-allocation failed (%s); staying suspended",
                runtime.deployment_id, exc,
            )
            return

        kind = runtime.workload_kind
        if kind in (WorkloadKind.POD, "pod"):
            logger.info("resuming pod runtime %s — docker start (same container)", runtime.deployment_id)
            runtime = runtime.model_copy(update={
                "metadata": {**runtime.metadata, "gpu_devices": gpu_devices, "gpu_count": gpu_count},
            })
            try:
                runtime = self.pod_backend.resume_pod(runtime)
            except PodError as exc:
                # docker start failed — release the just-acquired GPUs and leave
                # the runtime suspended so a later reconcile retries. The
                # container itself is untouched (still exists on disk).
                logger.exception("pod resume failed for %s — staying suspended", runtime.deployment_id)
                self.gpu_allocator.release(runtime.deployment_id)
                runtime = runtime.model_copy(update={
                    "status": "suspended",
                    "current_stage": "suspended",
                    "last_error": f"resume failed: {exc}",
                    "updated_at": _utcnow(),
                })
                self.repository.upsert_runtime(runtime)
                return
            # Same container, same keys. Only a pod that started before keys
            # were reported is asked now (it never gets new ones, so there is
            # no race with the entrypoint making them).
            if not runtime.metadata.get("ssh_host_keys"):
                runtime = self._with_host_keys(runtime)
            self.repository.upsert_runtime(runtime)
            self._report_deployment_ready(runtime)
            return

        # INFERENCE / VM: recreate from the workload spec (container/VM was
        # removed on suspend). Release the placeholder allocation we just took so
        # the start handler can allocate cleanly, then re-dispatch.
        self.gpu_allocator.release(runtime.deployment_id)
        workload = None
        try:
            workload = self.control_plane.get_workload(runtime.workload_id)
        except ControlPlaneHTTPError:
            logger.exception("failed to fetch workload for resume of %s — staying suspended", runtime.deployment_id)
        if workload is None:
            logger.warning(
                "workload %s not found for resume of %s — staying suspended",
                runtime.workload_id, runtime.deployment_id,
            )
            return
        # Reset to 'accepted' so the start handler treats it as a fresh dispatch.
        runtime = runtime.model_copy(update={
            "status": "accepted",
            "current_stage": "accepted",
            "updated_at": _utcnow(),
        })
        self.repository.upsert_runtime(runtime)
        if kind in (WorkloadKind.INFERENCE, "inference"):
            self._start_inference_runtime(runtime, workload)
        elif kind in (WorkloadKind.VM, "vm"):
            self._start_vm_runtime(runtime, workload)

    def terminate_deployment(self, deployment_id: str) -> dict[str, Any]:
        runtime = self.repository.get_runtime(deployment_id)
        if runtime is None:
            return {"status": "not_found"}
        self._terminate_runtime(runtime, reason="user_request")
        return {"status": "terminated", "deployment_id": deployment_id}

    # --- Recovery ---

    # Deployment states for which a persisted runtime should be KEPT (not torn
    # down) at startup recovery. Keep-by-default: anything legitimately in
    # flight (queued/pulling/starting), serving (ready), draining, or
    # intentionally suspended must survive a node-agent restart. Only
    # PENDING/FAILED/TERMINATED fall through to local teardown.
    _RECOVERY_KEEP_STATES = frozenset({
        DeploymentState.READY,
        DeploymentState.STARTING,
        DeploymentState.SCHEDULED,
        DeploymentState.PULLING,
        DeploymentState.DRAINING,
        DeploymentState.SUSPENDED,
    })

    def recover_runtime_state(self, hotkey: str) -> dict[str, Any]:
        """Recover persisted runtimes under the reconcile lock so it can't race
        a concurrent reconcile pass into double GPU allocation. Skips (returns
        busy) rather than blocking if a pass is already running."""
        if not self._reconcile_lock.acquire(blocking=False):
            logger.info("reconcile in progress — deferring recovery")
            return {"status": "busy", "resumed": 0, "terminated": 0}
        try:
            return self._recover_runtime_state_locked(hotkey)
        finally:
            self._reconcile_lock.release()

    def _recover_runtime_state_locked(self, hotkey: str) -> dict[str, Any]:
        """On startup, check persisted runtimes and tear down only the ones the
        control-plane confirms are gone/dead. Keep-by-default so a node-agent
        restart never kills in-flight or running pods; a control-plane blip is
        treated as "keep, reconcile later" rather than "terminate"."""
        resumed = 0
        terminated = 0
        for deployment_id, runtime in self.repository.snapshot_runtime_items():
            if runtime.status in ("terminated", "failed"):
                continue
            # Check if deployment still exists on control plane.
            try:
                deployment = self.control_plane.get_deployment(deployment_id)
            except ControlPlaneHTTPError:
                # Control-plane unreachable — KEEP the runtime and reconcile
                # later. A restart during a CP outage must NOT tear down live
                # pods; reconcile_once is the authority for genuine orphans
                # once the CP is reachable again.
                logger.warning(
                    "control-plane unreachable during recovery for %s — keeping runtime, will reconcile later",
                    deployment_id,
                )
                resumed += 1
                continue
            if deployment is None:
                # Explicit 404 → deployment is gone fleet-wide. Reclaim our
                # local GPUs/container but DON'T report TERMINATED (reconcile_once
                # is the authority for reporting), so we never spuriously mark a
                # deployment dead.
                logger.info(
                    "deployment %s not found on control-plane during recovery — local teardown",
                    deployment_id,
                )
                self._terminate_runtime(runtime, reason="recovery_missing", report=False)
                terminated += 1
                continue
            if deployment.state in self._RECOVERY_KEEP_STATES:
                resumed += 1
                continue
            # PENDING/FAILED/TERMINATED → tear down. Only report when the
            # control-plane already considers it dead, so we don't fight it.
            self._terminate_runtime(
                runtime,
                reason="stale_recovery",
                report=deployment.state in (DeploymentState.TERMINATED, DeploymentState.FAILED),
            )
            terminated += 1

        return {
            "last_recovery_at": _utcnow().isoformat(),
            "resumed_runtimes": resumed,
            "terminated_stale_runtimes": terminated,
        }

    # --- Observability ---

    def runtime_summary(self) -> dict[str, Any]:
        return self.repository.runtime_summary()

    def fleet_status(self) -> dict[str, Any]:
        summary = self.runtime_summary()
        return {
            "runtimes": summary,
            "hotkey": self.settings.miner_hotkey,
            "node_id": self.settings.node_id,
            "supported_kinds": self.settings.supported_workload_kinds,
        }
