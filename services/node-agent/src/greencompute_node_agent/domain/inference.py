"""Inference runtime backends — ProcessInferenceBackend, DockerInferenceBackend, and StagedArtifactStore."""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from collections.abc import Callable
from typing import Any
from http.client import HTTPException
from urllib import request
from urllib.error import HTTPError, URLError

from pydantic import BaseModel, Field

from greencompute_protocol import ChatCompletionRequest, ChatCompletionResponse, UnifiedRuntimeRecord
from greencompute_node_agent.domain.model_backend import ModelBackendError, create_text_generation_backend
from greencompute_node_agent.domain.gpu_docker import gpu_docker_flags
from greencompute_node_agent.domain.subprocess_errors import describe_failure
from greencompute_node_agent.domain.multinode_launch import (
    DISTRIBUTED_VLLM_ENTRY,
    WORKER_ROLE_KEY,
    build_docker_command as build_multi_node_docker_command,
    is_worker_runtime,
    parse_multi_node_params,
    validate_params,
    worker_health,
)

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(UTC)


class InferenceRuntimeError(RuntimeError):
    def __init__(self, message: str, *, failure_class: str, stage: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.failure_class = failure_class
        self.stage = stage
        #: The model server's HTTP status when it answered with an error (a
        #: 4xx is the request's fault, not the runtime's).
        self.status_code = status_code


def _model_server_error(exc: HTTPError, stage: str) -> InferenceRuntimeError:
    """vLLM answered with an error: keep its status and its own message."""
    try:
        body = exc.read(64 * 1024).decode("utf-8", "replace").strip()
    except Exception:  # noqa: BLE001 - the reason is a nicety, the status is what counts
        body = ""
    return InferenceRuntimeError(
        f"the model server answered {exc.code}: {body or exc.reason}",
        failure_class="inference_request_rejected" if 400 <= exc.code < 500 else "inference_execution_failure",
        stage=stage,
        status_code=exc.code,
    )


class ArtifactBundle(BaseModel):
    build_id: str
    image: str
    artifact_uri: str
    artifact_digest: str
    registry_manifest_uri: str | None = None
    context_manifest_uri: str | None = None
    dockerfile_path: str | None = None
    staged_artifact_path: str
    payload: dict[str, Any] = Field(default_factory=dict)


def _notify(callback: Callable[[], None] | None) -> None:
    """Run a progress callback; a failing one must never stop a start."""
    if callback is None:
        return
    try:
        callback()
    except Exception:
        logger.exception("progress callback failed")


class InferenceBackend:
    """Abstract inference runtime backend."""

    def start_runtime(
        self,
        runtime: UnifiedRuntimeRecord,
        artifact: ArtifactBundle,
        on_started: Callable[[], None] | None = None,
    ) -> UnifiedRuntimeRecord:
        raise NotImplementedError

    def stop_runtime(self, runtime: UnifiedRuntimeRecord) -> UnifiedRuntimeRecord:
        raise NotImplementedError

    def health(self, runtime: UnifiedRuntimeRecord) -> dict[str, Any]:
        raise NotImplementedError

    def invoke(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        raise NotImplementedError

    def stream(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> Iterator[str]:
        raise NotImplementedError


class LocalArtifactInferenceBackend(InferenceBackend):
    def __init__(self, *, backend_name: str = "local-artifact-backend") -> None:
        self.backend_name = backend_name

    def start_runtime(
        self,
        runtime: UnifiedRuntimeRecord,
        artifact: ArtifactBundle,
        on_started: Callable[[], None] | None = None,
    ) -> UnifiedRuntimeRecord:
        manifest = self._runtime_manifest(artifact.payload, artifact.image)
        backend = create_text_generation_backend(manifest, image=artifact.image, allow_fallback=True)
        return runtime.model_copy(update={
            "backend_name": self.backend_name,
            "runtime_mode": "fallback",
            "model_identifier": backend.model_identifier,
            "metadata": {
                **runtime.metadata,
                "runtime_manifest": manifest,
                "backend_started": True,
            },
            "updated_at": utcnow(),
        })

    def stop_runtime(self, runtime: UnifiedRuntimeRecord) -> UnifiedRuntimeRecord:
        return runtime.model_copy(update={
            "metadata": {
                **runtime.metadata,
                "backend_started": False,
                "terminated_at": utcnow().isoformat(),
            },
            "updated_at": utcnow(),
        })

    def health(self, runtime: UnifiedRuntimeRecord) -> dict[str, Any]:
        started = bool(runtime.metadata.get("backend_started"))
        if not started:
            raise InferenceRuntimeError(
                "runtime backend not started",
                failure_class="runtime_start_failure",
                stage="health_check",
            )
        manifest = self._runtime_manifest_from_runtime(runtime)
        return create_text_generation_backend(
            manifest,
            image=runtime.image or "unknown-image",
            allow_fallback=True,
        ).health()

    def invoke(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        manifest = self._runtime_manifest_from_runtime(runtime)
        backend = create_text_generation_backend(
            manifest,
            image=runtime.image or "unknown-image",
            allow_fallback=True,
        )
        return ChatCompletionResponse(
            model=payload.model,
            content=backend.generate_text(payload),
            deployment_id=runtime.deployment_id,
            routed_hotkey=runtime.hotkey,
        )

    def stream(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> Iterator[str]:
        manifest = self._runtime_manifest_from_runtime(runtime)
        backend = create_text_generation_backend(
            manifest,
            image=runtime.image or "unknown-image",
            allow_fallback=True,
        )
        response = ChatCompletionResponse(
            model=payload.model,
            content=backend.generate_text(payload.model_copy(update={"stream": False})),
            deployment_id=runtime.deployment_id,
            routed_hotkey=runtime.hotkey,
        )
        words = list(backend.stream_tokens(payload.model_copy(update={"stream": False})))
        for index, word in enumerate(words):
            chunk = {
                "id": response.id,
                "object": "chat.completion.chunk",
                "model": response.model,
                "deployment_id": response.deployment_id,
                "routed_hotkey": response.routed_hotkey,
                "choices": [{"index": 0, "delta": {"content": word if index == 0 else f" {word}"}}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
        yield (
            "data: "
            + json.dumps(
                {
                    "id": response.id,
                    "object": "chat.completion.chunk",
                    "model": response.model,
                    "deployment_id": response.deployment_id,
                    "routed_hotkey": response.routed_hotkey,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            + "\n\n"
        )
        yield "data: [DONE]\n\n"

    def _runtime_manifest(self, payload: dict[str, Any], image: str) -> dict[str, Any]:
        manifest = payload.get("runtime_manifest")
        if not isinstance(manifest, dict):
            raise InferenceRuntimeError(
                "runtime manifest missing from staged artifact",
                failure_class="artifact_validation_failure",
                stage="prepare_runtime",
            )
        try:
            create_text_generation_backend(manifest, image=image, allow_fallback=True)
        except ModelBackendError as exc:
            raise InferenceRuntimeError(
                f"runtime manifest invalid: {exc}",
                failure_class="artifact_validation_failure",
                stage="prepare_runtime",
            ) from exc
        return manifest

    def _runtime_manifest_from_runtime(self, runtime: UnifiedRuntimeRecord) -> dict[str, Any]:
        manifest = runtime.metadata.get("runtime_manifest")
        if not isinstance(manifest, dict):
            raise InferenceRuntimeError(
                "runtime manifest missing from runtime state",
                failure_class="artifact_validation_failure",
                stage="invoke_inference",
            )
        return manifest


class ProcessInferenceBackend(InferenceBackend):
    def __init__(
        self,
        *,
        backend_name: str = "process-local-runtime",
        health_timeout_seconds: float = 10.0,
        fallback_backend: InferenceBackend | None = None,
    ) -> None:
        self.backend_name = backend_name
        self.health_timeout_seconds = health_timeout_seconds
        self.fallback_backend = fallback_backend

    def start_runtime(
        self,
        runtime: UnifiedRuntimeRecord,
        artifact: ArtifactBundle,
        on_started: Callable[[], None] | None = None,
    ) -> UnifiedRuntimeRecord:
        try:
            return self._start_process_runtime(runtime, artifact, on_started)
        except PermissionError as exc:
            return self._start_fallback_runtime(runtime, artifact, reason=str(exc))
        except InferenceRuntimeError as exc:
            if exc.stage not in {"start_inference_backend", "health_check"}:
                raise
            return self._start_fallback_runtime(runtime, artifact, reason=str(exc))

    def _start_fallback_runtime(
        self,
        runtime: UnifiedRuntimeRecord,
        artifact: ArtifactBundle,
        *,
        reason: str,
    ) -> UnifiedRuntimeRecord:
        if self.fallback_backend is None:
            raise InferenceRuntimeError(
                reason,
                failure_class="runtime_start_failure",
                stage="start_inference_backend",
            )
        if runtime.process_id is not None:
            _terminate_pid(runtime.process_id)
        runtime = runtime.model_copy(update={"process_id": None, "runtime_url": None})
        fallback_runtime = self.fallback_backend.start_runtime(runtime, artifact)
        return fallback_runtime.model_copy(update={
            "backend_name": "fallback-local-artifact-backend",
            "runtime_mode": "fallback",
            "metadata": {
                **fallback_runtime.metadata,
                "fallback_reason": reason,
            },
            "updated_at": utcnow(),
        })

    def _start_process_runtime(
        self,
        runtime: UnifiedRuntimeRecord,
        artifact: ArtifactBundle,
        on_started: Callable[[], None] | None = None,
    ) -> UnifiedRuntimeRecord:
        if runtime.runtime_dir is None:
            raise InferenceRuntimeError(
                "runtime directory missing before start",
                failure_class="runtime_start_failure",
                stage="start_inference_backend",
            )
        existing_pid = runtime.process_id
        if existing_pid is not None and _pid_alive(existing_pid):
            return runtime.model_copy(update={
                "backend_name": self.backend_name,
                "metadata": {
                    **runtime.metadata,
                    "backend_started": True,
                    "reused_process": True,
                },
                "updated_at": utcnow(),
            })

        runtime_dir = Path(runtime.runtime_dir)
        runtime_dir.mkdir(parents=True, exist_ok=True)
        payload_path = runtime_dir / "artifact-payload.json"
        payload_path.write_text(json.dumps(artifact.payload, sort_keys=True), encoding="utf-8")

        port = _choose_free_port()
        runtime_url = f"http://{_docker_host()}:{port}"
        command = [
            sys.executable,
            "-m",
            "greencompute_node_agent.runtime_server",
            "--port",
            str(port),
            "--deployment-id",
            runtime.deployment_id,
            "--hotkey",
            runtime.hotkey,
            "--image",
            artifact.image,
            "--payload-path",
            str(payload_path),
        ]
        process = subprocess.Popen(  # noqa: S603
            command,
            cwd=str(runtime_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        model_identifier = str(artifact.payload.get("runtime_manifest", {}).get("model_identifier") or artifact.image)
        runtime = runtime.model_copy(update={
            "process_id": process.pid,
            "runtime_url": runtime_url,
            "backend_name": self.backend_name,
            "runtime_mode": "process",
            "model_identifier": model_identifier,
            "metadata": {
                **runtime.metadata,
                "backend_started": True,
                "payload_path": str(payload_path),
                "runtime_command": command,
                "runtime_port": port,
                "runtime_manifest": artifact.payload.get("runtime_manifest", {}),
            },
            "updated_at": utcnow(),
        })
        _notify(on_started)
        self._wait_for_health(runtime)
        return runtime

    def stop_runtime(self, runtime: UnifiedRuntimeRecord) -> UnifiedRuntimeRecord:
        if runtime.runtime_mode == "fallback" and self.fallback_backend is not None:
            stopped = self.fallback_backend.stop_runtime(runtime)
            return stopped.model_copy(update={
                "backend_name": runtime.backend_name,
                "updated_at": utcnow(),
            })
        if runtime.process_id is not None:
            _terminate_pid(runtime.process_id)
        return runtime.model_copy(update={
            "metadata": {
                **runtime.metadata,
                "backend_started": False,
                "terminated_at": utcnow().isoformat(),
            },
            "process_id": None,
            "runtime_url": None,
            "updated_at": utcnow(),
        })

    def health(self, runtime: UnifiedRuntimeRecord) -> dict[str, Any]:
        if runtime.runtime_mode == "fallback" and self.fallback_backend is not None:
            return self.fallback_backend.health(runtime)
        return self._request_json(runtime, "/healthz", None, failure_class="health_check_failure")

    def invoke(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        if runtime.runtime_mode == "fallback" and self.fallback_backend is not None:
            return self.fallback_backend.invoke(runtime, payload)
        response_payload = self._request_json(
            runtime,
            "/v1/chat/completions",
            payload.model_dump(mode="json"),
            failure_class="inference_execution_failure",
        )
        return ChatCompletionResponse(**response_payload)

    def stream(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> Iterator[str]:
        if runtime.runtime_mode == "fallback" and self.fallback_backend is not None:
            yield from self.fallback_backend.stream(runtime, payload)
            return
        if runtime.runtime_url is None:
            raise InferenceRuntimeError(
                "runtime URL missing during stream invoke",
                failure_class="inference_execution_failure",
                stage="stream_inference",
            )
        target = f"{runtime.runtime_url}/v1/chat/completions"
        body = json.dumps(payload.model_dump(mode="json")).encode()
        req = request.Request(target, data=body, method="POST")
        req.add_header("content-type", "application/json")
        try:
            with request.urlopen(req, timeout=5.0) as response:  # noqa: S310
                while True:
                    line = response.readline()
                    if not line:
                        break
                    yield line.decode()
        except (HTTPError, URLError, TimeoutError) as exc:
            raise InferenceRuntimeError(
                f"runtime stream request failed: {exc}",
                failure_class="inference_execution_failure",
                stage="stream_inference",
            ) from exc

    def _wait_for_health(self, runtime: UnifiedRuntimeRecord) -> None:
        deadline = time.time() + self.health_timeout_seconds
        last_error: str | None = None
        while time.time() < deadline:
            try:
                payload = self._request_json(runtime, "/healthz", None, failure_class="health_check_failure")
                if payload.get("status") == "ok":
                    return
            except InferenceRuntimeError as exc:
                last_error = str(exc)
            time.sleep(0.2)
        raise InferenceRuntimeError(
            f"runtime health check timed out: {last_error or 'no health response'}",
            failure_class="health_check_failure",
            stage="health_check",
        )

    def _request_json(
        self,
        runtime: UnifiedRuntimeRecord,
        path: str,
        payload: dict[str, Any] | None,
        *,
        failure_class: str,
    ) -> dict[str, Any]:
        if runtime.runtime_url is None:
            raise InferenceRuntimeError(
                "runtime URL missing",
                failure_class=failure_class,
                stage="health_check" if path == "/healthz" else "invoke_inference",
            )
        target = f"{runtime.runtime_url}{path}"
        encoded = None if payload is None else json.dumps(payload).encode()
        req = request.Request(target, data=encoded, method="GET" if encoded is None else "POST")
        if encoded is not None:
            req.add_header("content-type", "application/json")
        try:
            with request.urlopen(req, timeout=5.0) as response:  # noqa: S310
                return json.loads(response.read().decode())
        except (OSError, HTTPException, json.JSONDecodeError) as exc:
            raise InferenceRuntimeError(
                f"runtime request failed for {path}: {exc}",
                failure_class=failure_class,
                stage="health_check" if path == "/healthz" else "invoke_inference",
            ) from exc


_VLLM_CU130_IMAGE = "vllm/vllm-openai:v0.19.1-cu130-ubuntu2404"
_VLLM_CU12_IMAGE = "vllm/vllm-openai:v0.8.5"


def _auto_select_vllm_image() -> str:
    """Pick a vLLM image based on this host's GPU arch + NVIDIA driver.

    Compute capability decides FIRST — the cu130 image simply doesn't ship
    kernels for every arch — then the driver breaks the tie where both
    images have kernels:
      - sm_120 (RTX 5090 / Blackwell) → cu130 image (mandatory; the cu12
        image has no Blackwell kernels). Driver MUST be >= 580.
      - pre-Ada, sm < 8.9 (Ampere A4000/A100, Turing, …) → cu12 image
        REGARDLESS of driver: the cu130 image has no sm_8x kernels →
        cudaErrorNoKernelImageForDevice at startup (proven on the A4000 box,
        sm_86 + driver 580; v0.8.5 is its verified-working image). A new
        driver runs an old CUDA image fine — error 804 is only the
        old-driver/new-CUDA direction.
      - sm_89 (RTX 4090 / Ada) → driver-aware:
          driver >= 580 → cu130 image (has sm_89 kernels; proven on .12)
          driver  < 580 → cu12 image (avoids the 'forward compatibility on
            non supported HW' error 804)

    Mixed pre-Ada + Blackwell hosts are unsupported (no single image covers
    both); Blackwell wins since cu12 cannot run there at all.

    Falls back to cu130 if nvidia-smi isn't available — gives a clear
    signal at container start instead of silently picking wrong.
    """
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return _VLLM_CU130_IMAGE
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return _VLLM_CU130_IMAGE

    return _pick_vllm_image(out)


def _pick_vllm_image(nvidia_smi_csv: str) -> str:
    """Pure decision core of _auto_select_vllm_image — split out so the
    arch/driver matrix is unit-testable without nvidia-smi."""
    max_compute = 0.0
    min_compute = 999.0
    min_driver_major = 9999
    for line in nvidia_smi_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            cc = float(parts[0])
            drv_major = int(parts[1].split(".")[0])
        except (ValueError, IndexError):
            continue
        max_compute = max(max_compute, cc)
        min_compute = min(min_compute, cc)
        min_driver_major = min(min_driver_major, drv_major)

    # sm_120+ (Blackwell, e.g. RTX 5090) → must use cu130
    if max_compute >= 12.0:
        return _VLLM_CU130_IMAGE
    # Any pre-Ada GPU present (sm < 8.9): cu130 has no kernels for it, so
    # the runtime could land on a GPU it cannot execute on. cu12 covers the
    # whole host. min_compute==999.0 means we parsed nothing → fall through.
    if min_compute < 8.9:
        return _VLLM_CU12_IMAGE
    # Ada + older driver → cu12 to avoid error 804
    if min_driver_major < 580 and min_driver_major != 9999:
        return _VLLM_CU12_IMAGE
    return _VLLM_CU130_IMAGE


def resolve_tensor_parallel_size(gpu_count: int, explicit: object = None) -> int:
    """How many GPUs vLLM should shard the model across (--tensor-parallel-size).

    This MUST match the number of GPUs handed to the container. vLLM defaults to
    TP=1, so if we allocate 8 GPUs but never pass the flag, vLLM loads the whole
    model onto ONE card and OOMs on anything that actually needed the other
    seven — the other GPUs sit idle and reserved. That was the behaviour until
    2026-07-13: the allocator reserved N devices but the flag never reached the
    launcher, so every multi-GPU catalog model silently ran single-GPU.

    An explicit override (from workload metadata) wins when it's a sane positive
    int; otherwise we derive it from the allocated device count.

    Note: vLLM requires the model's attention-head count to be divisible by this
    value, so in practice operators should use 1/2/4/8. We pass the operator's
    number through rather than silently rounding — a loud vLLM startup error is
    better than quietly serving on fewer GPUs than were paid for.
    """
    if explicit is not None:
        try:
            value = int(explicit)
            if value >= 1:
                return value
        except (TypeError, ValueError):
            pass
    try:
        return max(1, int(gpu_count))
    except (TypeError, ValueError):
        return 1


def _vllm_image_uses_json_mm_limit(image: str) -> bool:
    """vLLM >=0.10 takes the JSON form for --limit-mm-per-prompt
    (e.g. '{"image": 4}'); 0.x (the cu12 v0.8.5 image) only parses the
    key=value form ('image=4') and crashes on JSON at arg-parse.

    Default to JSON when the version isn't parseable — that matches our cu130
    default and is safe for any current/newer build.
    """
    m = re.search(r"v?(\d+)\.(\d+)", image or "")
    if not m:
        return True
    major, minor = int(m.group(1)), int(m.group(2))
    return (major, minor) >= (0, 10)


# A text model with no context limit set is served at the longest context that
# fits next to its weights, not its native maximum, which often doesn't fit
# (Llama 3.1 8B on a 24 GB card: 128k needs 16 GB of KV cache, ~5 GB is left,
# and vLLM refuses to start). vLLM >= 0.19 does this itself with
# `--max-model-len auto`; older images (the cu12 v0.8.5 one) get a fixed cap.
_LEGACY_TEXT_MAX_MODEL_LEN = 32768


def _vllm_image_auto_fits_context(image: str) -> bool:
    """`--max-model-len auto` (largest context that fits): verified in vLLM
    0.19. Unparseable tags are assumed current, like the default image."""
    m = re.search(r"v?(\d+)\.(\d+)", image or "")
    if not m:
        return True
    return (int(m.group(1)), int(m.group(2))) >= (0, 19)


_ERROR_LINE = re.compile(r"\b([A-Za-z_.]*(?:Error|Exception)): (.+)$")


def _startup_error_summary(logs: str) -> str | None:
    """The line that says why a model server died, e.g. vLLM's "ValueError: To
    serve at least one request ... KV cache ...", rather than the generic
    "Engine core initialization failed" it ends with."""
    for line in logs.splitlines():
        m = _ERROR_LINE.search(line.strip())
        if m and "Engine core initialization failed" not in m.group(2):
            return f"{m.group(1)}: {m.group(2)}"[:500]
    return None


class DockerInferenceBackend(InferenceBackend):
    """Launches inference as a Docker container running vLLM or diffusion server."""

    DIFFUSION_DEFAULT_IMAGE = os.environ.get(
        "GREENCOMPUTE_DIFFUSION_IMAGE",
        "ghcr.io/greencompute110/diffusion:latest",
    )

    def __init__(
        self,
        *,
        backend_name: str = "docker-vllm-backend",
        # Multimodal/vision models (e.g. Qwen2-VL) cold-start much slower than
        # text-only ones — image pull + weight download + a longer torch.compile
        # and a multi-modal warmup pass routinely pushed total startup just past
        # the old 600s ceiling, so every vision placement timed out in
        # _wait_for_health (531 health_check_failures observed, 0 ready replicas).
        # Default to 1200s and allow per-box override for very cold caches.
        health_timeout_seconds: float = float(
            os.getenv("GREENCOMPUTE_VLLM_HEALTH_TIMEOUT_SECONDS", "1200.0")
        ),
        default_image: str | None = None,
        gpu_memory_utilization: float = 0.90,
    ) -> None:
        self.backend_name = backend_name
        self.health_timeout_seconds = health_timeout_seconds
        # Image resolution priority:
        #   1. explicit constructor arg
        #   2. GREENCOMPUTE_VLLM_IMAGE env var (manual override)
        #   3. auto-detection from nvidia-smi (compute_cap + driver_major)
        env_override = os.environ.get("GREENCOMPUTE_VLLM_IMAGE")
        self.default_image = default_image or env_override or _auto_select_vllm_image()
        self.gpu_memory_utilization = gpu_memory_utilization

    @staticmethod
    def _looks_like_vision_model(model_id: str) -> bool:
        """Heuristic for vLLM vision models. Used to set safer defaults."""
        m = model_id.lower()
        markers = ("-vl-", "-vl/", "vl-instruct", "vision-instruct", "-vision-", "vision-chat", "phi-3-vision", "phi-3.5-vision", "llava", "idefics", "cogvlm")
        return any(k in m for k in markers)

    def _is_diffusion(self, artifact: ArtifactBundle) -> bool:
        runtime_manifest = artifact.payload.get("runtime_manifest", {})
        return str(runtime_manifest.get("runtime_kind", "")).lower() == "diffusion"

    def start_runtime(
        self,
        runtime: UnifiedRuntimeRecord,
        artifact: ArtifactBundle,
        on_started: Callable[[], None] | None = None,
    ) -> UnifiedRuntimeRecord:
        model_id = runtime.model_identifier or artifact.image
        port = _choose_free_port()
        container_name = f"greencompute-inf-{runtime.deployment_id[:12]}"
        is_diffusion = self._is_diffusion(artifact)

        # Clean up any stale container from a previous run with the same name.
        # This happens when a prior start_runtime attempt partially succeeded
        # (container created, then terminated or orphaned), leaving Docker
        # with a name collision that blocks the retry. `docker rm -f` is
        # idempotent: no-op if the name isn't present.
        try:
            subprocess.run(  # noqa: S603, S607
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            # Best-effort — if docker is missing or the rm hangs, let the
            # subsequent `docker run` be the authoritative failure.
            pass
        # Image resolution. Diffusion sticks with the workload-supplied image
        # (or DIFFUSION_DEFAULT_IMAGE) since that's protocol-specific.
        # For vLLM, the MINER's locally-auto-picked image (or operator's
        # GREENCOMPUTE_VLLM_IMAGE override) wins over the validator's hint —
        # the miner knows its hardware (driver/compute_cap) and is the only
        # one that can pick a compatible cu130-vs-cu12 build. Falls back to
        # the workload's docker_image only when no local default exists.
        if is_diffusion:
            image = artifact.payload.get("docker_image") or self.DIFFUSION_DEFAULT_IMAGE
        else:
            image = self.default_image or artifact.payload.get("docker_image")

        # Bind the serving port to the host address the node-agent reaches the
        # container on (loopback on a host install, the private Docker bridge
        # gateway when the agent runs in a container) — NOT 0.0.0.0. The bare
        # `{port}:8000` form binds all host interfaces, which publishes vLLM's
        # unauthenticated OpenAI API directly on the box's public NIC and
        # bypasses the :8007 gateway proxy (balance/rate-limit/billing/tenancy).
        # The gateway is the only intended ingress for inference.
        bind_host = _docker_host()
        cmd: list[str] = [
            "docker", "run", "-d",
            "--name", container_name,
            "--shm-size", "8g",
            "-p", f"{bind_host}:{port}:8000",
        ]

        # GPU passthrough — method auto-detected at startup (see gpu_docker.py)
        gpu_devices: list[int] | None = runtime.metadata.get("gpu_devices")
        cmd += gpu_docker_flags(gpu_devices)

        # HuggingFace token resolution. Preference order:
        #   1. user-supplied token on the deployment (artifact.payload.hf_token)
        #      — lets a user deploy a gated model the miner hasn't seen.
        #   2. miner operator's HF_TOKEN / HUGGING_FACE_HUB_TOKEN env — the
        #      default for any model the miner already has access to.
        user_hf_token = artifact.payload.get("hf_token")
        hf_token = (
            user_hf_token
            if isinstance(user_hf_token, str) and user_hf_token.strip()
            else os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
        )
        if hf_token:
            cmd += ["-e", f"HUGGING_FACE_HUB_TOKEN={hf_token}"]
            cmd += ["-e", f"HF_TOKEN={hf_token}"]

        # Mount HuggingFace cache for faster repeated loads
        hf_cache = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        if Path(hf_cache).exists():
            cmd += ["-v", f"{hf_cache}:/root/.cache/huggingface"]

        # Everything appended after this index is server arguments — the
        # distributed rewrite below needs to separate docker flags from them.
        image_index = len(cmd)
        cmd.append(image)

        if is_diffusion:
            # Diffusion server arguments
            cmd += [
                "--model", model_id,
                "--host", "0.0.0.0",
                "--port", "8000",
            ]
            logger.info("starting diffusion container for %s: model=%s image=%s port=%d", runtime.deployment_id, model_id, image, port)
        else:
            # vLLM serve arguments
            cmd += [
                "--model", model_id,
                "--host", "0.0.0.0",
                "--port", "8000",
                "--gpu-memory-utilization", str(self.gpu_memory_utilization),
                # Required by many modern models (Qwen, DeepSeek, InternLM, most vision models)
                # that ship custom modeling code. Harmless for standard Llama/Mistral.
                "--trust-remote-code",
            ]

            # --served-model-name aliases the model so callers can request
            # it under either the HF id (model_id, e.g.
            # "meta-llama/Llama-3.2-1B-Instruct") or the platform slug
            # (workload.name, e.g. "meta-llama-Llama-3.2-1B-Instruct") that
            # the gateway forwards. Without this, vLLM 404s on the slug
            # because it only serves under the HF id.
            runtime_manifest = artifact.payload.get("runtime_manifest", {})
            serve_as = runtime_manifest.get("serve_as_name") if isinstance(runtime_manifest, dict) else None
            served_names = [model_id]
            if isinstance(serve_as, str) and serve_as and serve_as != model_id:
                served_names.append(serve_as)
            cmd += ["--served-model-name", *served_names]

            # Optional: tensor parallel for multi-GPU
            tp_size = artifact.payload.get("tensor_parallel_size")
            if tp_size and int(tp_size) > 1:
                cmd += ["--tensor-parallel-size", str(tp_size)]

            # Max model length — caller can override via artifact payload; otherwise
            # cap vision models at 16384 so KV cache fits on 24GB cards. Qwen2-VL
            # at 32768 fails with "max seq len (32768) larger than KV cache" on
            # RTX 4090/5090. 16k is a reasonable middle ground — fits multi-turn
            # chat with 2-3 uploaded images per turn.
            max_model_len = artifact.payload.get("max_model_len")
            is_vision = self._looks_like_vision_model(model_id)
            if not max_model_len and is_vision:
                max_model_len = 16384
            if not max_model_len:
                max_model_len = "auto" if _vllm_image_auto_fits_context(image) else _LEGACY_TEXT_MAX_MODEL_LEN
            cmd += ["--max-model-len", str(max_model_len)]

            # Multimodal: cap per-prompt media counts so vLLM allocates the right
            # number of image placeholders. Without this, some vLLM versions
            # default to 0 and silently drop image inputs.
            # vLLM 0.x (cu12 v0.8.5): "image=4"; vLLM >=0.10 (cu130): '{"image": 4}'.
            if is_vision:
                if _vllm_image_uses_json_mm_limit(image):
                    cmd += ["--limit-mm-per-prompt", '{"image": 4}']
                else:
                    cmd += ["--limit-mm-per-prompt", "image=4"]

            logger.info("starting vLLM container for %s: model=%s image=%s port=%d vision=%s", runtime.deployment_id, model_id, image, port, is_vision)

        # Distributed replica: this node is one rank of a model served across
        # several boxes. Rewrite the run into its head/worker form (Ray bring-up
        # + cluster wait + serve, or join-and-block). Absent `multi_node` in the
        # payload this is a no-op and the single-node path above is untouched.
        mn_params = parse_multi_node_params(artifact.payload)
        if mn_params is not None:
            problems = validate_params(mn_params)
            if problems:
                raise InferenceRuntimeError(
                    "invalid multi-node topology: " + "; ".join(problems),
                    failure_class="runtime_start_failure",
                    stage="start_inference_backend",
                )
            cmd = build_multi_node_docker_command(
                docker_flags=cmd[:image_index],
                image=image,
                serve_argv=cmd[image_index + 1:],
                params=mn_params,
                vllm_entry=artifact.payload.get("vllm_entry") or DISTRIBUTED_VLLM_ENTRY,
            )
            logger.info(
                "distributed replica %s: role=%s rank=%d/%d head=%s tp=%d pp=%d",
                mn_params.replica_id, mn_params.role, mn_params.rank,
                mn_params.node_count, mn_params.head_host,
                mn_params.tensor_parallel_size, mn_params.pipeline_parallel_size,
            )

        try:
            result = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=600.0,
            )
            if result.returncode != 0:
                # A `docker run` that fails after the container was made (its
                # port couldn't be bound, say) leaves it behind in "Created":
                # 572 of them piled up on one box in three days.
                _remove_container(container_name)
                raise InferenceRuntimeError(
                    f"docker run failed: {result.stderr}",
                    failure_class="runtime_start_failure",
                    stage="start_inference_backend",
                )
            container_id = result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            raise InferenceRuntimeError(
                describe_failure(exc, "docker run"),  # never str(exc): argv holds HF_TOKEN and -e values
                failure_class="runtime_start_failure",
                stage="start_inference_backend",
            ) from exc

        # A worker rank serves no HTTP — it only donates GPUs to the head's Ray
        # cluster. Deliberately leave its runtime_url unset so nothing tries to
        # route or invoke it (the gateway only considers deployments that have
        # an endpoint), and so the HTTP readiness path below is skipped.
        is_worker = mn_params is not None and not mn_params.is_head
        runtime_url = None if is_worker else f"http://{_docker_host()}:{port}"
        extra_meta: dict[str, Any] = {}
        if mn_params is not None:
            extra_meta = {
                WORKER_ROLE_KEY: mn_params.role,
                "multi_node_rank": mn_params.rank,
                "multi_node_replica_id": mn_params.replica_id,
            }
        runtime = runtime.model_copy(update={
            "container_id": container_id,
            "runtime_url": runtime_url,
            "process_id": None,
            "runtime_mode": "docker",
            "backend_name": self.backend_name,
            "model_identifier": model_id,
            "metadata": {
                **runtime.metadata,
                "container_name": container_name,
                "docker_image": image,
                "runtime_port": port,
                "backend_started": True,
                "started_at": utcnow().isoformat(),
                **extra_meta,
            },
            "updated_at": utcnow(),
        })

        if is_worker:
            # Readiness for a worker is 'container still running', i.e. its Ray
            # session joined and hasn't exited. Probing HTTP here would fail
            # every time and tear the rank down, rebuilding the replica forever.
            if not self._wait_for_container_running(runtime):
                self.stop_runtime(runtime)
                raise InferenceRuntimeError(
                    f"multi-node worker rank {mn_params.rank} exited before joining the cluster",
                    failure_class="runtime_start_failure",
                    stage="start_inference_backend",
                )
            return runtime

        # vLLM takes time to load — wait for health. The container is up, so
        # tell the caller: the slow part (weights download + load) starts now.
        _notify(on_started)
        try:
            self._wait_for_health(runtime)
        except Exception:
            # Clean up the container whatever went wrong in the wait: an error
            # the wait didn't expect once left two loaded models running on
            # GPUs with no deployment behind them.
            self.stop_runtime(runtime)
            raise
        self._warm_up(runtime)
        return runtime

    def _warm_up(self, runtime: UnifiedRuntimeRecord) -> None:
        """One tiny completion before the model is reported ready.

        vLLM answers /health as soon as it listens, but the first request to
        a freshly loaded model is slow: 38 seconds on both catalog models on
        4 December 2026, against 0.3 seconds for the second. Reported ready
        before that, a model failed the validator's first probe of it (a 30
        second timeout) every time it started, and made its first customer
        wait. So the slow first request is ours.

        Best effort: whatever goes wrong here (a model with no chat
        template, a timeout), the model is healthy and is reported ready as
        it always was."""
        timeout = float(os.getenv("GREENCOMPUTE_INFERENCE_WARMUP_TIMEOUT_SECONDS", "180"))
        if timeout <= 0:
            return
        started = time.time()
        try:
            with request.urlopen(f"{runtime.runtime_url}/v1/models", timeout=10.0) as resp:  # noqa: S310
                models = (json.loads(resp.read()) or {}).get("data") or []
            body = json.dumps({
                "model": models[0]["id"],
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1,
            }).encode()
            req = request.Request(  # noqa: S310
                f"{runtime.runtime_url}/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            with request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                resp.read()
            logger.info("vLLM warmed up for %s in %.0fs", runtime.deployment_id, time.time() - started)
        except Exception as exc:  # noqa: BLE001 - never fail a healthy model over its warm-up
            logger.warning("vLLM warm-up for %s did not finish after %.0fs (%s); reporting it ready as it is",
                           runtime.deployment_id, time.time() - started, str(exc) or type(exc).__name__)

    def _container_running(self, container_id: str | None) -> bool:
        if not container_id:
            return False
        try:
            result = subprocess.run(  # noqa: S603
                ["docker", "inspect", "-f", "{{.State.Running}}", container_id],  # noqa: S607
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return False
        return result.returncode == 0 and result.stdout.strip().lower() == "true"

    def _wait_for_container_running(
        self, runtime: UnifiedRuntimeRecord, *, attempts: int = 6, delay: float = 5.0
    ) -> bool:
        """A worker joins its head's cluster in the background; give it a few
        seconds to either settle or crash out."""
        for attempt in range(attempts):
            if self._container_running(runtime.container_id):
                return True
            if attempt < attempts - 1:
                time.sleep(delay)
        return False

    def stop_runtime(self, runtime: UnifiedRuntimeRecord) -> UnifiedRuntimeRecord:
        if runtime.container_id:
            try:
                subprocess.run(  # noqa: S603
                    ["docker", "rm", "-f", runtime.container_id],  # noqa: S607
                    capture_output=True,
                    timeout=30.0,
                )
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        return runtime.model_copy(update={
            "container_id": None,
            "runtime_url": None,
            "metadata": {
                **runtime.metadata,
                "backend_started": False,
                "terminated_at": utcnow().isoformat(),
            },
            "updated_at": utcnow(),
        })

    def health(self, runtime: UnifiedRuntimeRecord, timeout: float = 5.0) -> dict[str, Any]:
        # A worker rank has no HTTP endpoint by design; its liveness is whether
        # its container (and so its Ray session) is still up.
        if is_worker_runtime(runtime.metadata):
            return worker_health(
                self._container_running(runtime.container_id), self.backend_name
            )
        if runtime.runtime_url is None:
            return {"status": "not_started", "healthy": False}
        try:
            target = f"{runtime.runtime_url}/health"
            req = request.Request(target, method="GET")
            with request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                return {"status": "ok", "healthy": True, "backend": self.backend_name}
        except HTTPError:
            return {"status": "unhealthy", "healthy": False}  # it answered: an error (a dead engine is a 5xx)
        except (URLError, TimeoutError) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            if not isinstance(reason, TimeoutError):
                return {"status": "unhealthy", "healthy": False}  # refused: nothing listening
            # Connected but slow to answer: vLLM's event loop is busy (a huge
            # prompt, images). Busy, not down, unless its container is gone.
            if self._container_gone(runtime.container_id):
                return {"status": "unhealthy", "healthy": False}
            return {"status": "busy", "healthy": False, "busy": True}

    @staticmethod
    def _container_gone(container_id: str | None) -> bool:
        """True only when docker says the container isn't running (or isn't
        there); a docker that can't be asked doesn't make a model down."""
        if not container_id:
            return False
        try:
            result = subprocess.run(  # noqa: S603
                ["docker", "inspect", "-f", "{{.State.Running}}", container_id],  # noqa: S607
                capture_output=True, text=True, timeout=5.0, check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return False
        if result.returncode == 0:
            return result.stdout.strip().lower() == "false"
        return "no such" in (result.stderr or "").lower()

    def invoke(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        if is_worker_runtime(runtime.metadata):
            # Only the head rank serves. Reaching here means something routed
            # around the endpoint filter — fail loudly rather than hang.
            raise InferenceRuntimeError(
                "cannot invoke a multi-node worker rank — route to the head",
                failure_class="inference_execution_failure",
                stage="invoke_inference",
            )
        if runtime.runtime_url is None:
            raise InferenceRuntimeError(
                "runtime URL missing",
                failure_class="inference_execution_failure",
                stage="invoke_inference",
            )
        target = f"{runtime.runtime_url}/v1/chat/completions"
        body = json.dumps(payload.model_dump(mode="json")).encode()
        req = request.Request(target, data=body, method="POST")
        req.add_header("content-type", "application/json")
        try:
            with request.urlopen(req, timeout=60.0) as resp:  # noqa: S310
                data = json.loads(resp.read().decode())
            # vLLM returns OpenAI-compatible response — extract content + usage
            content = ""
            choices = data.get("choices", [])
            if choices:
                message = choices[0].get("message", {})
                content = message.get("content", "")
            # Preserve vLLM's `usage` block so the gateway can charge per-token.
            # vLLM emits {"prompt_tokens": N, "completion_tokens": M, "total_tokens": K}.
            usage_raw = data.get("usage") or {}
            usage = None
            if isinstance(usage_raw, dict):
                from greencompute_protocol import ChatCompletionUsage
                usage = ChatCompletionUsage(
                    prompt_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
                    total_tokens=int(usage_raw.get("total_tokens", 0) or 0),
                )
            return ChatCompletionResponse(
                model=data.get("model", payload.model),
                content=content,
                deployment_id=runtime.deployment_id,
                routed_hotkey=runtime.hotkey,
                usage=usage,
            )
        except HTTPError as exc:
            raise _model_server_error(exc, "invoke_inference") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise InferenceRuntimeError(
                f"inference request failed: {exc}",
                failure_class="inference_execution_failure",
                stage="invoke_inference",
            ) from exc

    def stream(
        self,
        runtime: UnifiedRuntimeRecord,
        payload: ChatCompletionRequest,
    ) -> Iterator[str]:
        if runtime.runtime_url is None:
            raise InferenceRuntimeError(
                "runtime URL missing during stream",
                failure_class="inference_execution_failure",
                stage="stream_inference",
            )
        target = f"{runtime.runtime_url}/v1/chat/completions"
        stream_payload = payload.model_dump(mode="json")
        stream_payload["stream"] = True
        # Ask vLLM to emit a final usage chunk (OpenAI-style) so the gateway
        # can meter streaming calls. Respects any user-supplied override.
        existing_opts = stream_payload.get("stream_options")
        if not isinstance(existing_opts, dict):
            existing_opts = {}
        existing_opts.setdefault("include_usage", True)
        stream_payload["stream_options"] = existing_opts
        body = json.dumps(stream_payload).encode()
        req = request.Request(target, data=body, method="POST")
        req.add_header("content-type", "application/json")
        try:
            with request.urlopen(req, timeout=60.0) as resp:  # noqa: S310
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    yield line.decode()
        except HTTPError as exc:
            raise _model_server_error(exc, "stream_inference") from exc
        except (URLError, TimeoutError) as exc:
            raise InferenceRuntimeError(
                f"stream request failed: {exc}",
                failure_class="inference_execution_failure",
                stage="stream_inference",
            ) from exc

    def _wait_for_health(self, runtime: UnifiedRuntimeRecord) -> None:
        """Wait for vLLM to become healthy. Model loading can take minutes."""
        deadline = time.time() + self.health_timeout_seconds
        last_error: str | None = None
        check_interval = 2.0  # vLLM takes a while, no need to poll fast
        while time.time() < deadline:
            # First check container is still running
            if runtime.container_id:
                try:
                    result = subprocess.run(  # noqa: S603
                        ["docker", "inspect", "--format", "{{.State.Status}}", runtime.container_id],  # noqa: S607
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                    )
                    if result.returncode == 0 and result.stdout.strip() == "exited":
                        # Grab a generous window so we catch both the top of
                        # the traceback (the actual exception type + message)
                        # and the final stack frames. vLLM prints lots of
                        # warnings before crashing, and Python tracebacks can
                        # be 40+ lines each.
                        logs = subprocess.run(  # noqa: S603
                            ["docker", "logs", "--tail", "200", runtime.container_id],  # noqa: S607
                            capture_output=True,
                            text=True,
                            timeout=10.0,
                        )
                        # Merge stderr + stdout — model wrappers vary on which
                        # stream they print the error to.
                        combined = (logs.stdout or "") + (logs.stderr or "")
                        summary = _startup_error_summary(combined)
                        # Lead with the reason; keep the full tail below it.
                        raise InferenceRuntimeError(
                            f"container exited prematurely{': ' + summary if summary else ''}\n"
                            f"{combined.strip() or '<no output>'}",
                            failure_class="runtime_start_failure",
                            stage="health_check",
                        )
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    pass
            # Then check HTTP health
            try:
                target = f"{runtime.runtime_url}/health"
                req = request.Request(target, method="GET")
                with request.urlopen(req, timeout=5.0) as resp:  # noqa: S310
                    if resp.status == 200:
                        logger.info("vLLM healthy for %s after %.0fs", runtime.deployment_id, time.time() - (deadline - self.health_timeout_seconds))
                        return
            except (OSError, HTTPException) as exc:
                # Not serving yet, whatever shape that takes. Where the port is
                # published on loopback (an agent on the host's network), a
                # connection is accepted and then reset until the server
                # listens: a ConnectionResetError from the read, which urllib
                # does not wrap. It once escaped this wait and failed every
                # model start two seconds in.
                last_error = str(exc) or type(exc).__name__
            time.sleep(check_interval)
        # Timeout with the container still running (the common slow-OOM / wedged
        # -load case) — the exited-path logs grab above never fired, so the
        # operator would otherwise get only a bare 'timed out'. Best-effort grab
        # the tail so the failure report carries the real cause. Time-boxed and
        # wrapped so it can never block or change control flow.
        tail = ""
        if runtime.container_id:
            try:
                logs = subprocess.run(  # noqa: S603
                    ["docker", "logs", "--tail", "200", runtime.container_id],  # noqa: S607
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )
                tail = ((logs.stdout or "") + (logs.stderr or "")).strip()
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        raise InferenceRuntimeError(
            f"vLLM health check timed out after {self.health_timeout_seconds}s: {last_error or 'no response'}"
            + (f"\n--- container logs (tail 200) ---\n{tail}" if tail else ""),
            failure_class="health_check_failure",
            stage="health_check",
        )


class StagedArtifactStore:
    def __init__(self, artifact_cache_dir: str) -> None:
        self.cache_dir = Path(artifact_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def stage_artifact(
        self,
        *,
        deployment_id: str,
        build_id: str,
        image: str,
        artifact_uri: str,
        artifact_digest: str,
        registry_manifest_uri: str | None,
        context_manifest_uri: str | None,
        dockerfile_path: str | None,
        payload: dict[str, Any],
    ) -> ArtifactBundle:
        if not artifact_uri:
            raise InferenceRuntimeError(
                "published build artifact_uri is missing",
                failure_class="artifact_fetch_failure",
                stage="pull_artifact",
            )
        if not artifact_digest:
            raise InferenceRuntimeError(
                "published build artifact_digest is missing",
                failure_class="artifact_validation_failure",
                stage="pull_artifact",
            )
        artifact_path = self.cache_dir / f"{deployment_id}.artifact.json"
        artifact_body = {
            "build_id": build_id,
            "image": image,
            "artifact_uri": artifact_uri,
            "artifact_digest": artifact_digest,
            "registry_manifest_uri": registry_manifest_uri,
            "context_manifest_uri": context_manifest_uri,
            "dockerfile_path": dockerfile_path,
            "payload": payload,
            "staged_at": utcnow().isoformat(),
        }
        artifact_path.write_text(json.dumps(artifact_body, sort_keys=True), encoding="utf-8")
        return ArtifactBundle(
            build_id=build_id,
            image=image,
            artifact_uri=artifact_uri,
            artifact_digest=artifact_digest,
            registry_manifest_uri=registry_manifest_uri,
            context_manifest_uri=context_manifest_uri,
            dockerfile_path=dockerfile_path,
            staged_artifact_path=str(artifact_path),
            payload=payload,
        )

    def load_staged_artifact(self, staged_artifact_path: str) -> ArtifactBundle:
        artifact_path = Path(staged_artifact_path)
        if not artifact_path.exists():
            raise InferenceRuntimeError(
                f"staged artifact missing: {staged_artifact_path}",
                failure_class="artifact_fetch_failure",
                stage="pull_artifact",
            )
        body = json.loads(artifact_path.read_text(encoding="utf-8"))
        digest = body.get("artifact_digest")
        if not isinstance(digest, str) or not digest.startswith("sha256:"):
            raise InferenceRuntimeError(
                "staged artifact digest is invalid",
                failure_class="artifact_validation_failure",
                stage="pull_artifact",
            )
        return ArtifactBundle(**body, staged_artifact_path=str(artifact_path))

    def delete_staged_artifact(self, staged_artifact_path: str | None) -> None:
        if not staged_artifact_path:
            return
        artifact_path = Path(staged_artifact_path)
        if artifact_path.exists():
            artifact_path.unlink()

    def runtime_dir(self, deployment_id: str) -> str:
        runtime_dir = self.cache_dir / f"{deployment_id}.runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        return str(runtime_dir)

    def delete_runtime_dir(self, runtime_dir: str | None) -> None:
        if not runtime_dir:
            return
        runtime_path = Path(runtime_dir)
        if not runtime_path.exists():
            return
        for child in runtime_path.glob("**/*"):
            if child.is_file():
                child.unlink()
        for child in sorted(runtime_path.glob("**/*"), reverse=True):
            if child.is_dir():
                child.rmdir()
        runtime_path.rmdir()

    def cache_state(self) -> dict[str, object]:
        staged_artifacts = sorted(self.cache_dir.glob("*.json"))
        runtime_dirs = sorted(path for path in self.cache_dir.glob("*.runtime") if path.is_dir())
        total_bytes = 0
        for artifact in staged_artifacts:
            total_bytes += artifact.stat().st_size
        for rd in runtime_dirs:
            for child in rd.glob("**/*"):
                if child.is_file():
                    total_bytes += child.stat().st_size
        return {
            "cache_dir": str(self.cache_dir),
            "staged_artifact_count": len(staged_artifacts),
            "runtime_dir_count": len(runtime_dirs),
            "total_bytes": total_bytes,
            "staged_artifacts": [artifact.name for artifact in staged_artifacts],
            "runtime_dirs": [rd.name for rd in runtime_dirs],
        }

    def evict_stale_cache(self, active_deployment_ids: set[str]) -> dict[str, object]:
        evicted_artifacts: list[str] = []
        evicted_runtime_dirs: list[str] = []
        for artifact in sorted(self.cache_dir.glob("*.artifact.json")):
            deployment_id = artifact.name.removesuffix(".artifact.json")
            if deployment_id in active_deployment_ids:
                continue
            artifact.unlink()
            evicted_artifacts.append(artifact.name)
        for rd in sorted(path for path in self.cache_dir.glob("*.runtime") if path.is_dir()):
            deployment_id = rd.name.removesuffix(".runtime")
            if deployment_id in active_deployment_ids:
                continue
            self.delete_runtime_dir(str(rd))
            evicted_runtime_dirs.append(rd.name)
        return {
            "evicted_artifacts": evicted_artifacts,
            "evicted_runtime_dirs": evicted_runtime_dirs,
            "evicted_artifact_count": len(evicted_artifacts),
            "evicted_runtime_dir_count": len(evicted_runtime_dirs),
        }


def _remove_container(name: str) -> None:
    """Remove a container by name if it exists; never raises."""
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True, timeout=30.0)  # noqa: S603, S607
    except (OSError, subprocess.SubprocessError):
        logger.warning("could not remove container %s", name)


def _docker_host() -> str:
    """Return the host IP to reach sibling Docker containers.

    When the node-agent itself runs inside Docker (via docker-compose with the
    Docker socket mounted), ports mapped with ``-p HOST_PORT:CONTAINER_PORT``
    are reachable on the **host** network, not on 127.0.0.1 inside the
    node-agent container.  We resolve this by reading the default gateway from
    /proc/net/route (the Docker bridge gateway) which points back to the host.

    Not so when the agent's container shares the host's network
    (``network_mode: host``): then its default gateway is the LAN's router,
    an address this machine doesn't have, and ``docker run -p <router>:…``
    fails with "cannot assign requested address" (no model could start on the
    RTX 5090 box from 17 November to 4 December 2026). There the host's own
    interfaces are visible (``docker0`` among them) and sibling containers'
    ports are on loopback. ``GREENCOMPUTE_INFERENCE_BIND_HOST`` says it
    outright for a setup this can't guess.
    """
    override = os.getenv("GREENCOMPUTE_INFERENCE_BIND_HOST", "").strip()
    if override:
        return override
    if not Path("/.dockerenv").exists():
        return "127.0.0.1"
    if Path("/sys/class/net/docker0").exists():
        return "127.0.0.1"
    try:
        with open("/proc/net/route") as f:
            for line in f:
                fields = line.strip().split()
                if fields[1] == "00000000":  # default route
                    # Gateway is a hex 32-bit int in host (little-endian) byte order
                    gw_hex = fields[2]
                    gw_ip = ".".join(str(int(gw_hex[i : i + 2], 16)) for i in range(6, -1, -2))
                    return gw_ip
    except (OSError, IndexError, ValueError):
        pass
    return "172.17.0.1"  # common Docker bridge gateway fallback


def _choose_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        Path(f"/proc/{pid}").stat()
        return True
    except FileNotFoundError:
        return False


def _terminate_pid(pid: int) -> None:
    if pid <= 0:
        return
    try:
        process = subprocess.Popen(  # noqa: S603
            ["kill", "-TERM", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        process.wait(timeout=2.0)
    except Exception:  # noqa: BLE001
        return
