"""A failed `docker run` never puts its command line in the error text: its
argv holds every `-e VAR=value` (the renter's environment and secrets,
HF_TOKEN, AUTHORIZED_KEYS), and the text becomes the deployment's last_error,
event and webhook (external review, Nov 2026: a first pull of a large image
can pass the 600 s timeout, and str(TimeoutExpired) is the whole argv)."""
import subprocess
from types import SimpleNamespace

import pytest

from greencompute_node_agent.domain import inference, pod
from greencompute_node_agent.domain.inference import ArtifactBundle, DockerInferenceBackend, InferenceRuntimeError
from greencompute_node_agent.domain.pod import PodError, ProcessPodBackend
from greencompute_node_agent.domain.subprocess_errors import describe_failure
from greencompute_protocol import UnifiedRuntimeRecord, WorkloadKind, WorkloadSpec

SECRET = "hf_live_TOPSECRET_9f8e7d"


def _timeout_on_run(module):
    def run(cmd, *a, **k):
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, k.get("timeout", 600))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    return run


def test_a_pod_whose_docker_run_times_out_says_so_without_its_env(monkeypatch):
    monkeypatch.setattr(pod.subprocess, "run", _timeout_on_run(pod))
    monkeypatch.setattr(pod, "gpu_docker_flags", lambda devices: [])
    runtime = UnifiedRuntimeRecord(deployment_id="d1", workload_id="w1", hotkey="h", node_id="n",
                                   workload_kind=WorkloadKind.POD,
                                   metadata={"env_vars": {"HF_TOKEN": SECRET}, "ssh_public_keys": ["ssh-ed25519 AAAA"]})
    with pytest.raises(PodError) as exc:
        ProcessPodBackend().start_pod(runtime, WorkloadSpec(name="job", image="pytorch", kind="pod"))
    assert str(exc.value) == "docker run timed out after 600s"
    assert SECRET not in str(exc.value) and "AUTHORIZED_KEYS" not in str(exc.value)


def test_a_model_whose_docker_run_times_out_says_so_without_its_token(monkeypatch):
    monkeypatch.setattr(inference.subprocess, "run", _timeout_on_run(inference))
    monkeypatch.setattr(inference, "gpu_docker_flags", lambda devices: [])
    backend = DockerInferenceBackend(default_image="vllm/vllm-openai:v0.19.1-cu130-ubuntu2404")
    artifact = ArtifactBundle(build_id="b", image="vllm", artifact_uri="x", artifact_digest="x",
                              staged_artifact_path="/tmp", payload={"hf_token": SECRET})
    runtime = UnifiedRuntimeRecord(deployment_id="d1", workload_id="w1", hotkey="h", node_id="n",
                                   workload_kind=WorkloadKind.INFERENCE, model_identifier="Qwen/Qwen2.5-7B-Instruct")
    with pytest.raises(InferenceRuntimeError) as exc:
        backend.start_runtime(runtime, artifact)
    assert "timed out after 600s" in str(exc.value) and SECRET not in str(exc.value)


def test_the_text_is_what_failed_and_stderr_never_argv():
    argv = ["docker", "run", "-e", f"HF_TOKEN={SECRET}", "img"]
    assert describe_failure(subprocess.TimeoutExpired(argv, 600.0), "docker run") == "docker run timed out after 600s"
    failed = subprocess.CalledProcessError(125, argv, stderr=b"no space left on device\n")
    assert describe_failure(failed, "docker run") == "docker run failed with exit status 125: no space left on device"
    missing = FileNotFoundError(2, "No such file or directory", "docker")
    assert describe_failure(missing, "docker run") == "docker run: docker not found"
    for exc in (subprocess.TimeoutExpired(argv, 1), failed, missing):
        assert SECRET not in describe_failure(exc, "docker run")
