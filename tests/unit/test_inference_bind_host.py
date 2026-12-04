"""The host address a model container's port is bound to, and reached on.

4 December 2026: on the RTX 5090 box the agent runs with the host's network
(`network_mode: host`). It took the default gateway for "the host", as it is
on a Docker bridge; there it is the LAN's router, so every model start failed
with "failed to bind host port 172.16.103.1:…: cannot assign requested
address", 520 times in three days, and the catalog had nowhere to run.
"""
import pytest

from greencompute_node_agent.domain import inference

# /proc/net/route: Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT
ROUTE_HEAD = "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
BRIDGE = ROUTE_HEAD + "eth0\t00000000\t010012AC\t0003\t0\t0\t0\t00000000\t0\t0\t0\n"        # via 172.18.0.1
HOST_LAN = ROUTE_HEAD + "enp34s0f0\t00000000\t016710AC\t0003\t0\t0\t0\t00000000\t0\t0\t0\n"  # via 172.16.103.1


@pytest.fixture()
def box(monkeypatch, tmp_path):
    """Says what the agent sees: whether it is in a container, whether the
    host's `docker0` is visible, and its routing table."""
    def setup(*, in_docker, sees_docker0, routes=BRIDGE, override=None):
        route_file = tmp_path / "route"
        route_file.write_text(routes)
        present = {"/.dockerenv": in_docker, "/sys/class/net/docker0": sees_docker0}

        class FakePath:
            def __init__(self, path):
                self.path = str(path)

            def exists(self):
                return present[self.path]

        real_open = open
        monkeypatch.setattr(inference, "Path", FakePath)
        monkeypatch.setattr("builtins.open", lambda path, *a, **k: real_open(
            route_file if path == "/proc/net/route" else path, *a, **k))
        if override is None:
            monkeypatch.delenv("GREENCOMPUTE_INFERENCE_BIND_HOST", raising=False)
        else:
            monkeypatch.setenv("GREENCOMPUTE_INFERENCE_BIND_HOST", override)
        return inference._docker_host()

    return setup


def test_an_agent_on_the_host_uses_loopback(box):
    assert box(in_docker=False, sees_docker0=True, routes=HOST_LAN) == "127.0.0.1"


def test_an_agent_on_a_docker_bridge_uses_the_bridge_gateway(box):
    assert box(in_docker=True, sees_docker0=False, routes=BRIDGE) == "172.18.0.1"


def test_an_agent_in_a_container_with_the_hosts_network_uses_loopback_not_the_router(box):
    assert box(in_docker=True, sees_docker0=True, routes=HOST_LAN) == "127.0.0.1"


def test_the_address_can_be_set_outright(box):
    assert box(in_docker=True, sees_docker0=False, routes=BRIDGE, override=" 10.1.2.3 ") == "10.1.2.3"
    assert box(in_docker=True, sees_docker0=True, routes=HOST_LAN, override="") == "127.0.0.1"


# ---------------------------------------------------------------- waiting for the model to answer

def test_a_reset_connection_while_the_model_starts_is_not_a_failure(monkeypatch):
    """With the port published on loopback, a connection made before the
    server listens is accepted and then reset. That is "not ready yet": the
    wait goes on until the model answers."""
    from http.client import RemoteDisconnected

    from greencompute_node_agent.domain.inference import DockerInferenceBackend
    from greencompute_protocol import UnifiedRuntimeRecord, WorkloadKind

    answers = [ConnectionResetError(104, "Connection reset by peer"), RemoteDisconnected("closed"),
               ConnectionRefusedError(111, "refused"), TimeoutError("timed out"), "ok"]
    calls = []

    class Healthy:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return Healthy()

    monkeypatch.setattr(inference.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(inference.time, "sleep", lambda s: None)
    backend = DockerInferenceBackend(default_image="vllm", health_timeout_seconds=60.0)
    runtime = UnifiedRuntimeRecord(deployment_id="d1", workload_id="w1", hotkey="h", node_id="n",
                                   workload_kind=WorkloadKind.INFERENCE, model_identifier="m",
                                   runtime_url="http://127.0.0.1:18649")
    backend._wait_for_health(runtime)
    assert calls == ["http://127.0.0.1:18649/health"] * 5


def _start(monkeypatch, run):
    from greencompute_node_agent.domain.inference import ArtifactBundle, DockerInferenceBackend
    from greencompute_protocol import UnifiedRuntimeRecord, WorkloadKind

    monkeypatch.setattr(inference.subprocess, "run", run)
    monkeypatch.setattr(inference, "gpu_docker_flags", lambda devices: [])
    monkeypatch.setattr(inference.time, "sleep", lambda s: None)
    backend = DockerInferenceBackend(default_image="vllm", health_timeout_seconds=60.0)
    runtime = UnifiedRuntimeRecord(deployment_id="d1", workload_id="w1", hotkey="h", node_id="n",
                                   workload_kind=WorkloadKind.INFERENCE, model_identifier="m")
    artifact = ArtifactBundle(build_id="b", image="vllm", artifact_uri="x", artifact_digest="x",
                              staged_artifact_path="/tmp", payload={})
    return backend, runtime, artifact


def test_a_container_whose_start_failed_is_removed(monkeypatch):
    """`docker run` that fails after making the container leaves it in
    "Created"; it is removed, not left to pile up."""
    ran = []

    def run(cmd, *a, **k):
        ran.append(cmd)
        failed = cmd[:2] == ["docker", "run"]
        return type("R", (), {"returncode": 1 if failed else 0, "stdout": "",
                              "stderr": "failed to bind host port 172.16.103.1:18649/tcp" if failed else ""})()

    backend, runtime, artifact = _start(monkeypatch, run)
    with pytest.raises(inference.InferenceRuntimeError, match="docker run failed"):
        backend.start_runtime(runtime, artifact)
    name = next(cmd[cmd.index("--name") + 1] for cmd in ran if cmd[:2] == ["docker", "run"])
    assert ["docker", "rm", "-f", name] in ran


def test_a_container_is_stopped_when_the_wait_fails_in_a_way_nobody_expected(monkeypatch):
    def run(cmd, *a, **k):
        return type("R", (), {"returncode": 0, "stdout": "abc123\n", "stderr": ""})()

    backend, runtime, artifact = _start(monkeypatch, run)
    stopped = []
    monkeypatch.setattr(backend, "stop_runtime", lambda rt: stopped.append(rt.container_id))

    def boom(rt):
        raise RuntimeError("something new")

    monkeypatch.setattr(backend, "_wait_for_health", boom)
    with pytest.raises(RuntimeError, match="something new"):
        backend.start_runtime(runtime, artifact)
    assert stopped == ["abc123"]
