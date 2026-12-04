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
