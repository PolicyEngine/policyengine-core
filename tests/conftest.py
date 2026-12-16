"""This module directs PyTest to include certain global fixtures when running tests."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any, NoReturn

import pytest

from policyengine_core.simulations import Simulation

pytest_plugins = [
    "tests.fixtures.entities",
    "tests.fixtures.simulations",
    "tests.fixtures.taxbenefitsystems",
]

# Removed for every test without the smoke mark (rule
# core.quality.tests-stay-off-the-network).
CREDENTIAL_VARIABLES = (
    "HUGGING_FACE_TOKEN",
    "HF_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
)
NETWORK_RULE = "docs/engineering/skills/testing.md#tests-stay-off-the-network"


@pytest.fixture(autouse=True)
def reset_macro_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Simulation, "_macro_writes_stopped", False)


def _is_this_machine(host: object) -> bool:
    """Whether ``host`` names this machine: no host, localhost or a loopback address."""
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if not isinstance(host, str):
        return False
    if host == "" or host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refuse(action: str, host: object) -> NoReturn:
    pytest.fail(
        f"a test without the smoke mark tried to {action} {host!r}, a host other "
        f"than this machine; mock the call, or mark the test smoke ({NETWORK_RULE})"
    )


def _may_connect(sock: socket.socket, address: object) -> tuple[bool, object]:
    """Return whether ``sock`` may connect to ``address``, and the host it names."""
    if sock.family == getattr(socket, "AF_UNIX", None):
        return True, address
    host = address[0] if isinstance(address, tuple) and address else address
    return _is_this_machine(host), host


@pytest.fixture(autouse=True)
def no_network_or_credentials(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep a test without the smoke mark off other hosts and away from credentials.

    Removes the credential variables, and fails the test when it looks up a
    host other than this machine with ``socket.getaddrinfo`` or connects to
    one with ``socket.socket.connect`` or ``connect_ex``.
    """
    if request.node.get_closest_marker("smoke") is not None:
        return
    for name in CREDENTIAL_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    getaddrinfo = socket.getaddrinfo

    def guarded_connect(sock: socket.socket, address: Any) -> None:
        allowed, host = _may_connect(sock, address)
        if not allowed:
            _refuse("connect to", host)
        connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: Any) -> int:
        allowed, host = _may_connect(sock, address)
        if not allowed:
            _refuse("connect to", host)
        return connect_ex(sock, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_this_machine(host):
            _refuse("look up", host)
        return getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
