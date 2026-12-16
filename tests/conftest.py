"""This module directs PyTest to include certain global fixtures when running tests."""

from __future__ import annotations

import ipaddress
import socket
import threading
from typing import TYPE_CHECKING, Any, NoReturn

import pytest

from policyengine_core.simulations import Simulation

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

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


def _replace_socket_functions(
    guard: pytest.MonkeyPatch, refuse: Callable[[str, object], NoReturn]
) -> None:
    """Replace the socket functions with ones that call ``refuse`` for another host."""
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    getaddrinfo = socket.getaddrinfo

    def guarded_connect(sock: socket.socket, address: Any) -> None:
        allowed, host = _may_connect(sock, address)
        if not allowed:
            refuse("connect to", host)
        connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: Any) -> int:
        allowed, host = _may_connect(sock, address)
        if not allowed:
            refuse("connect to", host)
        return connect_ex(sock, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_this_machine(host):
            refuse("look up", host)
        return getaddrinfo(host, *args, **kwargs)

    guard.setattr(socket.socket, "connect", guarded_connect)
    guard.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    guard.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


@pytest.fixture(autouse=True)
def no_network_or_credentials(request: pytest.FixtureRequest) -> Iterator[list[object]]:
    """Keep a test without the smoke mark off other hosts and away from credentials.

    Removes the credential variables, and fails the test when it looks up a
    host other than this machine with ``socket.getaddrinfo`` or connects to
    one with ``socket.socket.connect`` or ``connect_ex``. The changes are held
    apart from the test's own ``monkeypatch``, so ``monkeypatch.undo()`` keeps
    them. A refusal in a thread the test started raises only in that thread,
    so the fixture records its host in the list it yields and fails the test
    when the test ends.
    """
    # This fixture asks for no monkeypatch and sorts before reset_macro_writes,
    # so pytest sets it up before the test's monkeypatch and tears it down
    # after it (test_the_fixture_is_set_up_before_the_tests_monkeypatch).
    refused_in_other_threads: list[object] = []
    if request.node.get_closest_marker("smoke") is not None:
        yield refused_in_other_threads
        return
    test_thread = threading.current_thread()

    def refuse(action: str, host: object) -> NoReturn:
        if threading.current_thread() is not test_thread:
            refused_in_other_threads.append(host)
        _refuse(action, host)

    with pytest.MonkeyPatch.context() as guard:
        for name in CREDENTIAL_VARIABLES:
            guard.delenv(name, raising=False)
        _replace_socket_functions(guard, refuse)
        yield refused_in_other_threads

    if refused_in_other_threads:
        pytest.fail(
            "a thread started by a test without the smoke mark tried to reach "
            f"{refused_in_other_threads!r}, hosts other than this machine; mock "
            f"the call, or mark the test smoke ({NETWORK_RULE})"
        )
