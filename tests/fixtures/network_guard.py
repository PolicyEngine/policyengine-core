"""Keep pytest tests off hosts other than this machine.

Rule core.quality.tests-stay-off-the-network: the autouse fixture
``no_network_or_credentials`` in tests/conftest.py removes the credential
variables and enters ``network_guard()`` for every test under tests/ without
the ``smoke`` mark (docs/engineering/skills/testing.md#tests-stay-off-the-network).
"""

from __future__ import annotations

import contextlib
import ipaddress
import socket
import threading
from typing import TYPE_CHECKING, Any, NoReturn

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# Removed for every test without the smoke mark.
CREDENTIAL_VARIABLES = (
    "HUGGING_FACE_TOKEN",
    "HF_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
)
NETWORK_RULE = "docs/engineering/skills/testing.md#tests-stay-off-the-network"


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


@contextlib.contextmanager
def network_guard() -> Iterator[None]:
    """Refuse host lookups and connections to hosts other than this machine.

    A refusal raises pytest's ``Failed`` in the calling thread. A refusal in a
    thread other than the one that entered the block raises only there, so the
    block also records its host and fails when it ends.
    """
    guard_thread = threading.current_thread()
    refused_in_other_threads: list[object] = []

    def refuse(action: str, host: object) -> NoReturn:
        if threading.current_thread() is not guard_thread:
            refused_in_other_threads.append(host)
        _refuse(action, host)

    with pytest.MonkeyPatch.context() as guard:
        _replace_socket_functions(guard, refuse)
        yield

    if refused_in_other_threads:
        pytest.fail(
            "a thread started by a test without the smoke mark tried to reach "
            f"{refused_in_other_threads!r}, hosts other than this machine; mock "
            f"the call, or mark the test smoke ({NETWORK_RULE})"
        )
