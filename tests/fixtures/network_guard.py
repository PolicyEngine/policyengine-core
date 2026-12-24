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
import weakref
from typing import TYPE_CHECKING, Any, NoReturn

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# Removed for every test without the smoke mark.
CREDENTIAL_VARIABLES = (
    "HUGGING_FACE_TOKEN",
    "HF_TOKEN",
    # huggingface_hub reads it when HF_TOKEN is unset.
    "HUGGING_FACE_HUB_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
)
NETWORK_RULE = "docs/engineering/skills/testing.md#tests-stay-off-the-network"

# Each replacement function network_guard() has installed, with the object and
# attribute it replaced and the attribute's value before, so that one left in
# place after its block ended can be found and put back.
_REPLACED: weakref.WeakKeyDictionary[Callable[..., Any], tuple[object, str, object]]
_REPLACED = weakref.WeakKeyDictionary()
# Stands for an attribute the class didn't define itself, which putting back
# deletes so that the inherited one shows again.
_NOT_DEFINED = object()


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

    _REPLACED[guarded_connect] = (
        socket.socket,
        "connect",
        vars(socket.socket).get("connect", _NOT_DEFINED),
    )
    _REPLACED[guarded_connect_ex] = (
        socket.socket,
        "connect_ex",
        vars(socket.socket).get("connect_ex", _NOT_DEFINED),
    )
    _REPLACED[guarded_getaddrinfo] = (socket, "getaddrinfo", getaddrinfo)
    guard.setattr(socket.socket, "connect", guarded_connect)
    guard.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    guard.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


def _current_socket_functions() -> dict[str, Callable[..., Any]]:
    return {
        "socket.getaddrinfo": socket.getaddrinfo,
        "socket.socket.connect": socket.socket.connect,
        "socket.socket.connect_ex": socket.socket.connect_ex,
    }


def replacements_left() -> list[str]:
    """Name each socket function that holds a replacement from ``network_guard()``."""
    return [
        name
        for name, function in _current_socket_functions().items()
        if function in _REPLACED
    ]


def put_back_replaced_functions() -> list[str]:
    """Put back what each replacement from ``network_guard()`` still installed replaced.

    Follows replacements of replacements back to a function no guard installed,
    and returns the names of the socket functions it found holding one.
    """
    found = replacements_left()
    put_back: list[Callable[..., Any]] = []
    while True:
        left = [
            function
            for function in _current_socket_functions().values()
            if function in _REPLACED and function not in put_back
        ]
        if not left:
            return found
        for function in left:
            owner, attribute, previous = _REPLACED[function]
            if previous is _NOT_DEFINED:
                delattr(owner, attribute)
            else:
                setattr(owner, attribute, previous)
            put_back.append(function)


@contextlib.contextmanager
def network_guard() -> Iterator[None]:
    """Refuse host lookups and connections to hosts other than this machine.

    A refusal raises pytest's ``Failed`` in the calling thread. In a thread
    other than the one that entered the block, code may swallow that exception
    or pass it to the test only through a future, so the block also records
    the host and the thread, and fails when it ends. A thread that was already
    running when the block began is named as such: it may be left from an
    earlier test, or belong to a fixture with a wider scope or to a library.
    """
    guard_thread = threading.current_thread()
    threads_before = set(threading.enumerate())
    refused_in_other_threads: list[str] = []

    def refuse(action: str, host: object) -> NoReturn:
        thread = threading.current_thread()
        if thread is not guard_thread:
            started = (
                "already running when the test began"
                if thread in threads_before
                else "started while the test ran"
            )
            refused_in_other_threads.append(
                f"{host!r} from thread {thread.name!r}, {started}"
            )
        _refuse(action, host)

    with pytest.MonkeyPatch.context() as guard:
        _replace_socket_functions(guard, refuse)
        yield

    if refused_in_other_threads:
        pytest.fail(
            "threads other than the test's own tried to reach hosts other than "
            f"this machine: {'; '.join(refused_in_other_threads)}. Mock the call, "
            "mark the test smoke, or end the thread before the test that started "
            f"it ends ({NETWORK_RULE})"
        )
