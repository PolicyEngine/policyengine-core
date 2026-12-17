"""Tests under tests/ stay off the network and see no credential variable.

Rule core.quality.tests-stay-off-the-network: the autouse fixture
``no_network_or_credentials`` in tests/conftest.py removes the credential
variables for the test's duration and, through ``network_guard()`` in
tests/fixtures/network_guard.py, fails a test without the ``smoke`` mark that
looks up or connects to a host other than this machine
(docs/engineering/skills/testing.md#tests-stay-off-the-network).
"""

from __future__ import annotations

import contextlib
import os
import re
import socket
import threading
from typing import TYPE_CHECKING

import pytest

from tests.fixtures.network_guard import (
    network_guard,
    put_back_replaced_functions,
    replacements_left,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# The functions a test would call, as they were before any fixture ran.
CONNECT_WHEN_IMPORTED = socket.socket.connect
CONNECT_EX_WHEN_IMPORTED = socket.socket.connect_ex
GETADDRINFO_WHEN_IMPORTED = socket.getaddrinfo

CREDENTIAL_VARIABLES = (
    "HUGGING_FACE_TOKEN",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
)
# An address reserved for documentation (RFC 5737), which no host answers.
DOCUMENTATION_ADDRESS = "192.0.2.1"


@pytest.fixture(scope="module")
def credential_variables_set_for_the_module() -> Iterator[None]:
    """Set every credential variable before the function-scope fixtures run."""
    with pytest.MonkeyPatch.context() as module_monkeypatch:
        for name in CREDENTIAL_VARIABLES:
            module_monkeypatch.setenv(name, "placeholder-credential")
        yield


def look_up_another_host() -> None:
    with contextlib.suppress(pytest.fail.Exception):
        socket.getaddrinfo("example.com", 80)


def run_in_a_thread(target: Callable[[], None], name: str) -> None:
    thread = threading.Thread(target=target, name=name)
    thread.start()
    thread.join()


def let_go_and_join(signal: threading.Event, thread: threading.Thread) -> None:
    signal.set()
    thread.join()


def test_a_test_cannot_connect_to_another_host():
    with pytest.raises(pytest.fail.Exception, match=re.escape("example.com")):
        socket.create_connection(("example.com", 80), timeout=5).close()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
        client.settimeout(1)
        with pytest.raises(
            pytest.fail.Exception, match=re.escape(DOCUMENTATION_ADDRESS)
        ):
            client.connect((DOCUMENTATION_ADDRESS, 80))
        with pytest.raises(
            pytest.fail.Exception, match=re.escape(DOCUMENTATION_ADDRESS)
        ):
            client.connect_ex((DOCUMENTATION_ADDRESS, 80))


def test_a_test_can_connect_to_this_machine():
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            accepted, peer_address = server.accept()
            accepted.close()
    assert peer_address[0] == "127.0.0.1"


def test_a_test_can_look_up_this_machine():
    assert socket.getaddrinfo("localhost", 80, type=socket.SOCK_STREAM) != []
    assert socket.getaddrinfo(None, 80, type=socket.SOCK_STREAM) != []


def test_a_refusal_in_a_thread_started_inside_the_guard_fails_when_it_ends():
    # The fixture's guard is entered too; this one, entered inside it, sees
    # the refusal first.
    expected = "'example.com' from thread 'look-up', started while the test ran"
    with (
        pytest.raises(pytest.fail.Exception, match=re.escape(expected)),
        network_guard(),
    ):
        run_in_a_thread(look_up_another_host, name="look-up")


def test_a_refusal_in_a_thread_already_running_is_named_as_such():
    signal = threading.Event()

    def look_up_when_signalled() -> None:
        signal.wait(timeout=5)
        look_up_another_host()

    thread = threading.Thread(target=look_up_when_signalled, name="waiting-look-up")
    thread.start()
    expected = (
        "'example.com' from thread 'waiting-look-up', already running when the "
        "test began"
    )
    with (
        pytest.raises(pytest.fail.Exception, match=re.escape(expected)),
        network_guard(),
    ):
        let_go_and_join(signal, thread)


@pytest.mark.usefixtures("credential_variables_set_for_the_module")
def test_a_test_that_undoes_its_monkeypatch_stays_guarded(monkeypatch):
    monkeypatch.undo()

    assert [name for name in CREDENTIAL_VARIABLES if name in os.environ] == []
    with pytest.raises(pytest.fail.Exception, match=re.escape("example.com")):
        socket.getaddrinfo("example.com", 80)


def test_the_guards_replacements_are_found_while_installed():
    assert replacements_left() == [
        "socket.getaddrinfo",
        "socket.socket.connect",
        "socket.socket.connect_ex",
    ]


def test_leftover_replacements_are_put_back():
    # Inside the fixture's guard, every replaced function, the fixture's
    # included, stands for one left in place after its test ended.
    with network_guard():
        put_back = put_back_replaced_functions()
        functions_after = (
            socket.getaddrinfo,
            socket.socket.connect,
            socket.socket.connect_ex,
        )

    assert put_back == [
        "socket.getaddrinfo",
        "socket.socket.connect",
        "socket.socket.connect_ex",
    ]
    assert functions_after == (
        GETADDRINFO_WHEN_IMPORTED,
        CONNECT_WHEN_IMPORTED,
        CONNECT_EX_WHEN_IMPORTED,
    )


@pytest.mark.usefixtures("credential_variables_set_for_the_module")
def test_credential_variables_are_removed():
    assert [name for name in CREDENTIAL_VARIABLES if name in os.environ] == []


def test_a_test_may_patch_the_socket_functions_with_monkeypatch(monkeypatch):
    connected_to = []
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        socket.socket, "connect", lambda sock, address: connected_to.append(address)
    )

    assert socket.getaddrinfo("example.com", 80) == []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
        client.connect(("example.com", 80))
    assert connected_to == [("example.com", 80)]


# Keep this test after the one above: it checks that the original socket
# functions are back once the test's monkeypatch and the fixture are torn
# down, in that order.
@pytest.mark.smoke
@pytest.mark.usefixtures("credential_variables_set_for_the_module")
def test_smoke_tests_keep_network_access():
    assert socket.socket.connect is CONNECT_WHEN_IMPORTED
    assert socket.socket.connect_ex is CONNECT_EX_WHEN_IMPORTED
    assert socket.getaddrinfo is GETADDRINFO_WHEN_IMPORTED
    assert [name for name in CREDENTIAL_VARIABLES if name not in os.environ] == []
