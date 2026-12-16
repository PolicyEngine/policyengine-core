"""Tests under tests/ stay off the network and see no credential variable.

Rule core.quality.tests-stay-off-the-network: the autouse fixture
``no_network_or_credentials`` in tests/conftest.py fails a test without the
``smoke`` mark that looks up or connects to a host other than this machine,
and removes the credential variables for the test's duration
(docs/engineering/skills/testing.md#tests-stay-off-the-network).
"""

from __future__ import annotations

import os
import re
import socket
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

# The functions a test would call, as they were before any fixture ran.
CONNECT_WHEN_IMPORTED = socket.socket.connect
CONNECT_EX_WHEN_IMPORTED = socket.socket.connect_ex
GETADDRINFO_WHEN_IMPORTED = socket.getaddrinfo

CREDENTIAL_VARIABLES = (
    "HUGGING_FACE_TOKEN",
    "HF_TOKEN",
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


@pytest.mark.usefixtures("credential_variables_set_for_the_module")
def test_credential_variables_are_removed():
    assert [name for name in CREDENTIAL_VARIABLES if name in os.environ] == []


@pytest.mark.smoke
def test_smoke_tests_keep_network_access():
    assert socket.socket.connect is CONNECT_WHEN_IMPORTED
    assert socket.socket.connect_ex is CONNECT_EX_WHEN_IMPORTED
    assert socket.getaddrinfo is GETADDRINFO_WHEN_IMPORTED
