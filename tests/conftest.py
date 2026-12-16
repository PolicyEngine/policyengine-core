"""This module directs PyTest to include certain global fixtures when running tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from policyengine_core.simulations import Simulation
from tests.fixtures.network_guard import CREDENTIAL_VARIABLES, network_guard

if TYPE_CHECKING:
    from collections.abc import Iterator

pytest_plugins = [
    "tests.fixtures.entities",
    "tests.fixtures.simulations",
    "tests.fixtures.taxbenefitsystems",
]


@pytest.fixture(autouse=True)
def reset_macro_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Simulation, "_macro_writes_stopped", False)


@pytest.fixture(autouse=True)
def no_network_or_credentials(request: pytest.FixtureRequest) -> Iterator[None]:
    """Keep a test without the smoke mark off other hosts and away from credentials.

    Removes the credential variables, and enters ``network_guard()``, which
    fails the test when it looks up a host other than this machine with
    ``socket.getaddrinfo`` or connects to one with ``socket.socket.connect``
    or ``connect_ex`` (rule core.quality.tests-stay-off-the-network). The
    changes are held apart from the test's own ``monkeypatch``, so
    ``monkeypatch.undo()`` keeps them.
    """
    # This fixture asks for no monkeypatch and sorts before reset_macro_writes,
    # so pytest sets it up before the test's monkeypatch and tears it down
    # after it (test_the_fixture_is_set_up_before_the_tests_monkeypatch).
    if request.node.get_closest_marker("smoke") is not None:
        yield
        return
    with pytest.MonkeyPatch.context() as environment:
        for name in CREDENTIAL_VARIABLES:
            environment.delenv(name, raising=False)
        with network_guard():
            yield
