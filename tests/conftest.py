"""Global pytest set-up: the fixture modules to load, and fixtures for every test.

``pytest_plugins`` loads three of the fixture modules in ``tests.fixtures``:
``entities``, ``simulations`` and ``taxbenefitsystems``. It does not load the
others, such as ``appclient``, the fixtures for the web API client. The two
autouse fixtures reset ``_CachedCalculation._macro_writes_stopped`` before each
test, and keep a test without the smoke mark off other hosts and away from
credentials.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from policyengine_core.simulations._simulation_cached_calculation import (
    _CachedCalculation,
)
from tests.fixtures.network_guard import (
    CREDENTIAL_VARIABLES,
    NETWORK_RULE,
    network_guard,
    put_back_replaced_functions,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

pytest_plugins = [
    "tests.fixtures.entities",
    "tests.fixtures.simulations",
    "tests.fixtures.taxbenefitsystems",
]


@pytest.fixture(autouse=True)
def reset_macro_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    # The flag is defined on the part of Simulation that sets it: replaced on
    # Simulation, it would hide the flag that part sets.
    monkeypatch.setattr(_CachedCalculation, "_macro_writes_stopped", False)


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
    # pytest sets this fixture up before the test's monkeypatch: autouse
    # fixtures come first, this one asks for no monkeypatch, and it sorts
    # before reset_macro_writes, which does. Teardown runs in reverse, so the
    # test's monkeypatch puts back what it replaced before this fixture puts
    # back the original socket functions. Had a monkeypatch or fixture put a
    # replacement back after that, the next test without the smoke mark puts
    # back what it replaced, and fails here.
    if request.node.get_closest_marker("smoke") is not None:
        yield
        return
    replacements = put_back_replaced_functions()
    if replacements:
        pytest.fail(
            "network_guard()'s replacement was still installed in "
            f"{', '.join(replacements)} after an earlier test ended, and has been "
            "removed: a monkeypatch or fixture torn down after "
            f"no_network_or_credentials put it back ({NETWORK_RULE})"
        )
    with pytest.MonkeyPatch.context() as environment:
        for name in CREDENTIAL_VARIABLES:
            environment.delenv(name, raising=False)
        with network_guard():
            yield
