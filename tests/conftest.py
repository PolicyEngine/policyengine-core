"""This module directs PyTest to include certain global fixtures when running tests."""

import pytest

from policyengine_core.simulations import Simulation

pytest_plugins = [
    "tests.fixtures.entities",
    "tests.fixtures.simulations",
    "tests.fixtures.taxbenefitsystems",
]


@pytest.fixture(autouse=True)
def reset_macro_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Simulation, "_macro_writes_stopped", False)
