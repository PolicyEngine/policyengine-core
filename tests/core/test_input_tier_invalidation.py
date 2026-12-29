"""Reform replay selects surviving input tiers, rather than cached values."""

from typing import NamedTuple

import numpy as np
import pytest

from tests.core.test_user_input_keys import (
    JANUARY,
    _key,
    _simulation,
    _store_on_disk,
)
from tests.core.test_user_input_keys_soundness import NoopReform


@pytest.mark.parametrize("registered", [False, True])
def test_reform_keeps_disk_input_instead_of_unrecorded_memory_cache(registered):
    simulation = _simulation()
    _store_on_disk(simulation, "rent")
    if registered:
        simulation.get_holder("rent")._disk_storage.put(np.array([500.0]), JANUARY)
        simulation._user_input_keys.add(_key("rent", JANUARY))
    else:
        simulation.set_input("rent", JANUARY, [500.0])
    simulation.memory_config.max_memory_occupation_pc = 101
    holder = simulation.get_holder("rent")
    holder.put_in_cache(np.array([700.0]), JANUARY, derived=False)

    simulation.apply_reform(NoopReform)

    assert holder._memory_storage.get(JANUARY) is None
    np.testing.assert_array_equal(holder._disk_storage.get(JANUARY), [500.0])
    assert simulation.to_input_dataframe()["rent__2025-01"].tolist() == [500.0]


@pytest.mark.parametrize("registered", [False, True])
def test_reform_drops_record_when_cache_replaced_the_only_input(registered):
    simulation = _simulation()
    holder = simulation.get_holder("rent")
    if registered:
        holder._memory_storage.put(np.array([500.0]), JANUARY)
        simulation._user_input_keys.add(_key("rent", JANUARY))
    else:
        simulation.set_input("rent", JANUARY, [500.0])
    holder.put_in_cache(np.array([700.0]), JANUARY, derived=False)

    simulation.apply_reform(NoopReform)

    assert holder.get_array(JANUARY) is None
    assert _key("rent", JANUARY) not in simulation._user_input_keys
    assert "rent__2025-01" not in simulation.to_input_dataframe().columns


class _InputTiers(NamedTuple):
    """Which of rent's stored values exist before the reform, and their values."""

    disk_input: bool
    memory_input: bool
    memory_cache: bool
    clone: bool
    registered: bool
    disk_value: int
    memory_value: int


try:
    from hypothesis import example, given, settings
    from hypothesis import strategies as st
except ImportError:
    # The property test below needs Hypothesis, which only the dev extra
    # installs; the smoke job imports this module without it.
    pass
else:

    @settings(max_examples=60, deadline=None)
    @example(
        tiers=_InputTiers(
            disk_input=True,
            memory_input=False,
            memory_cache=True,
            clone=False,
            registered=True,
            disk_value=500,
            memory_value=700,
        )
    )
    @given(
        tiers=st.builds(
            _InputTiers,
            disk_input=st.booleans(),
            memory_input=st.booleans(),
            memory_cache=st.booleans(),
            clone=st.booleans(),
            registered=st.booleans(),
            disk_value=st.integers(0, 1_000),
            memory_value=st.integers(0, 1_000),
        )
    )
    def test_reform_tier_selection_matches_fresh_inputs(tiers):
        simulation = _simulation()
        _store_on_disk(simulation, "rent")
        if tiers.disk_input:
            if tiers.registered:
                simulation.get_holder("rent")._disk_storage.put(
                    np.array([tiers.disk_value], dtype=np.float32), JANUARY
                )
                simulation._user_input_keys.add(_key("rent", JANUARY))
            else:
                simulation.set_input("rent", JANUARY, [tiers.disk_value])
        simulation.memory_config.max_memory_occupation_pc = 101
        if tiers.memory_input:
            simulation.set_input("rent", JANUARY, [tiers.memory_value])
        if tiers.memory_cache:
            simulation.get_holder("rent").put_in_cache(
                np.array([float(tiers.memory_value)]), JANUARY, derived=False
            )
        if tiers.clone:
            simulation = simulation.clone()

        expected = (
            tiers.memory_value
            if tiers.memory_input and not tiers.memory_cache
            else tiers.disk_value
            if tiers.disk_input
            else None
        )
        fresh = _simulation()
        if expected is not None:
            fresh.set_input("rent", JANUARY, [expected])

        for _ in range(2):
            simulation.apply_reform(NoopReform)
            assert simulation._user_input_keys == fresh._user_input_keys
            assert simulation.to_input_dataframe().equals(fresh.to_input_dataframe())
            np.testing.assert_array_equal(
                simulation.calculate("rent", JANUARY),
                fresh.calculate("rent", JANUARY),
            )
