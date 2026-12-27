"""Restored input records respect storage period validation and deletion."""

from typing import NamedTuple

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.variables import Variable
from tests.core.test_user_input_keys import _simulation, _store_on_disk
from tests.core.test_user_input_keys_soundness import (
    NoopReform,
    raw_day,
    raw_month,
    raw_year,
)


def _raw_simulation(variable_type, on_disk):
    system = CountryTaxBenefitSystem()
    system.add_variable(variable_type)
    simulation = _simulation(system)
    if on_disk:
        _store_on_disk(simulation, variable_type.__name__)
    return simulation


@pytest.mark.parametrize("year", [1, 99, 999, 1000])
@pytest.mark.parametrize("variable_type", [raw_year, raw_month, raw_day])
@pytest.mark.parametrize("on_disk", [False, True])
def test_deleted_registered_early_year_input_is_forgotten(year, variable_type, on_disk):
    """#576 restore can register an input without Holder tier metadata."""
    simulation = _raw_simulation(variable_type, on_disk)
    holder = simulation.get_holder(variable_type.__name__)
    period = periods.Period(
        (variable_type.definition_period, periods.instant((year, 1, 1)), 1)
    )
    storage = holder._disk_storage if on_disk else holder._memory_storage
    if year < 1000:
        input_keys = simulation._user_input_keys.copy()
        with pytest.raises(ValueError, match="string form cannot be parsed"):
            storage.put(np.array([42.0]), period)
        assert not storage.has(period)
        assert not storage._sequence_numbers
        assert simulation._user_input_keys == input_keys
        assert not hasattr(holder, "_user_input_storage")
        return
    storage.put(np.array([42.0]), period)
    key = (variable_type.__name__, "default", period)
    simulation._user_input_keys.add(key)
    assert not hasattr(holder, "_user_input_storage")

    holder.delete_arrays()

    assert not storage.has(period)
    assert key not in simulation._user_input_keys
    holder.put_in_cache(np.array([99.0]), period, derived=True)
    simulation.apply_reform(NoopReform)
    assert holder.get_array(period) is None


class _AliasCase(NamedTuple):
    """The storage tier, the variable, and the unit, start and size of the period."""

    on_disk: bool
    variable_type: type[Variable]
    unit: str
    month: int
    day: int
    size: int
    year: int


_ALIAS_PERIODS = [
    (raw_year, periods.YEAR, 1, 1, 2),
    (raw_year, periods.YEAR, 3, 1, 1),
    (raw_month, periods.MONTH, 3, 1, 2),
    (raw_month, periods.MONTH, 3, 1, 12),
    (raw_day, periods.DAY, 3, 17, 2),
]


def _alias_case_id(case: _AliasCase) -> str:
    """Name a case as the three stacked parametrize marks named it before."""
    return "-".join(
        str(value) for value in (case.on_disk, case.variable_type.__name__, *case[2:])
    )


@pytest.mark.parametrize(
    "alias_case",
    [
        _AliasCase(on_disk, variable_type, unit, month, day, size, year)
        for on_disk in (False, True)
        for variable_type, unit, month, day, size in _ALIAS_PERIODS
        for year in (1, 999, 1000)
    ],
    ids=_alias_case_id,
)
def test_registered_deletion_matches_set_input_for_period_aliases(alias_case):
    """Register-only and set_input paths forget the same normalized slot.

    Unsupported early years are rejected before registration. For supported
    years, deletion removes the input regardless of the stored period's unit,
    size, alias, tier, or underscored branch. A write afterward remains a
    cache value and is cleared by a reform.
    """
    variable_type = alias_case.variable_type
    on_disk = alias_case.on_disk
    year = alias_case.year
    restored = _raw_simulation(variable_type, on_disk)
    tracked = _raw_simulation(variable_type, on_disk)
    period = periods.Period(
        (
            alias_case.unit,
            periods.instant((year, alias_case.month, alias_case.day)),
            alias_case.size,
        )
    )
    branch = "restore_branch"
    holder = restored.get_holder(variable_type.__name__)
    storage = holder._disk_storage if on_disk else holder._memory_storage
    if year < 1000:
        simulations = (restored, tracked)
        input_keys = [simulation._user_input_keys.copy() for simulation in simulations]
        with pytest.raises(ValueError, match="string form cannot be parsed"):
            storage.put(np.array([42.0]), period, branch)
        with pytest.raises(ValueError, match="string form cannot be parsed"):
            tracked.get_holder(variable_type.__name__).set_input(period, [42.0], branch)
        for simulation, before in zip(simulations, input_keys, strict=False):
            current = simulation.get_holder(variable_type.__name__)
            tier = current._disk_storage if on_disk else current._memory_storage
            assert not tier.has(period, branch)
            assert not tier._sequence_numbers
            assert simulation._user_input_keys == before
            assert simulation._user_input_contexts == []
            assert not hasattr(current, "_user_input_storage")
        return
    storage.put(np.array([42.0]), period, branch)
    stored_period = holder._storage_period(period)
    key = (variable_type.__name__, branch, stored_period)
    restored._user_input_keys.add(key)
    tracked.get_holder(variable_type.__name__).set_input(period, [42.0], branch)
    assert restored._user_input_keys == tracked._user_input_keys

    for simulation in (restored, tracked):
        current = simulation.get_holder(variable_type.__name__)
        current.delete_arrays(None, branch)
        current.put_in_cache(np.array([99.0]), stored_period, branch, derived=True)
        assert key not in simulation._user_input_keys
        simulation.apply_reform(NoopReform)
        assert current._get_array_from_storage(stored_period, branch) is None

    assert restored._user_input_keys == tracked._user_input_keys
