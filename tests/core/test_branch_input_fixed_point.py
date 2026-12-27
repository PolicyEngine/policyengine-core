"""Repeated branch resets settle without forgetting real input changes.

The fixed-point result must match a fresh branch given its override before
calculating. Equal results alone do not prove convergence: the branch's input
mutations must also settle, and changes outside the formula's context cannot
justify keeping a stale result.
"""

from __future__ import annotations

import contextvars
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import numpy as np
import pytest

import policyengine_core.simulations.simulation as simulation_module
from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.experimental import MemoryConfig
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations import (
    _simulation_cached_calculation as cached_calculation_module,
)
from policyengine_core.simulations import _simulation_calculation as calculation_module
from policyengine_core.variables import QuantityType, Variable


def _variable(name, definition_period, formula=None):
    attributes = {
        "value_type": float,
        "entity": entities.Person,
        "definition_period": definition_period,
        "label": name,
    }
    if formula is not None:
        attributes["formula"] = formula
    return type(name, (Variable,), attributes)


def _in_thread(call):
    values = []
    errors = []

    def target():
        try:
            values.append(call())
        except BaseException as error:  # noqa: BLE001  # passes any error from the other context to the test
            errors.append(error)

    context = contextvars.Context()
    thread = threading.Thread(target=context.run, args=(target,))
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    return values[0]


@dataclass(frozen=True)
class _ResetOptions:
    """How ``_simulation``'s formula resets its branch, and where values go."""

    definition_period: str = periods.YEAR
    delete_derived: bool = False
    alternating: bool = False
    own_input: bool = False
    thread_operation: str | None = None
    masked_inputs: bool = False
    recreate_branch: bool = False
    cache_mode: str = "memory"
    branch_depth: int = 1


def _reset_branch(simulation, options):
    branch = simulation.get_branch("persistent")
    for depth in range(1, options.branch_depth):
        branch = branch.get_branch(f"nested_{depth}")
    branch.delete_arrays("fp_cap")
    if options.delete_derived:
        branch.delete_arrays("fp_capped")
    return branch


def _new_cap(branch, person, period, attempt, options):
    def read_base():
        return branch.calculate("fp_base", period)

    maximum = (
        _in_thread(read_base) if options.thread_operation == "read" else read_base()
    )
    if options.alternating:
        maximum = np.full(person.count, 1.0 + attempt % 2)
    if options.masked_inputs:
        maximum = np.ma.array(np.ones(person.count), mask=bool(attempt % 2))
    return maximum


def _set_cap(branch, period, maximum, options):
    def change():
        return branch.set_input("fp_cap", period, maximum)

    if options.thread_operation == "change":
        _in_thread(change)
    else:
        change()


def _reset_formula(values, calls, options):
    def outer(person, period):
        calls.append(str(period))
        simulation = person.simulation
        # The branch inherits a record of the input it will replace.
        person("fp_cap", period)
        branch = _reset_branch(simulation, options)
        if options.thread_operation == "before_read":
            _in_thread(lambda: branch.set_input("fp_thread_source", period, values + 1))
        maximum = _new_cap(branch, person, period, len(calls), options)
        _set_cap(branch, period, maximum, options)
        result = branch.calculate("fp_capped", period)
        if options.masked_inputs:
            result = np.asarray(result) * 0
        if options.recreate_branch:
            del simulation.branches["persistent"]
        if options.own_input:
            simulation.set_input("fp_outer", period, np.full(person.count, 9.0))
        return result

    return outer


def _reset_variables(values, calls, options):
    def base(person, period):
        source = (
            "fp_thread_source" if options.thread_operation == "before_read" else "fp_x"
        )
        return np.abs(person(source, period)) / 2 + 5

    def cap(person, period):
        return np.full(person.count, 1000.0)

    def capped(person, period):
        return np.minimum(person("fp_x", period), person("fp_cap", period))

    definition_period = options.definition_period
    return (
        _variable("fp_x", definition_period),
        _variable("fp_thread_source", definition_period),
        _variable("fp_base", definition_period, base),
        _variable("fp_cap", definition_period, cap),
        _variable("fp_capped", definition_period, capped),
        _variable(
            "fp_outer", definition_period, _reset_formula(values, calls, options)
        ),
    )


def _apply_cache_mode(simulation, system, cache_mode):
    if cache_mode == "disk":
        simulation.memory_config = MemoryConfig(0)
    elif cache_mode == "drop":
        simulation.memory_config = MemoryConfig(1, variables_to_drop=["fp_outer"])
    elif cache_mode == "blacklist":
        system.cache_blacklist = ["fp_outer"]
        simulation.opt_out_cache = True
    if cache_mode in ("disk", "drop"):
        # Holders capture MemoryConfig when constructed. Build them before
        # setting inputs, including holders later copied into branches.
        for population in simulation.populations.values():
            population._holders = {}
        for variable in system.variables:
            simulation.get_holder(variable)


def _set_reset_inputs(simulation, values, options):
    input_periods = (
        ["2020"]
        if options.definition_period == periods.YEAR
        else [f"2020-{month:02d}" for month in range(1, 13)]
    )
    for input_period in input_periods:
        simulation.set_input("fp_x", input_period, values)
        if options.thread_operation == "before_read":
            # Its history follows cap's, so writing it preserves the cap
            # dependency that the formula's later contextual set invalidates.
            simulation.calculate("fp_cap", input_period)
            simulation.set_input("fp_thread_source", input_period, values)


def _simulation(values, **reset_options):
    """Build the reset simulation; ``reset_options`` are ``_ResetOptions`` fields.

    Its callers, ``test_branch_input_fixed_point_property.py``'s included,
    pass the options by keyword.
    """
    options = _ResetOptions(**reset_options)
    values = np.asarray(values, dtype=np.float32)
    calls = []
    system = CountryTaxBenefitSystem()
    system.add_variables(*_reset_variables(values, calls, options))
    simulation = SimulationBuilder().build_default_simulation(system, count=len(values))
    _apply_cache_mode(simulation, system, options.cache_mode)
    _set_reset_inputs(simulation, values, options)
    return simulation, calls


def _input_first_result(values):
    fresh, _ = _simulation(values)
    maximum = fresh.calculate("fp_base", "2020")
    branch = fresh.get_branch("input_first")
    branch.set_input("fp_cap", "2020", maximum)
    return branch.calculate("fp_capped", "2020")


def _fallback_simulation(cache_mode="memory", definition_period=periods.YEAR):
    """Build a simulation whose ``carried`` formula resets a branch's input.

    This is the review's branch reset, whose formula selects cross-period
    fallback. The formula of ``carried`` reads ``cap``, deletes ``cap`` on the
    ``worker`` branch, sets it there as an input equal to ``work``, and returns
    ``None``, which selects the default or a real input to carry. Return the
    simulation and the list of periods the formula ran for. ``cache_mode``
    chooses how values are stored: in memory, on disk, with ``carried``
    dropped, or with ``carried`` kept out of the cache.
    """
    calls = []

    def cap(person, period):
        return np.full(person.count, 1000.0)

    def work(person, period):
        return np.full(person.count, 5.0)

    def carried(person, period):
        calls.append(str(period))
        person("cap", period)
        branch = person.simulation.get_branch("worker")
        branch.delete_arrays("cap")
        maximum = branch.calculate("work", period)
        branch.set_input("cap", period, maximum)
        # Returning None selects the default or a real input to carry.

    system = CountryTaxBenefitSystem()
    system.auto_carry_over_input_variables = True
    system.add_variables(
        _variable("cap", definition_period, cap),
        _variable("work", definition_period, work),
        _variable("carried", definition_period, carried),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    if cache_mode == "disk":
        simulation.memory_config = MemoryConfig(0)
        for population in simulation.populations.values():
            population._holders = {}
    elif cache_mode == "drop":
        simulation.memory_config = MemoryConfig(1, variables_to_drop=["carried"])
        for population in simulation.populations.values():
            population._holders = {}
    elif cache_mode == "blacklist":
        system.cache_blacklist = ["carried"]
        simulation.opt_out_cache = True
    return simulation, calls


@pytest.mark.parametrize("cache_mode", ["memory", "disk", "drop", "blacklist"])
@pytest.mark.parametrize("future_input", [False, True])
def test_fixed_point_fallback_does_not_hide_later_input(cache_mode, future_input):
    simulation, calls = _fallback_simulation(cache_mode)
    if future_input:
        simulation.set_input("carried", "2022", [999])

    assert simulation.calculate("carried", "2020").tolist() == [0.0]
    assert len(calls) == 2

    simulation.set_input("carried", "2019", [123])
    assert simulation.calculate("carried", "2020").tolist() == [123.0]


def test_fixed_point_fallback_is_absent_from_every_cache(monkeypatch, tmp_path):
    simulation, calls = _fallback_simulation()
    simulation.dataset = SimpleNamespace(file_path=tmp_path / "dataset.h5", name="test")
    cache = Mock()
    cache.get_cache_path.return_value = tmp_path / "missing-cache.h5"
    monkeypatch.setattr(
        calculation_module, "SimulationMacroCache", lambda system: cache
    )
    monkeypatch.setattr(
        cached_calculation_module, "SimulationMacroCache", lambda system: cache
    )
    monkeypatch.setattr(
        simulation, "check_macro_cache", lambda variable, period: variable == "carried"
    )

    assert simulation.calculate("carried", "2020").tolist() == [0.0]
    assert len(calls) == 2
    assert simulation.get_array("carried", "2020") is None
    assert ("carried", periods.period("2020")) not in simulation._fast_cache
    cache.set_cache_value.assert_not_called()

    simulation.set_input("carried", "2019", [123])
    assert simulation.calculate("carried", "2020").tolist() == [123.0]
    assert simulation.get_array("carried", "2020").tolist() == [123.0]
    cache.set_cache_value.assert_called_once()


class _ConvertedFallbackCase(NamedTuple):
    definition_period: str
    quantity_type: str
    method: str
    requested: str
    source: str
    expected: float


_CONVERTED_FALLBACK_CASES = [
    _ConvertedFallbackCase(
        periods.YEAR, QuantityType.FLOW, "calculate", "2020-01", "2019", 10.25
    ),
    _ConvertedFallbackCase(
        periods.YEAR, QuantityType.FLOW, "calculate_divide", "2020-01", "2019", 10.25
    ),
    _ConvertedFallbackCase(
        periods.YEAR, QuantityType.STOCK, "calculate", "2020-01", "2019", 123
    ),
    _ConvertedFallbackCase(
        periods.MONTH, QuantityType.FLOW, "calculate", "2020", "2019-12", 1476
    ),
    _ConvertedFallbackCase(
        periods.MONTH,
        QuantityType.FLOW,
        "calculate_add",
        "year:2020:2",
        "2019-12",
        2952,
    ),
    _ConvertedFallbackCase(
        periods.MONTH, QuantityType.STOCK, "calculate", "2020", "2019-12", 123
    ),
]


def _case_id(case):
    """Return the ID pytest gave the case when its fields were separate arguments."""
    return "-".join(str(field) for field in case)


@pytest.mark.parametrize("cache_mode", ["memory", "disk", "drop", "blacklist"])
@pytest.mark.parametrize("case", _CONVERTED_FALLBACK_CASES, ids=_case_id)
def test_converted_fixed_point_fallback_stays_out_of_every_cache(
    cache_mode, case, monkeypatch, tmp_path
):
    definition_period, quantity_type, method, requested, source, expected = case
    simulation, _ = _fallback_simulation(cache_mode, definition_period)
    simulation.tax_benefit_system.get_variable("carried").quantity_type = quantity_type
    simulation.dataset = SimpleNamespace(file_path=tmp_path / "dataset.h5", name="test")
    cache = Mock()
    cache.get_cache_path.return_value = tmp_path / "missing-cache.h5"
    monkeypatch.setattr(
        calculation_module, "SimulationMacroCache", lambda system: cache
    )
    monkeypatch.setattr(
        cached_calculation_module, "SimulationMacroCache", lambda system: cache
    )
    monkeypatch.setattr(
        simulation, "check_macro_cache", lambda variable, period: variable == "carried"
    )

    assert getattr(simulation, method)("carried", requested).tolist() == [0.0]
    holder = simulation.get_holder("carried")
    assert holder.get_known_periods(simulation.branch_name) == []
    assert not any(name == "carried" for name, _ in simulation._fast_cache)
    cache.set_cache_value.assert_not_called()
    assert not simulation._open_frames

    simulation.set_input("carried", source, [123])
    fresh, _ = _fallback_simulation(cache_mode, definition_period)
    fresh.tax_benefit_system.get_variable("carried").quantity_type = quantity_type
    fresh.set_input("carried", source, [123])
    assert getattr(fresh, method)("carried", requested).tolist() == [expected]
    assert getattr(simulation, method)("carried", requested).tolist() == [expected]


@pytest.mark.parametrize("method", ["calculate", "calculate_add"])
def test_sum_with_some_real_inputs_does_not_cache_its_fallback_terms(method):
    simulation, _ = _fallback_simulation(definition_period=periods.MONTH)
    simulation.set_input("carried", "2020-06", [12])
    assert getattr(simulation, method)("carried", "2020").tolist() == [84.0]
    assert simulation.get_array("carried", "2020") is None
    assert ("carried", periods.period("2020")) not in simulation._fast_cache

    simulation.set_input("carried", "2019-12", [6])
    assert getattr(simulation, method)("carried", "2020").tolist() == [114.0]


@pytest.mark.parametrize("method", ["calculate", "calculate_divide"])
def test_divided_fallback_yields_to_input_supplied_during_calculation(method):
    class supplied_during_conversion(Variable):
        value_type = float
        entity = entities.Person
        label = "Input supplied while dividing a fallback"
        definition_period = periods.YEAR
        quantity_type = QuantityType.FLOW
        set_input = None

        def formula(person, period):
            person.simulation.set_input("supplied_during_conversion", "2020-02", [123])

    system = CountryTaxBenefitSystem()
    system.auto_carry_over_input_variables = True
    system.add_variable(supplied_during_conversion)
    simulation = SimulationBuilder().build_default_simulation(system)

    assert getattr(simulation, method)(
        "supplied_during_conversion", "2020-02"
    ).tolist() == [123.0]
    holder = simulation.get_holder("supplied_during_conversion")
    assert holder._is_input(periods.period("2020-02"), simulation.branch_name)
    assert simulation.get_array("supplied_during_conversion", "2020-02").tolist() == [
        123.0
    ]
    assert simulation.get_array("supplied_during_conversion", "2020") is None
    assert ("supplied_during_conversion", periods.period("2020")) not in (
        simulation._fast_cache
    )
    assert not simulation._open_frames


@pytest.mark.parametrize("method", ["calculate", "calculate_add"])
def test_summed_fallback_yields_to_input_supplied_during_calculation(method):
    class supplied_during_conversion(Variable):
        value_type = float
        entity = entities.Person
        label = "Input supplied while summing fallbacks"
        definition_period = periods.MONTH
        quantity_type = QuantityType.FLOW
        set_input = None

        def formula(person, period):
            if period.start.month == 6:
                person.simulation.set_input("supplied_during_conversion", "2020", [120])

    system = CountryTaxBenefitSystem()
    system.auto_carry_over_input_variables = True
    system.add_variable(supplied_during_conversion)
    simulation = SimulationBuilder().build_default_simulation(system)

    assert getattr(simulation, method)(
        "supplied_during_conversion", "2020"
    ).tolist() == [120.0]
    holder = simulation.get_holder("supplied_during_conversion")
    assert holder._is_input(periods.period("2020"), simulation.branch_name)
    assert simulation.get_array("supplied_during_conversion", "2020").tolist() == [
        120.0
    ]
    for month in range(1, 6):
        fallback_period = periods.period(f"2020-{month:02d}")
        assert (
            simulation.get_array("supplied_during_conversion", fallback_period) is None
        )
        assert ("supplied_during_conversion", fallback_period) not in (
            simulation._fast_cache
        )
    assert not simulation._open_frames


@pytest.mark.parametrize(
    ("definition_period", "quantity_type", "value_type", "method", "formula_result"),
    [
        pytest.param(
            periods.YEAR, QuantityType.STOCK, float, "calculate", None, id="stock-month"
        ),
        pytest.param(
            periods.YEAR,
            QuantityType.STOCK,
            float,
            "calculate_divide",
            None,
            id="stock-divide",
        ),
        pytest.param(
            periods.MONTH, QuantityType.STOCK, float, "calculate", 7, id="stock-year"
        ),
        pytest.param(
            periods.YEAR,
            QuantityType.FLOW,
            int,
            "calculate",
            None,
            id="int-fallback-month",
        ),
        pytest.param(
            periods.YEAR,
            QuantityType.FLOW,
            int,
            "calculate_divide",
            None,
            id="int-fallback-divide",
        ),
        pytest.param(
            periods.YEAR,
            QuantityType.FLOW,
            int,
            "calculate",
            84,
            id="int-formula-month",
        ),
        pytest.param(
            periods.YEAR,
            QuantityType.FLOW,
            int,
            "calculate_divide",
            84,
            id="int-formula-divide",
        ),
    ],
)
def test_conversion_boundaries_preserve_input_supplied_during_calculation(
    definition_period, quantity_type, value_type, method, formula_result
):
    requested = "2020" if definition_period == periods.MONTH else "2020-02"
    supplied = 120 if definition_period == periods.MONTH else 123

    def formula(person, period):
        if definition_period == periods.YEAR or period.start.month == 12:
            person.simulation.set_input(
                "supplied_at_conversion_boundary", requested, [supplied]
            )
        # A real result distinguishes STOCK's selected December value and
        # integer DIVIDE's floating result from the newly supplied input.
        if formula_result is not None:
            return np.full(person.count, formula_result)
        return None

    system = CountryTaxBenefitSystem()
    system.auto_carry_over_input_variables = True
    system.add_variable(
        type(
            "supplied_at_conversion_boundary",
            (Variable,),
            {
                "value_type": value_type,
                "entity": entities.Person,
                "label": "Input supplied at a period conversion boundary",
                "definition_period": definition_period,
                "quantity_type": quantity_type,
                "set_input": None,
                "formula": formula,
            },
        )
    )
    simulation = SimulationBuilder().build_default_simulation(system)

    assert getattr(simulation, method)(
        "supplied_at_conversion_boundary", requested
    ).tolist() == [supplied]
    holder = simulation.get_holder("supplied_at_conversion_boundary")
    assert holder._is_input(periods.period(requested), simulation.branch_name)
    assert simulation.get_array(
        "supplied_at_conversion_boundary", requested
    ).tolist() == [supplied]
    if formula_result is None:
        assert simulation.get_array("supplied_at_conversion_boundary", "2020") is None
        assert ("supplied_at_conversion_boundary", periods.period("2020")) not in (
            simulation._fast_cache
        )
    assert not simulation._open_frames


def test_formula_using_uncached_fallback_still_keeps_its_fixed_point():
    simulation, calls = _fallback_simulation()

    def outer(person, period):
        return person("carried", period) + 1

    simulation.tax_benefit_system.add_variable(
        _variable("fp_fallback_outer", periods.YEAR, outer)
    )
    assert simulation.calculate("fp_fallback_outer", "2020").tolist() == [1.0]
    assert len(calls) == 2
    assert simulation.get_array("carried", "2020") is None
    assert simulation.get_array("fp_fallback_outer", "2020").tolist() == [1.0]


def test_retry_can_cache_a_formula_result_after_an_uncached_fallback():
    simulation, calls = _fallback_simulation()
    original = simulation.tax_benefit_system.get_variable("carried").get_formula("2020")

    def carried(person, period):
        original(person, period)
        if len(calls) > 1:
            return np.full(person.count, 7.0)
        return None

    simulation.tax_benefit_system.update_variable(
        _variable("carried", periods.YEAR, carried)
    )
    assert simulation.calculate("carried", "2020").tolist() == [7.0]
    assert len(calls) == 3
    assert simulation.get_array("carried", "2020").tolist() == [7.0]
    assert simulation.calculate("carried", "2020").tolist() == [7.0]
    assert len(calls) == 3


@pytest.mark.parametrize("method", ["calculate", "calculate_divide"])
def test_converted_retry_can_cache_a_real_result_after_fallback(method):
    simulation, calls = _fallback_simulation()
    original = simulation.tax_benefit_system.get_variable("carried").get_formula("2020")

    def carried(person, period):
        original(person, period)
        if len(calls) > 1:
            return np.full(person.count, 84.0)
        return None

    simulation.tax_benefit_system.update_variable(
        _variable("carried", periods.YEAR, carried)
    )
    assert getattr(simulation, method)("carried", "2020-01").tolist() == [7.0]
    assert len(calls) == 3
    assert simulation.get_array("carried", "2020-01").tolist() == [7.0]
    assert simulation.calculate("carried", "2020-01").tolist() == [7.0]
    assert len(calls) == 3


@pytest.mark.parametrize("method", ["calculate", "calculate_add"])
def test_sum_retains_fallback_status_if_a_later_term_recalculates_its_source(method):
    simulation, _ = _fallback_simulation(definition_period=periods.MONTH)

    def carried(person, period):
        if period.start.month == 2:
            # January's already-returned fallback remains a term of the sum,
            # even though its current calculation now reads a real input.
            person.simulation.set_input("carried", "2020-01", [12])
            person.simulation.calculate("carried", "2020-01")

    simulation.tax_benefit_system.update_variable(
        _variable("carried", periods.MONTH, carried)
    )
    assert getattr(simulation, method)("carried", "2020").tolist() == [132.0]
    assert simulation.get_array("carried", "2020") is None
    assert ("carried", periods.period("2020")) not in simulation._fast_cache
    assert getattr(simulation, method)("carried", "2020").tolist() == [144.0]
    assert simulation.get_array("carried", "2020").tolist() == [144.0]


def _assert_settled(simulation, calls, expected, *, kept_in_holder=True):
    result = simulation.calculate("fp_outer", "2020")
    np.testing.assert_array_equal(result, expected)
    assert len(calls) == 2
    stored = simulation.get_array("fp_outer", "2020")
    if kept_in_holder:
        np.testing.assert_array_equal(stored, expected)
    else:
        assert stored is None
    completed = len(calls)
    np.testing.assert_array_equal(simulation.calculate("fp_outer", "2020"), expected)
    assert len(calls) == completed


@pytest.mark.parametrize("cache_mode", ["disk", "drop", "blacklist"])
def test_fixed_point_respects_holder_storage_restrictions(cache_mode):
    values = [0.0, 40.0]
    simulation, calls = _simulation(values, cache_mode=cache_mode)
    holder = simulation.get_holder("fp_outer")
    assert holder._do_not_store == (cache_mode == "drop")
    if cache_mode == "disk":
        assert holder._on_disk_storable
    _assert_settled(
        simulation,
        calls,
        _input_first_result(values),
        kept_in_holder=cache_mode == "disk",
    )
    if cache_mode == "disk":
        assert holder._memory_storage.get("2020") is None
        np.testing.assert_array_equal(
            holder._disk_storage.get("2020"), _input_first_result(values)
        )


@pytest.mark.parametrize("delete_derived", [False, True])
@pytest.mark.parametrize("recreate_branch", [False, True])
def test_branch_delete_read_set_reaches_a_cached_fixed_point(
    delete_derived, recreate_branch
):
    values = [-20.0, 0.0, 40.0]
    simulation, calls = _simulation(
        values, delete_derived=delete_derived, recreate_branch=recreate_branch
    )
    _assert_settled(simulation, calls, _input_first_result(values))


@pytest.mark.parametrize("branch_depth", [1, 2, 3])
def test_reused_branch_settles_in_two_attempts(branch_depth):
    values = [-20.0, 0.0, 40.0]
    simulation, calls = _simulation(values, branch_depth=branch_depth)
    _assert_settled(simulation, calls, _input_first_result(values))


def test_replacing_reused_branch_registration_keeps_saved_snapshot_distinct():
    simulation, _ = _simulation([1.0])
    calls = []
    saved = simulation.get_branch("persistent")
    saved.set_input("fp_x", "2020", np.array([0.0]))
    saved.set_input("fp_cap", "2020", np.array([5.0]))
    del simulation.branches["persistent"]

    def outer(person, period):
        calls.append(str(period))
        simulation = person.simulation
        person("fp_cap", period)
        branch = simulation.get_branch("persistent")
        old_cap = branch.calculate("fp_cap", period)
        branch.delete_arrays("fp_cap")
        maximum = branch.calculate("fp_base", period)
        branch.set_input("fp_cap", period, maximum)
        # The repeated transition swaps the registered reader to an older
        # snapshot with different inputs. Its next result must still be read.
        if np.all(old_cap <= maximum):
            simulation.branches["persistent"] = saved
        return np.minimum(branch.calculate("fp_x", period), 1)

    simulation.tax_benefit_system.add_variable(
        _variable("fp_registration_outer", periods.YEAR, outer)
    )
    assert simulation.calculate("fp_registration_outer", "2020").tolist() == [0.0]
    assert len(calls) == 4
    assert simulation.get_array("fp_registration_outer", "2020").tolist() == [0.0]
    assert simulation.calculate("fp_registration_outer", "2020").tolist() == [0.0]
    assert len(calls) == 4


def test_fixed_point_without_fast_cache_attribute():
    values = [0.0, 40.0]
    simulation, calls = _simulation(values)
    del simulation._fast_cache
    _assert_settled(simulation, calls, _input_first_result(values))


def test_repeated_result_with_alternating_inputs_is_not_a_fixed_point():
    # Both caps produce zero, but the mutations differ on every attempt.
    simulation, calls = _simulation([0.0], alternating=True)
    budget = simulation_module._RERUNS_AFTER_INPUT_CHANGE + 1
    for calculation in (1, 2):
        assert simulation.calculate("fp_outer", "2020").tolist() == [0.0]
        assert len(calls) == calculation * budget
        assert simulation.get_array("fp_outer", "2020") is None


def test_masked_inputs_cannot_certify_a_fixed_point_from_backing_bytes():
    simulation, calls = _simulation([0.0], masked_inputs=True)
    assert simulation.calculate("fp_outer", "2020").tolist() == [0.0]
    assert len(calls) == simulation_module._RERUNS_AFTER_INPUT_CHANGE + 1
    assert simulation.get_array("fp_outer", "2020") is None


@pytest.mark.parametrize("thread_operation", ["read", "change"])
def test_untracked_thread_operation_cannot_certify_a_fixed_point(thread_operation):
    simulation, calls = _simulation([40.0], thread_operation=thread_operation)
    np.testing.assert_array_equal(
        simulation.calculate("fp_outer", "2020"), _input_first_result([40.0])
    )
    assert len(calls) == simulation_module._RERUNS_AFTER_INPUT_CHANGE + 1
    assert simulation.get_array("fp_outer", "2020") is None


def test_untracked_thread_write_before_first_read_cannot_certify_a_fixed_point():
    # The write's epoch precedes every read, so checking intervening drops
    # alone cannot establish that the formula observed every input mutation.
    simulation, calls = _simulation([40.0], thread_operation="before_read")
    np.testing.assert_array_equal(
        simulation.calculate("fp_outer", "2020"), _input_first_result([41.0])
    )
    assert len(calls) == simulation_module._RERUNS_AFTER_INPUT_CHANGE + 1
    assert simulation.get_array("fp_outer", "2020") is None


def test_distinct_clones_with_the_same_branch_path_do_not_prove_a_fixed_point():
    # A direct branch clone retains its parent's branch name and ancestry.
    # One indistinguishable set(path, x, 0) per run changes a different clone:
    # the first two results equal 1, but the third becomes 0.
    clones = []
    calls = []

    def outer(person, period):
        calls.append(str(period))
        previous = [clone.calculate("fp_clone_x", period) for clone in clones]
        largest = int(np.argmax([value[0] for value in previous]))
        clones[largest].set_input("fp_clone_x", period, np.zeros(person.count))
        return clones[0].calculate("fp_clone_x", period)

    system = CountryTaxBenefitSystem()
    system.add_variables(
        _variable("fp_clone_x", periods.YEAR),
        _variable("fp_clone_outer", periods.YEAR, outer),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("fp_clone_x", "2020", np.array([0.0]))
    original = simulation.get_branch("same_path")
    clones.extend([original, original.clone(), original.clone()])
    for clone, value in zip(clones, (1.0, 2.0, 3.0), strict=False):
        clone.set_input("fp_clone_x", "2020", np.array([value]))

    assert simulation.calculate("fp_clone_outer", "2020").tolist() == [0.0]
    assert len(calls) == 4
    assert simulation.get_array("fp_clone_outer", "2020").tolist() == [0.0]
    assert simulation.calculate("fp_clone_outer", "2020").tolist() == [0.0]
    assert len(calls) == 4


def test_rotating_same_path_clones_do_not_prove_a_fixed_point_between_attempts():
    # Only one clone is read and changed per attempt. The next clone comes
    # from an input, so the first two identical set(path, x, 0) transitions
    # and results must not hide the third clone's different state.
    clones = []
    calls = []

    def outer(person, period):
        calls.append(str(period))
        simulation = person.simulation
        branch = simulation.get_branch("same_path")
        previous = branch.calculate("fp_rotate_x", period)
        next_clone = int(branch.calculate("fp_rotate_next", period)[0])
        branch.set_input("fp_rotate_x", period, np.zeros(person.count))
        simulation.branches["same_path"] = clones[next_clone]
        return np.minimum(previous, 1)

    system = CountryTaxBenefitSystem()
    system.add_variables(
        _variable("fp_rotate_x", periods.YEAR),
        _variable("fp_rotate_next", periods.YEAR),
        _variable("fp_rotate_outer", periods.YEAR, outer),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("fp_rotate_x", "2020", np.array([0.0]))
    original = simulation.get_branch("same_path")
    clones.extend([original, original.clone(), original.clone()])
    for next_clone, (clone, value) in enumerate(
        zip(clones, (1.0, 2.0, 0.0), strict=False), 1
    ):
        clone.set_input("fp_rotate_x", "2020", np.array([value]))
        clone.set_input("fp_rotate_next", "2020", np.array([next_clone % 3]))

    assert simulation.calculate("fp_rotate_outer", "2020").tolist() == [0.0]
    assert len(calls) == 3
    assert simulation.get_array("fp_rotate_outer", "2020").tolist() == [0.0]
    assert simulation.calculate("fp_rotate_outer", "2020").tolist() == [0.0]
    assert len(calls) == 3


def test_own_period_input_wins_over_a_branch_reset_formula_result():
    simulation, calls = _simulation([40.0], own_input=True)
    assert simulation.calculate("fp_outer", "2020").tolist() == [9.0]
    holder = simulation.get_holder("fp_outer")
    assert holder._is_input(periods.period("2020"), "default")
    assert holder.get_array("2020").tolist() == [9.0]
    completed = len(calls)
    assert simulation.calculate("fp_outer", "2020").tolist() == [9.0]
    assert len(calls) == completed


def test_calculate_add_keeps_a_sum_after_persistent_branch_resets_settle():
    values = [0.0, 40.0]
    simulation, calls = _simulation(values, definition_period=periods.MONTH)
    expected = 12 * _input_first_result(values)
    np.testing.assert_array_equal(
        simulation.calculate_add("fp_outer", "2020"), expected
    )
    assert len(calls) == 24
    np.testing.assert_array_equal(simulation.get_array("fp_outer", "2020"), expected)
    completed = len(calls)
    np.testing.assert_array_equal(simulation.calculate("fp_outer", "2020"), expected)
    assert len(calls) == completed


@pytest.mark.parametrize("saved_recreations", [False, True])
def test_rotating_read_only_clones_do_not_prove_a_fixed_point_between_attempts(
    saved_recreations,
):
    # The mutations and first two results match, but they read different
    # direct clones. The third reader's zero must not be hidden by caching.
    simulation, _ = _simulation([0.0])
    clones = []
    calls = []

    def outer(person, period):
        calls.append(str(period))
        simulation = person.simulation
        branch = simulation.get_branch("same_path")
        previous = branch.calculate("fp_rotate_x", period)
        next_clone = int(branch.calculate("fp_rotate_next", period)[0])
        simulation.branches["same_path"] = clones[next_clone]
        person("fp_cap", period)
        persistent = simulation.get_branch("persistent")
        persistent.delete_arrays("fp_cap")
        maximum = persistent.calculate("fp_base", period)
        persistent.set_input("fp_cap", period, maximum)
        return np.minimum(previous, 1)

    system = simulation.tax_benefit_system
    system.add_variables(
        _variable("fp_rotate_x", periods.YEAR),
        _variable("fp_rotate_next", periods.YEAR),
        _variable("fp_rotate_outer", periods.YEAR, outer),
    )
    simulation.set_input("fp_rotate_x", "2020", np.array([0.0]))
    original = simulation.get_branch("same_path")
    clones.append(original)
    for _ in range(2):
        if saved_recreations:
            del simulation.branches["same_path"]
            clones.append(simulation.get_branch("same_path"))
        else:
            clones.append(original.clone())
    for next_clone, (clone, value) in enumerate(
        zip(clones, (1.0, 2.0, 0.0), strict=False), 1
    ):
        clone.set_input("fp_rotate_x", "2020", np.array([value]))
        clone.set_input("fp_rotate_next", "2020", np.array([min(next_clone, 2)]))
    simulation.branches["same_path"] = original

    assert simulation.calculate("fp_rotate_outer", "2020").tolist() == [0.0]
    assert 3 <= len(calls) <= 4
    assert simulation.get_array("fp_rotate_outer", "2020").tolist() == [0.0]
    completed = len(calls)
    assert simulation.calculate("fp_rotate_outer", "2020").tolist() == [0.0]
    assert len(calls) == completed
