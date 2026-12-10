"""The dependency recorder: what each stored value was calculated from.

``Simulation.record_dependencies`` records, for every value core stores while
the block runs, in the simulation and its branches, a key (the branch path of
the simulation that stored it, the variable and the period) and what the
value was calculated from: the stored values and calculations it read, the
parameter paths it read, the declared current-law calls its formula made, and
the other cases a seeded reform run needs (inputs formulas set on branches,
branches made again, values stored twice, store-history marks, system
changes, and simulations a formula made). It keeps keys and edges only, never
arrays. ``order_only_check`` marks stored-value checks that only decide
calculation order. The record saves to a gzipped JSON file and loads back
unchanged.
"""

from __future__ import annotations

import importlib
import importlib.util

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.country_template import Simulation as TemplateSimulation
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.errors import CycleError
from policyengine_core.holders import Holder
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.tracers import SimpleTracer
from policyengine_core.variables import QuantityType, Variable

YEAR = "2022"
JANUARY = "2022-01"
ROOT = ("default",)

SITUATION = {
    "persons": {
        "a": {"salary": {YEAR: 48000.0}, "age": {JANUARY: 40}},
        "b": {"salary": {YEAR: 12000.0}, "age": {JANUARY: 20}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


# ----- Helpers ----- #


def _module(name):
    """A module this change adds; an assertion fails while it does not exist."""
    spec = importlib.util.find_spec(name)
    assert spec is not None, f"{name} does not exist"
    return importlib.import_module(name)


def _record_module():
    return _module("policyengine_core.simulations.dependency_record")


def _recorder_module():
    return _module("policyengine_core.tracers.dependency_recorder")


def _key(branch_path, variable, period):
    return _record_module().DependencyKey.of(tuple(branch_path), variable, period)


def _recording(simulation):
    """``simulation.record_dependencies()``; an assertion fails while it does not exist."""
    assert hasattr(simulation, "record_dependencies"), "record_dependencies is missing"
    return simulation.record_dependencies()


def _person_variable(
    name,
    formula=None,
    definition_period=periods.MONTH,
    value_type=float,
    **attributes,
):
    attributes.update(
        {
            "value_type": value_type,
            "entity": entities.Person,
            "definition_period": definition_period,
            "label": name,
        }
    )
    if formula is not None:
        attributes["formula"] = formula
    return type(name, (Variable,), attributes)


def _system_with(*variables):
    system = CountryTaxBenefitSystem()
    system.add_variables(*variables)
    return system


def _simulation(system=None, situation=SITUATION):
    return SimulationBuilder().build_from_entities(
        system if system is not None else CountryTaxBenefitSystem(), situation
    )


def _record_of(recorder, branch_path, variable, period):
    record = recorder.record()
    key = _key(branch_path, variable, period)
    assert key in record.keys, sorted(str(found) for found in record.keys)
    return record.keys[key]


# ----- Switching recording on and off ----- #


def test_recorded_run_matches_an_unrecorded_run_and_leaves_nothing_behind():
    unrecorded = _simulation()
    recorded = _simulation()
    variables = ["income_tax", "disposable_income", "basic_income", "total_taxes"]

    with _recording(recorded) as recorder:
        recorded_values = [recorded.calculate(name, JANUARY) for name in variables]

    for name, value in zip(variables, recorded_values):
        assert np.array_equal(value, unrecorded.calculate(name, JANUARY)), name
    assert recorder.record().keys
    # Afterwards the simulation is as it was: untraced, with a plain tracer
    # and no recorder; one never recorded has none either.
    assert "_dependency_recorder" not in recorded.__dict__
    assert "_dependency_recorder" not in unrecorded.__dict__
    assert recorded.trace is False
    assert type(recorded.tracer) is SimpleTracer


def test_recording_refuses_a_simulation_already_recorded():
    simulation = _simulation()
    with _recording(simulation):
        with pytest.raises(RuntimeError):
            with simulation.record_dependencies():
                pass


def test_trace_set_true_inside_the_block_keeps_the_recorder():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.trace = True
        assert simulation.tracer is recorder
        simulation.calculate("income_tax", JANUARY)
    assert _key(ROOT, "income_tax", JANUARY) in recorder.record().keys


# ----- Keys for every stored value ----- #


def _stored_values(simulation):
    """(variable, storage key) for every value ``simulation`` itself stores."""
    stored = set()
    for population in simulation.populations.values():
        for name, holder in population._holders.items():
            for (
                branch_name,
                period,
            ) in holder._memory_storage.get_known_branch_periods():
                if branch_name == simulation.branch_name:
                    stored.add((name, period))
    return stored


def test_every_value_calculated_while_recording_has_a_key():
    def branching(person, period, parameters):
        branch = person.simulation.get_branch("raised")
        branch.set_input("salary", period, person("salary", period) * 2)
        return branch.calculate("income_tax", period)

    system = _system_with(_person_variable("branching", branching))
    simulation = _simulation(system)
    stored_before = _stored_values(simulation)
    with _recording(simulation) as recorder:
        simulation.calculate("branching", JANUARY)
        simulation.calculate("disposable_income", JANUARY)
        simulation.calculate("total_benefits", JANUARY)
    record = recorder.record()

    owners = {ROOT: simulation, ("default", "raised"): simulation.branches["raised"]}
    found = 0
    for branch_path, owner in owners.items():
        stored = _stored_values(owner)
        if owner is simulation:
            stored -= stored_before
        for variable, period in stored:
            assert _key(branch_path, variable, period) in record.keys, (
                branch_path,
                variable,
                period,
            )
            found += 1
    assert found > 5


def test_child_calculation_and_parameter_reads_recorded():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.calculate("income_tax", JANUARY)

    income_tax = _record_of(recorder, ROOT, "income_tax", JANUARY)
    assert _key(ROOT, "salary", JANUARY) in income_tax.reads
    assert "taxes.income_tax_rate" in income_tax.parameter_paths
    assert income_tax.stored
    assert not income_tax.flagged


def test_stock_conversion_key_and_reads():
    def yearly_flag(person, period, parameters):
        threshold = parameters(period).general.age_of_majority
        return person("salary", period) > threshold

    def monthly_reader(person, period, parameters):
        return person("yearly_flag", period) * 1.0

    system = _system_with(
        _person_variable(
            "yearly_flag",
            yearly_flag,
            definition_period=periods.YEAR,
            value_type=bool,
            quantity_type=QuantityType.STOCK,
        ),
        _person_variable("monthly_reader", monthly_reader),
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("monthly_reader", JANUARY)

    # Asked for a month, core calculates the yearly stock for the year: the
    # year's key has its own reads, not filed under the month's reader.
    yearly = _record_of(recorder, ROOT, "yearly_flag", YEAR)
    assert _key(ROOT, "salary", YEAR) in yearly.reads
    assert "general.age_of_majority" in yearly.parameter_paths
    reader = _record_of(recorder, ROOT, "monthly_reader", JANUARY)
    assert _key(ROOT, "yearly_flag", YEAR) in reader.reads
    assert "general.age_of_majority" not in reader.parameter_paths
    assert _key(ROOT, "salary", YEAR) not in reader.reads


def test_add_and_divide_results_keyed():
    def monthly_amount(person, period, parameters):
        return person("salary", period) * parameters(period).taxes.income_tax_rate

    def yearly_amount(person, period, parameters):
        return person("salary", period) + 1

    def yearly_sum(person, period, parameters):
        return person("monthly_amount", period, options=["add"])

    def monthly_share(person, period, parameters):
        return person("yearly_amount", period, options=["divide"])

    system = _system_with(
        _person_variable("monthly_amount", monthly_amount),
        _person_variable(
            "yearly_amount", yearly_amount, definition_period=periods.YEAR
        ),
        _person_variable("yearly_sum", yearly_sum, definition_period=periods.YEAR),
        _person_variable("monthly_share", monthly_share),
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("yearly_sum", YEAR)
        simulation.calculate("monthly_share", JANUARY)

    # The sum is stored at the year, linked to the twelve months it adds.
    summed = _record_of(recorder, ROOT, "monthly_amount", YEAR)
    months = periods.period(YEAR).get_subperiods(periods.MONTH)
    assert {_key(ROOT, "monthly_amount", month) for month in months} <= set(
        summed.reads
    )
    assert (
        _key(ROOT, "monthly_amount", YEAR)
        in _record_of(recorder, ROOT, "yearly_sum", YEAR).reads
    )
    # The twelfth is stored at the month, linked to the year it divides.
    divided = _record_of(recorder, ROOT, "yearly_amount", JANUARY)
    assert _key(ROOT, "yearly_amount", YEAR) in divided.reads
    assert (
        _key(ROOT, "yearly_amount", JANUARY)
        in _record_of(recorder, ROOT, "monthly_share", JANUARY).reads
    )


# ----- Branches ----- #


def _itemizing(person, period, parameters):
    branch = person.simulation.get_branch("itemizing")
    return branch.calculate("income_tax", period)


def _change_from_current_law(person, period, parameters):
    return person("itemizing_tax", period) - person.current_law("itemizing_tax", period)


class ItemizingSystem(CountryTaxBenefitSystem):
    def __init__(self, reform=None):
        super().__init__(reform=reform)
        self.add_variables(
            _person_variable("itemizing_tax", _itemizing, current_law_read=True),
            _person_variable("change_from_current_law", _change_from_current_law),
        )


class ItemizingSimulation(TemplateSimulation):
    default_tax_benefit_system = ItemizingSystem
    default_tax_benefit_system_instance = ItemizingSystem()


def test_branch_path_distinguishes_nested_branches():
    reform = {"taxes.income_tax_rate": {"2022-01-01": 0.4}}
    simulation = ItemizingSimulation(situation=SITUATION, reform=reform)
    with _recording(simulation) as recorder:
        simulation.calculate("change_from_current_law", JANUARY)
    record = recorder.record()

    # Each simulation's formula made its own "itemizing" branch: the reform
    # simulation's, and the current-law copy's (itself a branch, "baseline").
    reform_branch = _key(("default", "itemizing"), "income_tax", JANUARY)
    current_law_branch = _key(
        ("default", "baseline", "itemizing"), "income_tax", JANUARY
    )
    assert reform_branch in record.keys
    assert current_law_branch in record.keys
    assert record.branch_creations[("default", "itemizing")] == 1
    assert record.branch_creations[("default", "baseline")] == 1
    assert record.branch_creations[("default", "baseline", "itemizing")] == 1
    change = record.keys[_key(ROOT, "change_from_current_law", JANUARY)]
    assert change.flagged
    assert ("current_law", "itemizing_tax") in {
        (call.call, call.variable) for call in change.current_law_calls
    }
    assert _key(("default", "baseline"), "itemizing_tax", JANUARY) in change.reads


def test_parent_branch_read_linked():
    def reads_on_branch(person, period, parameters):
        person("income_tax", period)  # stored on the root first
        branch = person.simulation.get_branch("child")
        return branch.calculate("disposable_income", period)

    system = _system_with(_person_variable("reads_on_branch", reads_on_branch))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("reads_on_branch", JANUARY)

    branch_value = _record_of(
        recorder, ("default", "child"), "disposable_income", JANUARY
    )
    # The branch read the value its parent stored: the edge goes to the
    # parent's key, not to a key of the branch's own.
    assert _key(ROOT, "income_tax", JANUARY) in branch_value.reads
    assert (
        _key(("default", "child"), "income_tax", JANUARY) not in recorder.record().keys
    )


def test_branch_input_linked_to_setter_reads():
    def sets_branch_input(person, period, parameters):
        tax = person("income_tax", period)
        branch = person.simulation.get_branch("raised")
        branch.set_input("salary", period, person("salary", period) + tax)
        return branch.calculate("disposable_income", period)

    system = _system_with(_person_variable("sets_branch_input", sets_branch_input))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("sets_branch_input", JANUARY)

    branch_input = _key(("default", "raised"), "salary", JANUARY)
    setter = _record_of(recorder, ROOT, "sets_branch_input", JANUARY)
    assert branch_input in setter.branch_inputs
    input_record = recorder.record().keys[branch_input]
    assert input_record.is_input
    assert _key(ROOT, "income_tax", JANUARY) in input_record.reads
    assert _key(ROOT, "sets_branch_input", JANUARY) in input_record.reads
    # What the branch calculated from it reads the branch's input.
    branch_value = _record_of(
        recorder, ("default", "raised"), "disposable_income", JANUARY
    )
    assert not branch_value.is_input
    assert any(
        branch_input in record.reads
        for key, record in recorder.record().keys.items()
        if key.branch_path == ("default", "raised")
    )


def test_branch_recreated_counted():
    def recreates(person, period, parameters):
        simulation = person.simulation
        simulation.get_branch("override").calculate("income_tax", period)
        del simulation.branches["override"]
        return simulation.get_branch("override").calculate("income_tax", period)

    system = _system_with(_person_variable("recreates", recreates))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("recreates", JANUARY)
    assert recorder.record().branch_creations[("default", "override")] == 2


def test_key_stored_twice_marked():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        branch = simulation.get_branch("override")
        branch.set_input("rent", JANUARY, np.array([500.0]))
        branch.set_input("rent", JANUARY, np.array([500.0]))
        branch.set_input("salary", JANUARY, np.array([1000.0, 2000.0]))
        branch.set_input("salary", JANUARY, np.array([3000.0, 2000.0]))
    record = recorder.record()
    assert not record.keys[_key(("default", "override"), "rent", JANUARY)].stored_twice
    assert record.keys[_key(("default", "override"), "salary", JANUARY)].stored_twice


def test_system_change_recorded():
    def neutralises(person, period, parameters):
        tax = person("income_tax", period)
        branch = person.simulation.get_branch("no_basic_income", clone_system=True)
        branch.tax_benefit_system.neutralize_variable("basic_income")
        return branch.calculate("disposable_income", period) + tax * 0

    system = _system_with(_person_variable("neutralises", neutralises))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("neutralises", JANUARY)

    change = recorder.record().system_changes[("default", "no_basic_income")]
    assert _key(ROOT, "neutralises", JANUARY) in change.changed_by
    assert _key(ROOT, "income_tax", JANUARY) in change.reads


def test_simulation_created_in_formula_flagged():
    def builds_simulation(person, period, parameters):
        other = person.simulation.clone()
        return other.calculate("income_tax", period)

    system = _system_with(
        _person_variable("builds_simulation", builds_simulation),
        _person_variable(
            "ordinary", lambda person, period, parameters: person("salary", period)
        ),
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("builds_simulation", JANUARY)
        simulation.calculate("ordinary", JANUARY)
    assert _record_of(recorder, ROOT, "builds_simulation", JANUARY).created_simulation
    assert not _record_of(recorder, ROOT, "ordinary", JANUARY).created_simulation


# ----- Stored-value reads and the order-only marker ----- #


def test_stored_value_read_recorded_and_order_only_marker():
    def reads_stored(person, period, parameters):
        person("income_tax", period)
        stored = person.simulation.get_holder("income_tax").get_array(period)
        return stored * 2

    def checks_order(person, period, parameters):
        person("income_tax", period)
        order_only_check = _recorder_module().order_only_check
        with order_only_check():
            known = person.simulation.get_holder("income_tax").get_array(period)
            periods_known = person.simulation.get_known_periods("basic_income")
        return person("salary", period) * (known is not None) * len(periods_known)

    system = _system_with(
        _person_variable("reads_stored", reads_stored),
        _person_variable("checks_order", checks_order),
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("reads_stored", JANUARY)
        simulation.calculate("checks_order", JANUARY)

    income_tax = _key(ROOT, "income_tax", JANUARY)
    assert income_tax in _record_of(recorder, ROOT, "reads_stored", JANUARY).reads
    checker = _record_of(recorder, ROOT, "checks_order", JANUARY)
    assert income_tax in checker.order_only_reads
    known_periods = _record_module().KnownPeriodsRead(ROOT, "basic_income")
    assert known_periods in checker.order_only_known_periods
    assert known_periods not in checker.known_periods_reads
    assert (
        income_tax
        not in _record_of(recorder, ROOT, "reads_stored", JANUARY).order_only_reads
    )
    # The calculation it made before the marker is still a read.
    assert income_tax in checker.reads
    assert _module("policyengine_core.simulations").order_only_check is (
        _recorder_module().order_only_check
    )


def test_known_periods_read_recorded():
    def lists_periods(person, period, parameters):
        known = person.simulation.get_holder("salary").get_known_periods()
        return person("salary", period) * len(known)

    system = _system_with(_person_variable("lists_periods", lists_periods))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("lists_periods", JANUARY)
    reader = _record_of(recorder, ROOT, "lists_periods", JANUARY)
    assert (
        _record_module().KnownPeriodsRead(ROOT, "salary") in reader.known_periods_reads
    )


# ----- Store-history marks ----- #


def test_store_history_marks_recorded(monkeypatch):
    import policyengine_core.simulations.simulation as simulation_module

    record_module = _record_module()
    uprated = _person_variable(
        "uprated_rent",
        definition_period=periods.YEAR,
        uprating="taxes.income_tax_rate",
    )

    def reads_uprated(person, period, parameters):
        return person("uprated_rent", period)

    def writes_record(person, period, parameters):
        # As a country package's helper may: a store-history record with no
        # value stored behind it.
        holder = person.simulation.get_holder("rent_record")
        holder._record_store(periods.period(period), next_sequence_number())
        return person("salary", period)

    system = _system_with(
        uprated,
        _person_variable(
            "reads_uprated", reads_uprated, definition_period=periods.YEAR
        ),
        _person_variable("rent_record"),
        _person_variable("writes_record", writes_record),
    )
    simulation = _simulation(system)
    simulation.set_input("uprated_rent", "2021", np.array([100.0, 200.0]))
    # Setting inputs marks the system's data modified, which turns
    # macro-cache reads off.
    simulation.tax_benefit_system.data_modified = False

    class CachedIncomeTax:
        def __init__(self, tax_benefit_system):
            pass

        def set_cache_path(self, *args):
            pass

        def get_cache_path(self):
            return type("Path", (), {"exists": lambda self: True})()

        def get_cache_value(self, path):
            return np.array([100.0, 100.0], dtype=np.float32)

    monkeypatch.setattr(simulation_module, "SimulationMacroCache", CachedIncomeTax)
    simulation.macro_cache_read = True
    simulation.dataset = type(
        "Dataset", (), {"file_path": simulation_module.Path("cache"), "name": "d"}
    )()
    monkeypatch.setattr(
        type(simulation),
        "check_macro_cache",
        lambda self, variable, period: variable == "income_tax",
    )

    with _recording(simulation) as recorder:
        simulation.calculate("reads_uprated", YEAR)
        simulation.calculate("disposable_income", JANUARY)
        simulation.calculate("writes_record", JANUARY)

    uprated_value = _record_of(recorder, ROOT, "uprated_rent", YEAR)
    assert record_module.StoreMark(record_module.DERIVED, "uprated_rent") in (
        uprated_value.store_marks
    )
    assert uprated_value.stored
    assert "taxes.income_tax_rate" in uprated_value.parameter_paths
    # A macro-cache value is recorded with unknown sources and no stored value.
    macro_value = _record_of(recorder, ROOT, "income_tax", JANUARY)
    assert record_module.StoreMark(record_module.UNKNOWN_SOURCES) in (
        macro_value.store_marks
    )
    assert record_module.StoreMark(record_module.NO_VALUE) in macro_value.store_marks
    assert not macro_value.stored
    assert (
        _key(ROOT, "income_tax", JANUARY)
        in _record_of(recorder, ROOT, "disposable_income", JANUARY).reads
    )
    # A record written by another variable's formula is that formula's work.
    no_value = _record_of(recorder, ROOT, "rent_record", JANUARY)
    assert record_module.StoreMark(record_module.NO_VALUE) in no_value.store_marks
    assert _key(ROOT, "writes_record", JANUARY) in no_value.reads


# ----- Declared current-law calls ----- #


def test_declared_current_law_call_flags_key():
    def asks(person, period, parameters):
        compares = person.simulation.compares_with_current_law
        return person("salary", period) * (2 if compares else 1)

    system = _system_with(_person_variable("asks", asks))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("asks", JANUARY)
        simulation.calculate("income_tax", JANUARY)

    record = recorder.record()
    asking = record.keys[_key(ROOT, "asks", JANUARY)]
    assert asking.flagged
    assert {call.call for call in asking.current_law_calls} == {
        "compares_with_current_law"
    }
    assert record.flagged_keys() == frozenset({_key(ROOT, "asks", JANUARY)})


# ----- The tracer stack and repeated runs ----- #


def test_tracer_stack_kept():
    def first(person, period, parameters):
        return person("second", period)

    def second(person, period, parameters):
        return person("first", period)

    later = _person_variable(
        "later",
        lambda person, period, parameters: person("salary", period),
        requires_computation_after="never_requested",
    )
    system = _system_with(
        _person_variable("first", first),
        _person_variable("second", second),
        _person_variable("never_requested"),
        later,
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        with pytest.raises(CycleError):
            simulation.calculate("first", JANUARY)
        assert recorder.stack == []
        with pytest.raises(ValueError, match="requires never_requested"):
            simulation.calculate("later", JANUARY)
        assert recorder.stack == []
        simulation.calculate("never_requested", JANUARY)
        simulation.calculate("later", JANUARY)


def test_repeated_runs_after_input_change():
    """A calculation run again after its formula changed an input keeps
    every run's reads, and the result kept has a key."""

    def result(person, period, parameters):
        source = person("source", period)
        if np.any(source != 3.0):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return source * 2 + parameters(period).taxes.income_tax_rate

    system = _system_with(
        _person_variable(
            "source",
            lambda person, period, parameters: np.ones(person.count),
            definition_period=periods.YEAR,
        ),
        _person_variable("result", result, definition_period=periods.YEAR),
    )
    branch = _simulation(system).get_branch("b")
    with _recording(branch) as recorder:
        np.testing.assert_allclose(branch.calculate("result", YEAR), [6.15, 6.15])

    result_record = _record_of(recorder, ("default", "b"), "result", YEAR)
    assert result_record.stored
    assert _key(("default", "b"), "source", YEAR) in result_record.reads
    assert "taxes.income_tax_rate" in result_record.parameter_paths
    # The formula replaced the value ``source`` stored with an input: the key
    # is now an input, stored twice, set by ``result``'s formula.
    source_record = _record_of(recorder, ("default", "b"), "source", YEAR)
    assert source_record.is_input
    assert source_record.stored_twice
    assert _key(("default", "b"), "result", YEAR) in source_record.reads
    assert _key(("default", "b"), "source", YEAR) not in source_record.reads
    assert recorder.stack == []


# ----- Country packages that replace core's methods ----- #


def test_values_stored_through_method_replacements_get_keys(monkeypatch):
    """A country package may replace core's methods with wrappers that call
    them, and store values through a wrapper of its own that never enters
    core's ``_calculate`` (policyengine-us does both)."""
    physical = {
        "calculate": Simulation._calculate,
        "cache_result": Simulation._cache_result,
        "get_array": Holder.get_array,
        "set": Holder._set,
    }

    def wrapped_calculate(simulation, variable_name, period=None):
        if (
            variable_name == "multi_year_total"
            and period is not None
            and period.size > 1
        ):
            holder = simulation.get_holder(variable_name)
            if holder.get_array(period, simulation.branch_name) is None:
                total = sum(
                    simulation.calculate("salary", year)
                    for year in period.get_subperiods(periods.YEAR)
                )
                holder.put_in_cache(total, period, simulation.branch_name, derived=True)
                return total
        return physical["calculate"](simulation, variable_name, period)

    monkeypatch.setattr(Simulation, "_calculate", wrapped_calculate)
    monkeypatch.setattr(
        Simulation,
        "_cache_result",
        lambda simulation, *arguments: physical["cache_result"](simulation, *arguments),
    )
    monkeypatch.setattr(
        Holder,
        "get_array",
        lambda holder, period, branch_name="default": physical["get_array"](
            holder, period, branch_name
        ),
    )
    monkeypatch.setattr(
        Holder,
        "_set",
        lambda holder, *arguments, **keywords: physical["set"](
            holder, *arguments, **keywords
        ),
    )

    def reads_multi_year(person, period, parameters):
        return person("multi_year_total", periods.period("year:2021:2"))

    system = _system_with(
        _person_variable("multi_year_total", definition_period=periods.YEAR),
        _person_variable(
            "reads_multi_year", reads_multi_year, definition_period=periods.YEAR
        ),
    )
    situation = {
        "persons": {
            "a": {"salary": {"2021": 1200.0, "2022": 2400.0}},
            "b": {"salary": {"2021": 0.0, "2022": 600.0}},
        },
        "households": {"h": {"parents": ["a", "b"]}},
    }
    simulation = _simulation(system, situation)
    with _recording(simulation) as recorder:
        simulation.calculate("reads_multi_year", YEAR)
        simulation.calculate("income_tax", JANUARY)

    total = _record_of(recorder, ROOT, "multi_year_total", "year:2021:2")
    assert total.stored
    assert {_key(ROOT, "salary", "2021"), _key(ROOT, "salary", "2022")} <= set(
        total.reads
    )
    assert (
        _key(ROOT, "multi_year_total", "year:2021:2")
        in _record_of(recorder, ROOT, "reads_multi_year", YEAR).reads
    )
    assert (
        "taxes.income_tax_rate"
        in _record_of(recorder, ROOT, "income_tax", JANUARY).parameter_paths
    )


def test_parameter_reads_through_a_traced_root_reach_the_recorder():
    """A country package may trace reads made on its parameter tree's root,
    giving the root the tracer its ``trace`` setter sees (policyengine-us's
    per-simulation root tracing): the recorder must be that tracer."""

    class RootTracingSimulation(TemplateSimulation):
        @property
        def trace(self):
            return Simulation.trace.fget(self)

        @trace.setter
        def trace(self, trace):
            Simulation.trace.fset(self, trace)
            system = self.__dict__.get("tax_benefit_system")
            if system is not None:
                root = system.parameters
                root.trace = bool(trace)
                root.tracer = self.tracer if trace else None
                root.branch_name = self.branch_name
                root._at_instant_cache = {}

    def reads_root(person, period, parameters):
        root = person.simulation.tax_benefit_system.parameters
        return person("salary", period) * root(period.start).general.age_of_majority

    system = _system_with(_person_variable("reads_root", reads_root))
    simulation = RootTracingSimulation(tax_benefit_system=system, situation=SITUATION)
    with _recording(simulation) as recorder:
        assert system.parameters.tracer is recorder
        simulation.calculate("reads_root", JANUARY)
    reader = _record_of(recorder, ROOT, "reads_root", JANUARY)
    assert "general.age_of_majority" in reader.parameter_paths
    assert system.parameters.trace is False


# ----- The record ----- #


def test_dependents_reverse_the_reads():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.calculate("income_tax", JANUARY)
    dependents = recorder.record().dependents()
    assert (
        _key(ROOT, "income_tax", JANUARY) in dependents[_key(ROOT, "salary", JANUARY)]
    )


def test_record_round_trip(tmp_path):
    record_module = _record_module()
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.calculate("disposable_income", JANUARY)
        simulation.calculate("total_taxes", JANUARY)
        simulation.get_branch("child").set_input("rent", JANUARY, np.array([10.0]))
    record = recorder.record()
    assert record.format_version == record_module.FORMAT_VERSION

    assert record_module.DependencyRecord.from_json(record.to_json()) == record
    path = tmp_path / "record.json.gz"
    record.save(path)
    with open(path, "rb") as file:
        assert file.read(2) == b"\x1f\x8b"  # gzip
    assert record_module.DependencyRecord.load(path) == record


def test_loading_a_record_of_another_format_version_fails(tmp_path):
    record_module = _record_module()
    data = record_module.DependencyRecord(keys={}).to_json()
    data["format_version"] = record_module.FORMAT_VERSION + 1
    with pytest.raises(ValueError, match="format version"):
        record_module.DependencyRecord.from_json(data)
