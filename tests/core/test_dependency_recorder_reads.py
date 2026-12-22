"""The dependency recorder: reads, marks, tracers, replaced methods and the record.

Stored-value reads and the order-only marker, store-history marks, declared
current-law calls, the tracer stack and repeated runs, country packages that
replace core's methods, and the record saved to a file. The other examples are
in ``test_dependency_recorder.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import Simulation as TemplateSimulation
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.errors import CycleError
from policyengine_core.holders import Holder
from policyengine_core.simulations import Simulation
from tests.fixtures.dependency_recorder import (
    FEBRUARY,
    JANUARY,
    ROOT,
    SITUATION,
    YEAR,
    _key,
    _module,
    _person_variable,
    _record_module,
    _record_of,
    _recorder_module,
    _recording,
    _simulation,
    _system_with,
)

# ----- Stored-value reads and the order-only marker ----- #


def test_calculation_in_a_simulation_another_recorder_records_is_flagged():
    """Check that a calculation in another recorder's simulation is flagged.

    The formula's record gets ``created_simulation``: a formula that
    calculates in a simulation recorded by another recorder used a simulation
    its own recorder does not record.
    """
    other = _simulation()

    def from_other(person, period, parameters):
        return other.calculate("income_tax", period)

    system = _system_with(_person_variable("from_other", from_other))
    simulation = _simulation(system)
    with _recording(other), _recording(simulation) as recorder:
        simulation.calculate("from_other", JANUARY)
    assert _record_of(recorder, ROOT, "from_other", JANUARY).created_simulation


def test_result_another_simulation_already_calculated_is_flagged():
    """Check that reading a result another simulation already calculated is flagged.

    The formula's record gets ``created_simulation``. A formula that reads a
    result an unrecorded simulation already calculated (served without
    calculating again, before the block or during it, alone or through
    ``calculate_add``) used a simulation its recorder does not record.
    """
    other = _simulation()
    other.calculate("income_tax", JANUARY)

    def first_reader(person, period, parameters):
        return other.calculate("income_tax", period)

    def reads_before_block(person, period, parameters):
        return other.calculate("income_tax", JANUARY)

    def second_reader(person, period, parameters):
        return other.calculate("income_tax", period)

    def adds_over_months(person, period, parameters):
        return other.calculate_add("income_tax", JANUARY)

    system = _system_with(
        _person_variable("first_reader", first_reader),
        _person_variable("reads_before_block", reads_before_block),
        _person_variable("second_reader", second_reader),
        _person_variable("adds_over_months", adds_over_months),
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("reads_before_block", JANUARY)
        simulation.calculate("first_reader", FEBRUARY)
        simulation.calculate("second_reader", FEBRUARY)
        simulation.calculate("adds_over_months", JANUARY)
    flagged = {
        name: _record_of(recorder, ROOT, name, period).created_simulation
        for name, period in [
            ("reads_before_block", JANUARY),
            ("first_reader", FEBRUARY),
            ("second_reader", FEBRUARY),
            ("adds_over_months", JANUARY),
        ]
    }
    assert flagged == dict.fromkeys(flagged, True)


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


def test_calculation_inside_order_only_check_records_its_own_reads():
    """Check that a calculation started in ``order_only_check`` records its own reads.

    Only the reads the code inside ``order_only_check`` makes itself are
    order-only: a calculation it starts is recorded as usual.
    """
    order_only_check = _recorder_module().order_only_check

    def checker(person, period, parameters):
        with order_only_check():
            person.simulation.get_holder("salary").get_known_periods()
            doubled = person("doubled_salary", period)
        return doubled

    system = _system_with(
        _person_variable(
            "doubled_salary",
            lambda person, period, parameters: person("salary", period) * 2,
        ),
        _person_variable("checker", checker),
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("checker", JANUARY)

    doubled = _record_of(recorder, ROOT, "doubled_salary", JANUARY)
    assert _key(ROOT, "salary", JANUARY) in doubled.reads
    assert doubled.order_only_reads == ()
    checker_record = _record_of(recorder, ROOT, "checker", JANUARY)
    assert _key(ROOT, "doubled_salary", JANUARY) in checker_record.reads
    known = _record_module().KnownPeriodsRead(ROOT, "salary")
    assert known in checker_record.order_only_known_periods
    assert known not in checker_record.known_periods_reads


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
    from policyengine_core.simulations import (
        _simulation_cached_calculation as cached_calculation_module,
    )
    from policyengine_core.simulations import (
        _simulation_calculation as calculation_module,
    )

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

    monkeypatch.setattr(calculation_module, "SimulationMacroCache", CachedIncomeTax)
    monkeypatch.setattr(
        cached_calculation_module, "SimulationMacroCache", CachedIncomeTax
    )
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
    # A record another variable's formula writes, with no value, is a mark
    # on that formula's key, naming the key it was written for; no key.
    writer = _record_of(recorder, ROOT, "writes_record", JANUARY)
    assert (
        record_module.StoreMark(
            record_module.STORE_RECORD, key=_key(ROOT, "rent_record", JANUARY)
        )
        in writer.store_marks
    )
    assert writer.stored
    assert _key(ROOT, "rent_record", JANUARY) not in recorder.record().keys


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
    with _recording(simulation):
        with pytest.raises(CycleError):
            simulation.calculate("first", JANUARY)
        assert simulation.tracer.stack == []
        with pytest.raises(ValueError, match="requires never_requested"):
            simulation.calculate("later", JANUARY)
        assert simulation.tracer.stack == []
        simulation.calculate("never_requested", JANUARY)
        simulation.calculate("later", JANUARY)


def test_memory_usage_while_recording():
    """Check that a recorded simulation reports how often each variable was requested.

    A traced simulation reports how often each variable was requested;
    a recorded one too.
    """
    simulation = _simulation()
    with _recording(simulation):
        simulation.calculate("income_tax", JANUARY)
        usage = simulation.get_memory_usage()
    assert usage["by_variable"]["income_tax"]["nb_requests"] >= 1


def test_recorded_run_keeps_each_untraced_branch_stack_apart():
    """Check that recording keeps each untraced branch's tracer stack apart.

    Each branch ``get_branch`` makes of an untraced simulation has its own
    tracer stack, so a branch named as one it was made under, calculating
    the same variable, is no cycle. Recording must not change that.
    """

    def outer(person, period, parameters):
        return person.simulation.get_branch("b").calculate("inner", period)

    def inner(person, period, parameters):
        simulation = person.simulation
        parent = getattr(simulation, "parent_branch", None)
        if parent is not None and parent.branch_name == "default":
            nested = simulation.get_branch("c").get_branch("b")
            return nested.calculate("inner", period)
        return person("salary", period)

    system = _system_with(
        _person_variable("outer", outer), _person_variable("inner", inner)
    )
    expected = _simulation(system).calculate("outer", JANUARY)
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        value = simulation.calculate("outer", JANUARY)
    assert np.array_equal(value, expected)
    assert _key(("default", "b", "c", "b"), "inner", JANUARY) in recorder.record().keys


def test_repeated_runs_after_input_change():
    """Check what is recorded for a calculation run again after an input change.

    A calculation run again after its formula changed an input keeps
    every run's reads, and the result kept has a key.
    """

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
    assert branch.tracer.stack == []


# ----- Country packages that replace core's methods ----- #


def test_values_stored_through_method_replacements_get_keys(monkeypatch):
    """Check that values stored through replaced core methods get keys.

    A country package may replace core's methods with wrappers that call
    them, and store values through a wrapper of its own that never enters
    core's ``_calculate`` (policyengine-us does both).
    """
    physical = {
        "calculate": Simulation._calculate,
        "cache_result": Simulation._cache_result,
        "get_array": Holder.get_array,
        "set": Holder._set,
        "record_store": Holder._record_store,
        "get_branch": Simulation.get_branch,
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
    monkeypatch.setattr(
        Holder,
        "_record_store",
        lambda holder, period, sequence_number: physical["record_store"](
            holder, period, sequence_number
        ),
    )
    monkeypatch.setattr(
        Simulation,
        "get_branch",
        lambda simulation, name="branch", clone_system=False: physical["get_branch"](
            simulation, name, clone_system
        ),
    )

    def reads_multi_year(person, period, parameters):
        return person("multi_year_total", periods.period("year:2021:2"))

    def on_branch(person, period, parameters):
        branch = person.simulation.get_branch("override")
        branch.set_input("salary", period, person("salary", period) + 100)
        return branch.calculate("income_tax", period)

    system = _system_with(
        _person_variable("multi_year_total", definition_period=periods.YEAR),
        _person_variable(
            "reads_multi_year", reads_multi_year, definition_period=periods.YEAR
        ),
        _person_variable("on_branch", on_branch),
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
        simulation.calculate("on_branch", JANUARY)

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
    override = ("default", "override")
    assert recorder.record().branch_creations[override] == 1
    branch_salary = _record_of(recorder, override, "salary", JANUARY)
    assert branch_salary.is_input
    assert _key(ROOT, "on_branch", JANUARY) in branch_salary.reads
    assert (
        _key(override, "income_tax", JANUARY)
        in _record_of(recorder, ROOT, "on_branch", JANUARY).reads
    )
    assert [
        str(key)
        for key in recorder.record().keys
        if key.branch_path == override and key.variable == "salary"
    ] == [str(_key(override, "salary", JANUARY))]


def test_parameter_reads_through_a_traced_root_reach_the_recorder():
    """Check that parameter reads through a traced root reach the recorder.

    A country package may trace reads made on its parameter tree's root,
    giving the root the tracer its ``trace`` setter sees (policyengine-us's
    per-simulation root tracing, which leaves the root as it is when
    ``trace`` is set false): the root's tracer must pass them on.
    """

    class RootTracingSimulation(TemplateSimulation):
        @property
        def trace(self):
            return Simulation.trace.fget(self)

        @trace.setter
        def trace(self, trace):
            Simulation.trace.fset(self, trace)
            if not trace:
                return
            system = self.__dict__.get("tax_benefit_system")
            if system is not None:
                root = system.parameters
                root.trace = True
                root.tracer = self.tracer
                root.branch_name = self.branch_name
                root._at_instant_cache = {}

    def reads_root(person, period, parameters):
        root = person.simulation.tax_benefit_system.parameters
        return person("salary", period) * root(period.start).general.age_of_majority

    system = _system_with(_person_variable("reads_root", reads_root))
    simulation = RootTracingSimulation(tax_benefit_system=system, situation=SITUATION)
    with _recording(simulation) as recorder:
        assert system.parameters.tracer is simulation.tracer
        assert simulation.tracer.recorder is recorder
        value = simulation.calculate("reads_root", JANUARY)
    reader = _record_of(recorder, ROOT, "reads_root", JANUARY)
    assert "general.age_of_majority" in reader.parameter_paths
    # The root still passes its reads to the recorder after the block, which
    # files nothing: no calculation of its is open.
    keys = recorder.record().keys
    assert np.array_equal(simulation.calculate("reads_root", "2022-02"), value)
    assert recorder.record().keys == keys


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
