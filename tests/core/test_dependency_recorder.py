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

import copy
import gc
import pickle
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from unittest.mock import MagicMock

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template import Simulation as TemplateSimulation
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.holders import Holder
from policyengine_core.simulations import Simulation
from policyengine_core.tracers import SimpleTracer
from policyengine_core.variables import QuantityType
from tests.fixtures.dependency_recorder import (
    FEBRUARY,
    JANUARY,
    ROOT,
    SITUATION,
    YEAR,
    _key,
    _period,
    _person_variable,
    _record_module,
    _record_of,
    _recording,
    _simulation,
    _system_with,
)

# ----- Switching recording on and off ----- #


@pytest.mark.parametrize(
    ("method", "unit"),
    [
        ("_calculate", periods.MONTH),
        ("calculate_add", periods.MONTH),
        ("calculate_divide", periods.YEAR),
    ],
)
def test_calculation_body_runs_directly_in_the_called_method(method, unit):
    stacks = []
    caller = sys._getframe().f_code

    def probe(person, period):
        stack = []
        frame = sys._getframe()
        while frame is not None:
            stack.append(frame.f_code)
            frame = frame.f_back
        stacks.append(stack)
        return 7

    january = _period(JANUARY)
    system = _system_with(_person_variable("probe", probe, definition_period=unit))
    recorded = _simulation(system)
    other = _simulation(system)
    # A caller can keep a bound method across the start of recording.
    calculate = getattr(recorded, method)
    getattr(_simulation(system), method)("probe", january)
    with recorded.record_dependencies() as recorder:
        getattr(other, method)("probe", january)
        calculate("probe", january)

    assert len(stacks) == 3
    for stack in stacks:
        body = next(i for i, code in enumerate(stack) if code.co_name == method)
        assert stack[body + 1] is caller
    assert len(stacks[0]) == len(stacks[1]) == len(stacks[2])
    stored_period = YEAR if unit == periods.YEAR else JANUARY
    assert _key(ROOT, "probe", stored_period) in recorder.record().keys


def _adds_chain(links):
    system = CountryTaxBenefitSystem()
    previous = "salary"
    for i in range(links):
        name = f"link_{i}"
        system.add_variable(_person_variable(name, adds=[previous]))
        previous = name
    simulation = _simulation(
        system,
        {
            "persons": {"a": {"salary": {JANUARY: 7}}},
            "households": {"h": {"parents": ["a"]}},
        },
    )
    return simulation, previous


@pytest.mark.parametrize("recorded", [False, True])
def test_deep_adds_chain(*, recorded: bool) -> None:
    # 270 links cost 810 Python frames, or 1080 with one more frame per link.
    simulation, previous = _adds_chain(270)
    recording = simulation.record_dependencies() if recorded else nullcontext()
    old_limit = sys.getrecursionlimit()
    with recording:
        try:
            sys.setrecursionlimit(1000)
            result = simulation.calculate(previous, _period(JANUARY))
            assert isinstance(result, np.ndarray)
            assert result[0] == 7
        finally:
            sys.setrecursionlimit(old_limit)


def test_profiler_survives_deep_recorded_adds_chain():
    simulation, last = _adds_chain(247)
    january = _period(JANUARY)

    def profile(frame, event, arg):
        pass

    # Give the calculation the same budget as a top-level call at limit 1000.
    limit = 1000
    frame = sys._getframe().f_back
    while frame is not None:
        limit += 1
        frame = frame.f_back
    old_limit = sys.getrecursionlimit()
    old_profile = sys.getprofile()
    with simulation.record_dependencies():
        try:
            sys.setrecursionlimit(limit)
            sys.setprofile(profile)
            result = simulation.calculate(last, january)
            assert sys.getprofile() is profile
        finally:
            sys.setprofile(old_profile)
            sys.setrecursionlimit(old_limit)
    np.testing.assert_array_equal(result, [7])


def _calculate_with_callback(simulation, recorder, callback):
    """Run a callback once as the recorded income tax body starts."""
    called = False

    def hook(frame, event, arg):
        nonlocal called
        if called or len(recorder._frames) != 2:
            return
        # With inline recording the first built-in call is inside the try.
        # Also catch entry under a decorator or a context manager.
        if (event in ("call", "c_call") and frame.f_code.co_name == "_calculate") or (
            event == "return"
            and frame.f_code.co_name == "__enter__"
            and frame.f_back.f_code.co_name == "_calculate"
        ):
            called = True
            callback()

    january = _period(JANUARY)
    old_profile = sys.getprofile()
    try:
        sys.setprofile(hook)
        simulation.calculate("income_tax", january)
    finally:
        sys.setprofile(old_profile)
    assert called


@pytest.mark.parametrize(
    ("method", "variable", "requested", "sources"),
    [
        ("calculate_divide", "housing_tax", JANUARY, (YEAR,)),
        (
            "calculate_add",
            "basic_income",
            YEAR,
            tuple(f"2022-{month:02d}" for month in range(1, 13)),
        ),
    ],
)
def test_profile_callback_records_its_own_reads(method, variable, requested, sources):
    simulation = _simulation()

    def calculate_option():
        getattr(simulation, method)(variable, _period(requested))

    with simulation.record_dependencies() as recorder:
        _calculate_with_callback(simulation, recorder, calculate_option)

    assert _record_of(recorder, ROOT, variable, requested).reads == tuple(
        _key(ROOT, variable, source) for source in sources
    )
    assert _record_of(recorder, ROOT, "income_tax", JANUARY).reads == (
        _key(ROOT, variable, requested),
        _key(ROOT, "salary", JANUARY),
    )


def test_calculation_in_handler_after_interrupted_entry_records_its_reads():
    simulation = _simulation()

    def interrupt():
        raise TimeoutError

    with simulation.record_dependencies() as recorder:
        try:
            _calculate_with_callback(simulation, recorder, interrupt)
        except TimeoutError:
            simulation.calculate_divide("housing_tax", _period(JANUARY))
        else:
            pytest.fail("The calculation was not interrupted")
        assert not recorder._frames
        assert _record_of(recorder, ROOT, "housing_tax", JANUARY).reads == (
            _key(ROOT, "housing_tax", YEAR),
        )


def test_recorded_formula_can_catch_a_frozen_exception():
    @dataclass(frozen=True)
    class DeclinedError(Exception):
        code: int

    def frozen(person, period):
        person("income_tax", period)
        raise DeclinedError(1)

    def catch(person, period):
        try:
            return person("frozen", period)
        except DeclinedError:
            return person("salary", period)

    simulation = _simulation(
        _system_with(
            _person_variable("frozen", frozen), _person_variable("catchfrozen", catch)
        )
    )
    with simulation.record_dependencies() as recorder:
        result = simulation.calculate("catchfrozen", _period(JANUARY))

    np.testing.assert_array_equal(result, [4000, 1000])
    assert _key(ROOT, "catchfrozen", JANUARY) in recorder.record().keys


def test_recorded_call_runs_a_country_wrapper_only_once(monkeypatch):
    original = Simulation._calculate
    calls = []

    def replacement(self, variable_name, period=None):
        calls.append(variable_name)
        assert period is not None
        return original(self, variable_name, period)

    simulation = _simulation()
    monkeypatch.setattr(Simulation, "_calculate", replacement)
    with simulation.record_dependencies() as recorder:
        simulation.calculate("income_tax", _period(JANUARY))

    assert calls.count("income_tax") == 1
    assert (
        _key(ROOT, "salary", JANUARY)
        in _record_of(recorder, ROOT, "income_tax", JANUARY).reads
    )


@pytest.mark.parametrize(
    ("method", "unit", "requested", "expected"),
    [
        ("calculate_add", periods.MONTH, YEAR, 144),
        ("calculate_divide", periods.YEAR, JANUARY, 1),
    ],
)
def test_recorded_period_conversion_runs_a_country_wrapper_once(
    monkeypatch, method, unit, requested, expected
):
    original = getattr(Simulation, method)
    calls = []

    def replacement(self, variable_name, period=None, decode_enums=None):
        calls.append(variable_name)
        return original(self, variable_name, period, decode_enums)

    def amount(person, period):
        return 12

    simulation = _simulation(
        _system_with(_person_variable("amount", amount, definition_period=unit))
    )
    monkeypatch.setattr(Simulation, method, replacement)
    with simulation.record_dependencies() as recorder:
        result = simulation.calculate("amount", _period(requested))

    assert calls == ["amount"]
    np.testing.assert_array_equal(result, [expected, expected])
    assert _key(ROOT, "amount", requested) in recorder.record().keys


@pytest.mark.parametrize(
    ("method", "variable", "message"),
    [
        (Simulation._calculate, "missing", "does not exist"),
        (Simulation.calculate_add, "housing_tax", "Unable to compute"),
        (Simulation.calculate_divide, "salary", "Unable to divide"),
    ],
)
def test_calculation_methods_accept_stand_ins_without_a_recorder(
    method, variable, message
):
    system = CountryTaxBenefitSystem()

    class StandIn:
        tax_benefit_system = system

    january = _period(JANUARY)
    with pytest.raises(ValueError, match=message) as plain:
        method(StandIn(), variable, january)
    with pytest.raises(ValueError, match=message) as mock:
        method(MagicMock(tax_benefit_system=system), variable, january)
    assert str(mock.value) == str(plain.value)


def test_recording_follows_a_temporary_branch_but_not_a_clone_in_a_worker():
    simulation = _simulation()
    january = _period(JANUARY)
    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        simulation.record_dependencies() as recorder,
    ):
        clone = simulation.clone()
        with simulation.temporary_branch("raised") as branch:
            expected = worker.submit(clone.calculate, "income_tax", january).result()
            actual = worker.submit(branch.calculate, "income_tax", january).result()

    np.testing.assert_array_equal(actual, expected)
    keys = recorder.record().keys
    assert _key((*ROOT, "raised"), "income_tax", JANUARY) in keys
    assert _key(ROOT, "income_tax", JANUARY) not in keys
    assert "raised" not in simulation.branches


def test_recorded_run_matches_an_unrecorded_run_and_leaves_nothing_behind():
    unrecorded = _simulation()
    recorded = _simulation()
    variables = ["income_tax", "disposable_income", "basic_income", "total_taxes"]

    with _recording(recorded) as recorder:
        recorded_values = [recorded.calculate(name, JANUARY) for name in variables]

    for name, value in zip(variables, recorded_values, strict=False):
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
    with (
        _recording(simulation),
        pytest.raises(RuntimeError),
        simulation.record_dependencies(),
    ):
        pass


def test_trace_set_true_inside_the_block_keeps_the_recorder():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.trace = True
        assert simulation.tracer.recorder is recorder
        simulation.calculate("income_tax", JANUARY)
    assert _key(ROOT, "income_tax", JANUARY) in recorder.record().keys


def test_simulation_copied_or_pickled_while_recorded_is_not_recorded():
    """Check that a simulation copied or pickled while recorded is not recorded.

    A copy or pickle of a simulation made during the block is not
    recorded, as a clone is not: it pickles, and afterwards it can be
    untraced and recorded by a recorder of its own.
    """
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.calculate("income_tax", JANUARY)
        pickled = pickle.dumps(simulation)
        copied = copy.deepcopy(simulation)
    for other in (copied, pickle.loads(pickled)):  # noqa: S301  # reads a pickle this test wrote itself
        assert other.__dict__.get("_dependency_recorder") is None
        other.trace = False
        assert not other.trace
        with _recording(other) as other_recorder:
            other.calculate("income_tax", FEBRUARY)
        assert _key(ROOT, "income_tax", FEBRUARY) in other_recorder.record().keys
    assert _key(ROOT, "income_tax", FEBRUARY) not in recorder.record().keys


def test_recorder_keeps_no_simulation_alive():
    """Check that the recorder keeps no simulation alive.

    The recorder keeps keys and edges only: a branch dropped during the
    block, and the simulation once the block has ended, can be freed while
    the recorder is still held.
    """
    simulation = _simulation()
    with _recording(simulation) as recorder:
        branch = simulation.get_branch("temporary")
        branch.calculate("income_tax", JANUARY)
        branch_reference = weakref.ref(branch)
        del simulation.branches["temporary"]
        del branch
        gc.collect()
        assert branch_reference() is None
    simulation_reference = weakref.ref(simulation)
    del simulation
    gc.collect()
    assert simulation_reference() is None
    assert (
        _key(("default", "temporary"), "income_tax", JANUARY) in recorder.record().keys
    )


def test_tracers_after_the_block_are_shared_as_in_an_unrecorded_run():
    """Check that tracers after the block are shared as in a run without recording.

    An untraced simulation's current-law copy shares its tracer, and a
    branch ``get_branch`` makes has its own: after the block too.
    """
    reform = {"taxes.income_tax_rate": {"2022-01-01": 0.4}}

    def sharing(simulation):
        copy = simulation.branches["baseline"]
        branch = simulation.branches["itemizing"]
        return (
            simulation.trace,
            type(simulation.tracer),
            copy.tracer is simulation.tracer,
            branch.tracer is simulation.tracer,
            type(branch.tracer),
        )

    unrecorded = ItemizingSimulation(situation=SITUATION, reform=reform)
    unrecorded.calculate("change_from_current_law", JANUARY)
    recorded = ItemizingSimulation(situation=SITUATION, reform=reform)
    with _recording(recorded):
        recorded.calculate("change_from_current_law", JANUARY)
    assert sharing(recorded) == sharing(unrecorded)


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


def test_inputs_recorded_again_after_a_branch_drop_get_no_keys():
    """Check that inputs recorded again after a branch drops its values get no keys.

    Setting an input on a branch drops what the branch calculated and
    records again the inputs its storage holds, those of its parent
    included (``Holder._record_inputs``). No value is stored: no key.
    """

    def branching(person, period, parameters):
        branch = person.simulation.get_branch("raised")
        branch.set_input("salary", period, person("salary", period) * 2)
        return branch.calculate("income_tax", period)

    system = _system_with(_person_variable("branching", branching))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("branching", JANUARY)
    record = recorder.record()

    branch_salaries = [
        str(key)
        for key in record.keys
        if key.branch_path == ("default", "raised") and key.variable == "salary"
    ]
    assert branch_salaries == [str(_key(("default", "raised"), "salary", JANUARY))]
    assert [str(key) for key, item in record.keys.items() if not item.stored] == []
    # Nor are they the formula's records.
    assert record.keys[_key(ROOT, "branching", JANUARY)].store_marks == ()


def test_store_history_record_for_another_variable_gets_no_key():
    """Check that a formula's store record for another variable gets no key.

    A formula may record a store for another variable without storing a
    value (policyengine-us does, so that a monthly budget is calculated
    again when an annual input appears). No value is stored: no key.
    """

    def notes_presence(person, period, parameters):
        holder = person.simulation.get_holder("disposable_income")
        holder._record_store(period, next_sequence_number())
        return person("salary", period)

    system = _system_with(_person_variable("notes_presence", notes_presence))
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("notes_presence", JANUARY)
    record = recorder.record()

    assert _key(ROOT, "notes_presence", JANUARY) in record.keys
    assert [
        str(key) for key in record.keys if key.variable == "disposable_income"
    ] == []
    # Noted on the formula, so a seeded run can write the record again.
    record_module = _record_module()
    assert (
        record_module.StoreMark(
            record_module.STORE_RECORD, key=_key(ROOT, "disposable_income", JANUARY)
        )
        in record.keys[_key(ROOT, "notes_presence", JANUARY)].store_marks
    )


def test_value_stored_under_another_branch_name_gets_one_key_with_the_formula_reads():
    """Check that a value stored under another branch name gets one key.

    A value a formula stores under a name that is not its simulation's
    (policyengine-us stores Social Security sources under such names) has
    one key, under that name, reading what the formula had read.
    """

    def stores_aside(person, period, parameters):
        salary = person("salary", period)
        holder = person.simulation.get_holder("aside")
        holder._set(period, salary * 2, branch_name="aside_store")
        return salary

    system = _system_with(
        _person_variable("aside"), _person_variable("stores_aside", stores_aside)
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("stores_aside", JANUARY)
    record = recorder.record()

    aside_keys = [key for key in record.keys if key.variable == "aside"]
    assert aside_keys == [_key(("aside_store",), "aside", JANUARY)]
    aside = record.keys[aside_keys[0]]
    assert aside.stored
    assert _key(ROOT, "salary", JANUARY) in aside.reads
    assert _key(ROOT, "stores_aside", JANUARY) in aside.reads


def test_record_store_replacement_that_stores_first_leaves_no_mark(monkeypatch):
    """Check that a ``_record_store`` replacement that stores first leaves no mark.

    A replacement of ``Holder._record_store`` that stores another value
    before calling core's leaves no ``store_record`` mark for the value
    ``_set`` stores: that value's own record is filed with it.
    """
    original_record_store = Holder._record_store

    def stores_first(holder, period, sequence_number):
        if holder.variable.name == "aside":
            other = holder.simulation.get_holder("basic_income")
            other.put_in_cache(other.default_array(), period, "aside_store")
        return original_record_store(holder, period, sequence_number)

    monkeypatch.setattr(Holder, "_record_store", stores_first)

    def stores_aside(person, period, parameters):
        salary = person("salary", period)
        holder = person.simulation.get_holder("aside")
        holder._set(period, salary * 2, branch_name="aside_store")
        return salary

    system = _system_with(
        _person_variable("aside"), _person_variable("stores_aside", stores_aside)
    )
    simulation = _simulation(system)
    with _recording(simulation) as recorder:
        simulation.calculate("stores_aside", JANUARY)
    record_module = _record_module()
    marks = recorder.record().keys[_key(ROOT, "stores_aside", JANUARY)].store_marks
    assert [
        str(mark.key) for mark in marks if mark.kind == record_module.STORE_RECORD
    ] == []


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


def test_a_recording_started_after_import_is_seen_by_every_calculation_module():
    """A recording opened after import reaches every module that asks for one.

    Building a simulation, calculating in one, reading a value one already
    calculated, cloning one, and checking that a variable's prerequisite was
    calculated first each ask whether a recording is open. A module holding
    its own copy of the count of open recordings would leave its case out of
    the record.
    """
    other = _simulation()

    def builds(person, period, parameters):
        _simulation(person.simulation.tax_benefit_system)
        return person("salary", period)

    def calculates_in_other(person, period, parameters):
        return other.calculate("income_tax", period)

    def reads_what_other_calculated(person, period, parameters):
        # Calculated in ``other`` by ``calculates_in_other``: served from
        # ``other``'s cache without calculating again.
        return other.calculate("income_tax", period)

    def clones_other(person, period, parameters):
        other.clone()
        return person("salary", period)

    def after_prerequisite(person, period, parameters):
        return person("salary", period)

    system = _system_with(
        _person_variable("builds", builds),
        _person_variable("calculates_in_other", calculates_in_other),
        _person_variable("reads_what_other_calculated", reads_what_other_calculated),
        _person_variable("clones_other", clones_other),
        _person_variable("prerequisite"),
        _person_variable(
            "after_prerequisite",
            after_prerequisite,
            requires_computation_after="prerequisite",
        ),
    )
    simulation = _simulation(system)
    flagged = [
        "builds",
        "calculates_in_other",
        "reads_what_other_calculated",
        "clones_other",
    ]
    with _recording(simulation) as recorder:
        for name in [*flagged, "prerequisite", "after_prerequisite"]:
            simulation.calculate(name, _period(JANUARY))

    created = {
        name: _record_of(recorder, ROOT, name, JANUARY).created_simulation
        for name in flagged
    }
    assert created == dict.fromkeys(flagged, True)
    checked = _record_of(recorder, ROOT, "after_prerequisite", JANUARY)
    known = _record_module().KnownPeriodsRead(ROOT, "prerequisite")
    assert known in checked.order_only_known_periods
    assert known not in checked.known_periods_reads
