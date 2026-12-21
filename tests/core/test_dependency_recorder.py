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
import importlib
import importlib.util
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
FEBRUARY = "2022-02"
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


def _period(value: str) -> periods.Period:
    result = periods.period(value)
    assert result is not None
    return result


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
    with _recording(simulation), pytest.raises(RuntimeError):
        with simulation.record_dependencies():
            pass


def test_trace_set_true_inside_the_block_keeps_the_recorder():
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.trace = True
        assert simulation.tracer.recorder is recorder
        simulation.calculate("income_tax", JANUARY)
    assert _key(ROOT, "income_tax", JANUARY) in recorder.record().keys


def test_simulation_copied_or_pickled_while_recorded_is_not_recorded():
    """A copy or pickle of a simulation made during the block is not
    recorded, as a clone is not: it pickles, and afterwards it can be
    untraced and recorded by a recorder of its own.
    """
    simulation = _simulation()
    with _recording(simulation) as recorder:
        simulation.calculate("income_tax", JANUARY)
        pickled = pickle.dumps(simulation)
        copied = copy.deepcopy(simulation)
    for other in (copied, pickle.loads(pickled)):
        assert other.__dict__.get("_dependency_recorder") is None
        other.trace = False
        assert not other.trace
        with _recording(other) as other_recorder:
            other.calculate("income_tax", FEBRUARY)
        assert _key(ROOT, "income_tax", FEBRUARY) in other_recorder.record().keys
    assert _key(ROOT, "income_tax", FEBRUARY) not in recorder.record().keys


def test_recorder_keeps_no_simulation_alive():
    """The recorder keeps keys and edges only: a branch dropped during the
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
    """An untraced simulation's current-law copy shares its tracer, and a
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
    """Setting an input on a branch drops what the branch calculated and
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
    """A formula may record a store for another variable without storing a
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
    """A value a formula stores under a name that is not its simulation's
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
    """A replacement of ``Holder._record_store`` that stores another value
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


# ----- Stored-value reads and the order-only marker ----- #


def test_calculation_in_a_simulation_another_recorder_records_is_flagged():
    """A formula that calculates in a simulation recorded by another
    recorder used a simulation its own recorder does not record.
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
    """A formula that reads a result an unrecorded simulation already
    calculated (served without calculating again, before the block or
    during it, alone or through ``calculate_add``) used a simulation its
    recorder does not record.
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
    """Only the reads the code inside ``order_only_check`` makes itself are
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
    """A traced simulation reports how often each variable was requested;
    a recorded one too.
    """
    simulation = _simulation()
    with _recording(simulation):
        simulation.calculate("income_tax", JANUARY)
        usage = simulation.get_memory_usage()
    assert usage["by_variable"]["income_tax"]["nb_requests"] >= 1


def test_recorded_run_keeps_each_untraced_branch_stack_apart():
    """Each branch ``get_branch`` makes of an untraced simulation has its own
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
    """A calculation run again after its formula changed an input keeps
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
    """A country package may replace core's methods with wrappers that call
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
    """A country package may trace reads made on its parameter tree's root,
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
