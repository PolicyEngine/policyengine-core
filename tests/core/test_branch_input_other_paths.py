"""``set_input`` on a branch: what is kept, and the other paths values take.

What an input does not drop, values that reach a simulation by other paths,
reads outside a calculation frame, and inputs a branch already reads.

These are examples of the invariant ``test_branch_input_invalidation.py``
describes: a calculation in a branch equals the same calculation in a new
simulation given the branch's inputs before calculating anything.
"""

from __future__ import annotations

import numpy as np
import pytest

import policyengine_core.simulations.simulation as simulation_module
from policyengine_core import periods
from policyengine_core.data_storage import InMemoryStorage
from policyengine_core.data_storage.store_history import (
    StoreHistory,
    next_sequence_number,
)
from policyengine_core.experimental import MemoryConfig
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations import (
    _simulation_cached_calculation as cached_calculation_module,
)
from policyengine_core.simulations import _simulation_calculation as calculation_module
from tests.fixtures.branch_input_invalidation import (
    FORMULA_RUNS,
    JANUARY,
    ROOT_INPUTS,
    _build,
    _one_person_system,
    _stored_keys,
    _yearly_variable,
    branching_simulation,
    synthetic_simulation,
)

# ----- Only what may depend on the input is dropped ----- #


def test_input_on_one_branch_does_not_make_another_drop(tax_benefit_system):
    simulation = _build(tax_benefit_system)
    sibling = simulation.get_branch("sibling")
    sibling.set_input("rent", "2017-02", np.array([500.0]))
    sibling.calculate("housing_allowance", "2017-02")
    simulation.calculate("disposable_income", JANUARY)
    held = {
        (name, key)
        for name in ("disposable_income", "income_tax")
        for key in _stored_keys(simulation, name)
    }

    branch = simulation.get_branch("branch")
    dropped = branch._drop_values_that_may_depend_on("rent", periods.period("2017-02"))

    assert dropped == 0
    assert held <= {
        (name, key)
        for name in ("disposable_income", "income_tax")
        for key in _stored_keys(branch, name)
    }


def test_branches_that_choose_between_overrides_calculate_shared_values_once():
    """Values the overridden variable cannot reach are calculated once per arm.

    ``choose`` compares ``tax`` in two branches that set it, as
    policyengine-us itemization does; ``agi`` does not depend on it.
    """
    # A marginal-rate branch after the parent has calculated everything.
    simulation = branching_simulation()
    simulation.calculate("net", "2020")
    FORMULA_RUNS["agi"] = 0
    rate = simulation.calculate("marginal_rate", "2020")
    assert FORMULA_RUNS["agi"] == 1
    assert np.allclose(rate, 0.85)

    # A baseline branch calculating after the reform arm has.
    FORMULA_RUNS["agi"] = 0
    simulation = branching_simulation()
    baseline = simulation.get_branch("baseline")
    simulation.calculate("net", "2020")
    baseline.calculate("net", "2020")
    assert FORMULA_RUNS["agi"] == 2

    fresh = branching_simulation()
    assert np.array_equal(
        baseline.calculate("net", "2020"), fresh.calculate("net", "2020")
    )


# ----- Other paths ----- #


def test_prerequisite_requested_before_a_branch_input_still_counts():
    """A requested prerequisite counts for ``requires_computation_after``.

    It counts even if it was dropped.
    """
    from policyengine_core.entities import build_entity
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.variables import Variable

    person = build_entity("person", "persons", "Person", is_person=True)

    class source(Variable):
        label = "Source"
        value_type = float
        entity = person
        definition_period = periods.YEAR

    class prerequisite(Variable):
        label = "Prerequisite"
        value_type = float
        entity = person
        definition_period = periods.YEAR

        def formula(person, period):
            return person("source", period) * 0 + 1

    class result(Variable):
        label = "Result"
        value_type = float
        entity = person
        definition_period = periods.YEAR
        requires_computation_after = "prerequisite"

        def formula(person, period):
            return person("source", period) * 2

    system = TaxBenefitSystem([person])
    system.add_variables(source, prerequisite, result)
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("source", "2022", np.array([1.0]))
    simulation.calculate("prerequisite", "2022")
    simulation.calculate("result", "2022")

    branch = simulation.get_branch("branch")
    branch.set_input("source", "2022", np.array([2.0]))

    assert branch.calculate("result", "2022").tolist() == [4.0]


def test_values_a_custom_input_handler_calculates_are_not_inputs():
    from policyengine_core.entities import build_entity
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.variables import Variable

    person = build_entity("person", "persons", "Person", is_person=True)

    def store_first_month_then_calculate(holder, period, array):
        holder._set(period.first_month, array)
        holder.simulation.calculate("dependent", period)

    class dispatched(Variable):
        label = "Dispatched"
        value_type = float
        entity = person
        definition_period = periods.MONTH
        set_input = store_first_month_then_calculate

    class dependent(Variable):
        label = "Dependent"
        value_type = float
        entity = person
        definition_period = periods.YEAR

        def formula(person, period):
            return 2 * person("dispatched", period.first_month)

    system = TaxBenefitSystem([person])
    system.add_variables(dispatched, dependent)
    branch = SimulationBuilder().build_default_simulation(system).get_branch("branch")
    branch.set_input("dispatched", "2020", np.array([3.0]))
    assert branch.calculate("dependent", "2020").tolist() == [6.0]

    branch.set_input("dispatched", "2020-01", np.array([4.0]))

    assert branch.calculate("dependent", "2020").tolist() == [8.0]
    assert not branch.get_holder("dependent")._memory_storage._inputs


def test_year_input_after_calculating_one_of_its_months():
    """The drop comes before a yearly input is divided, so only input months count."""
    simulation = synthetic_simulation(ROOT_INPUTS)
    branch = simulation.get_branch("branch")
    branch.calculate("p_month", "2015-03")  # 2015 has no p_m input: default

    branch.set_input("p_m", "2015", np.array([120.0, 120.0, 120.0]))

    fresh = synthetic_simulation(
        {**ROOT_INPUTS, **{("p_m", f"2015-{m:02d}"): (10.0,) * 3 for m in range(1, 13)}}
    )
    assert np.allclose(
        branch.calculate("p_month", "2015-03"), fresh.calculate("p_month", "2015-03")
    )


def test_derivative_keeps_inputs_set_after_construction():
    """``derivative`` keeps every input of the simulation it differentiates."""
    simulation = synthetic_simulation({("p_a", "2013"): (1.0, 1.0, 1.0)})
    branch = simulation.get_branch("branch")
    branch.set_input("p_b", "2013", np.array([9.0, 9.0, 9.0]))

    assert np.allclose(branch.derivative("p_sum", "p_b", "2013"), 2.0)
    assert np.array_equal(branch.calculate("p_b", "2013"), [9.0, 9.0, 9.0])


def test_disk_branch_keeps_its_values_when_its_parent_recalculates():
    """Each disk store writes its own file; a recalculation leaves children's files."""
    config = MemoryConfig(max_memory_occupation=0)
    simulation = synthetic_simulation(ROOT_INPUTS, memory_config=config)
    branch = simulation.get_branch("branch")
    before = branch.calculate("p_sum", "2013").copy()
    child = branch.get_branch("child")

    branch.set_input("p_a", "2013", np.zeros(3))
    branch.calculate("p_sum", "2013")  # recalculated: a new file

    assert np.array_equal(child.calculate("p_sum", "2013"), before)


def test_disk_branches_with_the_same_name_keep_their_own_values():
    config = MemoryConfig(max_memory_occupation=0)
    simulation = synthetic_simulation(ROOT_INPUTS, memory_config=config)
    first = simulation.get_branch("a").get_branch("leaf")
    second = simulation.get_branch("b").get_branch("leaf")
    first.set_input("p_a", "2013", np.full(3, 3.0))
    second.set_input("p_a", "2013", np.full(3, 4.0))
    # A name reused after its branch is forgotten.
    old = simulation.get_branch("reused")
    old.set_input("p_a", "2013", np.full(3, 7.0))
    del simulation.branches["reused"]
    new = simulation.get_branch("reused")
    new.set_input("p_a", "2013", np.full(3, 8.0))

    assert np.array_equal(first.calculate("p_a", "2013"), [3.0] * 3)
    assert np.array_equal(second.calculate("p_a", "2013"), [4.0] * 3)
    assert np.array_equal(old.calculate("p_a", "2013"), [7.0] * 3)
    assert np.array_equal(new.calculate("p_a", "2013"), [8.0] * 3)


def test_values_unpickled_from_another_process_stay_earlier(monkeypatch):
    """Sequence numbers restart in each process; unpickling moves this one past them."""
    import itertools
    import pickle

    from policyengine_core.data_storage import store_history

    storage = InMemoryStorage(is_eternal=False)
    history = StoreHistory()
    for _ in range(100):
        next_sequence_number()
    storage.put(np.array([1.0]), periods.period("2020"))
    history.record_store("v", periods.period("2020"), next_sequence_number())
    source = StoreHistory()  # kept alive: its weak read position must not stop pickling
    history.merge(source)
    assert len(history._merged) == 1
    payloads = pickle.dumps(storage), pickle.dumps(history)

    monkeypatch.setattr(store_history, "_sequence", itertools.count(1))  # a new process
    restored_storage, restored_history = (pickle.loads(p) for p in payloads)  # noqa: S301  # reads a pickle this test wrote itself
    restored_storage.put(np.array([2.0]), periods.period("2021"))

    numbers = restored_storage._sequence_numbers
    assert numbers["default:2021"] > numbers["default:2020"]
    assert next_sequence_number() > restored_history.earliest_dependency(
        "v", periods.period("2020")
    )


def test_storage_pickled_before_stores_were_numbered_still_stores():
    import pickle

    storage = InMemoryStorage(is_eternal=False)
    storage.put(np.array([1.0]), periods.period("2020"), derived=True)
    del storage._sequence_numbers  # as pickled before
    restored = pickle.loads(pickle.dumps(storage))  # noqa: S301  # reads a pickle this test wrote itself

    restored.put(np.array([2.0]), periods.period("2021"), derived=True)

    assert set(restored._sequence_numbers) == {"default:2021"}
    assert restored.has_unnumbered_values()  # 2020: anything may depend on it
    assert restored.drop_computed(since=10**18) == 1  # unnumbered counts as later
    assert set(restored._arrays) == {"default:2021"}


# ----- Reads outside a frame, reads before settling, idle simulations ----- #


def _in_thread(call, *, copy_context=False):
    """Run ``call`` in a thread started with an empty (or a copied) context."""
    import contextvars
    import threading

    returned, failures = [], []

    def target():
        try:
            returned.append(call())
        except BaseException as error:  # noqa: BLE001  # re-raised in the caller
            failures.append(error)

    context = contextvars.copy_context() if copy_context else contextvars.Context()
    thread = threading.Thread(target=context.run, args=(target,))
    thread.start()
    thread.join()
    if failures:
        raise failures[0]
    return returned[0]


@pytest.mark.parametrize("change_in_a_thread", [False, True])
@pytest.mark.parametrize("copy_context", [False, True])
def test_value_read_from_own_branch_in_a_thread_is_read_again_after_a_change(
    change_in_a_thread, copy_context
):
    """A read in a thread started without the formula's context still counts."""

    def changes_source(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return np.zeros(person.count)

    def result(person, period):
        worker = person.simulation.branches["worker"]
        doubled = _in_thread(
            lambda: worker.calculate("doubled", period), copy_context=copy_context
        )

        def change():
            return worker.calculate("changes_source", period)

        if change_in_a_thread:
            _in_thread(change, copy_context=copy_context)
        else:
            change()
        return doubled

    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable(
            "doubled", lambda person, period: person("source", period) * 2
        ),
        _yearly_variable("changes_source", changes_source),
        _yearly_variable("result", result),
    )

    def run(input_first):
        root = SimulationBuilder().build_default_simulation(system)
        root.set_input("source", "2020", np.array([1.0]))
        worker = root.get_branch("worker")
        if input_first:
            worker.set_input("source", "2020", np.array([3.0]))
        first = root.calculate("result", "2020").tolist()
        return first, root.get_array("result", "2020").tolist()

    assert run(input_first=False) == run(input_first=True) == ([6.0], [6.0])


@pytest.mark.parametrize("in_a_thread", [False, True])
def test_formula_hears_what_a_calculation_it_waits_for_read(in_a_thread):
    """A thread's calculation in the formula's own simulation tells it what it read.

    The calculation reads a branch, whose input the formula then changes. So
    the formula runs again, whether it called the calculation directly or from
    a thread started with a copy of its context.
    """
    runs = []

    def changes_source(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return np.zeros(person.count)

    def branch_doubled(person, period):
        return person.simulation.branches["worker"].calculate("doubled", period)

    def result(person, period):
        runs.append(period)
        simulation = person.simulation

        def calculate():
            return simulation.calculate("branch_doubled", period)

        values = (
            _in_thread(calculate, copy_context=True) if in_a_thread else calculate()
        )
        simulation.branches["worker"].calculate("changes_source", period)
        return values

    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable(
            "doubled", lambda person, period: person("source", period) * 2
        ),
        _yearly_variable("changes_source", changes_source),
        _yearly_variable("branch_doubled", branch_doubled),
        _yearly_variable("result", result),
    )
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", periods.period("2020"), np.array([1.0]))
    root.get_branch("worker")

    root.calculate("result", "2020")

    assert len(runs) == 2


def test_fast_cache_hit_in_a_thread_counts_as_a_read():
    """A value already calculated, read again from a thread without the context."""

    def changes_source(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return np.zeros(person.count)

    def result(person, period):
        worker = person.simulation.branches["worker"]
        doubled = _in_thread(lambda: worker.calculate("doubled", period))
        worker.calculate("changes_source", period)
        return doubled

    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable(
            "doubled", lambda person, period: person("source", period) * 2
        ),
        _yearly_variable("changes_source", changes_source),
        _yearly_variable("result", result),
    )
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", "2020", np.array([1.0]))
    worker = root.get_branch("worker")
    assert worker.calculate("doubled", "2020").tolist() == [2.0]  # now a fast hit

    assert root.calculate("result", "2020").tolist() == [6.0]
    assert root.get_array("result", "2020").tolist() == [6.0]


def _consumer_of(worker, result_2020):
    """Build a simulation whose ``result`` for 2020 calls ``result_2020``.

    The simulation is a new root, in another family than ``worker``'s. Callers
    pass a ``result_2020`` that reads ``worker``; this function does not use
    ``worker`` itself.
    """
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    class result(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "result"

        def formula_2020(person, period):
            return result_2020(person, period)

    return SimulationBuilder().build_default_simulation(_one_person_system(result))


def _worker(leaf, input_first):
    worker_root = SimulationBuilder().build_default_simulation(
        _one_person_system(_yearly_variable("source"), _yearly_variable("leaf", leaf))
    )
    worker_root.set_input("source", "2020", np.array([1.0]))
    worker = worker_root.get_branch("worker")
    if input_first:
        worker.set_input("source", "2020", np.array([3.0]))
    return worker


@pytest.mark.parametrize("input_first", [False, True])
def test_value_recovered_after_a_failed_call_is_kept(input_first):
    """The call that failed read the old input; the retry's value is current."""

    def leaf(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
            msg = "input was normalised; retry"
            raise ValueError(msg)
        return person("source", period) * 2

    worker = _worker(leaf, input_first)

    def result(person, period):
        try:
            return worker.calculate("leaf", period)
        except ValueError:
            return worker.calculate("leaf", period)

    consumer = _consumer_of(worker, result)

    assert consumer.calculate("result", "2020").tolist() == [6.0]
    assert consumer.get_array("result", "2020").tolist() == [6.0]


@pytest.mark.parametrize("input_first", [False, True])
def test_value_read_after_the_callee_settles_is_kept(input_first):
    """A formula checks the worker, asks it to settle, then returns its value."""

    def normalize(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return np.zeros(person.count)

    def leaf(person, period):
        return person("source", period) * 2

    worker = _worker(leaf, input_first)
    worker.tax_benefit_system.add_variable(_yearly_variable("normalize", normalize))

    def result(person, period):
        if np.any(worker.calculate("source", period) != 3):
            worker.calculate("normalize", period)
        return worker.calculate("leaf", period)

    consumer = _consumer_of(worker, result)

    assert consumer.calculate("result", "2020").tolist() == [6.0]
    assert consumer.get_array("result", "2020").tolist() == [6.0]


@pytest.mark.parametrize("input_first", [False, True])
def test_input_set_directly_on_an_idle_simulation_after_reading_it(input_first):
    """The worker has finished calculating when the formula replaces its input."""
    worker = _worker(lambda person, period: person("source", period) * 2, input_first)

    def result(person, period):
        earlier = worker.calculate("leaf", period)
        worker.set_input("source", period, np.full(person.count, 3.0))
        return earlier

    consumer = _consumer_of(worker, result)

    assert consumer.calculate("result", "2020").tolist() == [6.0]
    assert consumer.get_array("result", "2020").tolist() == [6.0]
    assert worker.calculate("leaf", "2020").tolist() == [6.0]


# ----- Setting the input a branch already reads ----- #


def test_setting_the_input_a_branch_already_reads_drops_nothing():
    simulation = synthetic_simulation(ROOT_INPUTS)
    branch = simulation.get_branch("branch")
    branch.calculate("p_sum", "2013")
    held = _stored_keys(branch, "p_sum")
    epoch = getattr(branch, "_input_epoch", 0)

    branch.set_input("p_a", "2013", np.asarray(ROOT_INPUTS[("p_a", "2013")]))

    assert _stored_keys(branch, "p_sum") == held
    assert getattr(branch, "_input_epoch", 0) == epoch
    branch.set_input("p_a", "2013", np.asarray(ROOT_INPUTS[("p_a", "2013")]) + 1)
    assert not _stored_keys(branch, "p_sum") & held
    assert getattr(branch, "_input_epoch", 0) > epoch


def test_input_equal_to_a_calculated_value_still_drops():
    """An input where a value was calculated changes which periods hold inputs."""
    simulation = synthetic_simulation(ROOT_INPUTS)
    branch = simulation.get_branch("branch")
    calculated = branch.calculate("p_sum", "2013").copy()
    branch.calculate("p_prod", "2013")

    branch.set_input("p_sum", "2013", calculated)

    assert _stored_keys(branch, "p_prod") == set()


def test_input_a_helper_spreads_over_months_still_drops():
    simulation = synthetic_simulation(ROOT_INPUTS)
    branch = simulation.get_branch("branch")
    yearly = sum(
        np.asarray(ROOT_INPUTS[("p_m", f"2013-{m:02d}")]) for m in range(1, 13)
    )
    branch.calculate("p_month", "2013-07")
    epoch = getattr(branch, "_input_epoch", 0)

    branch.set_input("p_m", "2013", yearly)

    assert getattr(branch, "_input_epoch", 0) > epoch


def test_unchanged_branch_input_still_stops_macro_reads(monkeypatch):
    """The file for the branch's name may come from another simulation's branch."""

    class OtherBranchesFile:
        def __init__(self, tax_benefit_system):
            pass

        def set_cache_path(self, *args):
            pass

        def get_cache_path(self):
            return type("Path", (), {"exists": lambda self: True})()

        def get_cache_value(self, path):
            return np.array([10.0])  # another simulation's "override", source 5

        def set_cache_value(self, path, value):
            pass

    monkeypatch.setattr(calculation_module, "SimulationMacroCache", OtherBranchesFile)
    monkeypatch.setattr(
        cached_calculation_module, "SimulationMacroCache", OtherBranchesFile
    )
    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable("result", lambda person, period: person("source", period) * 2),
        _yearly_variable("total", lambda person, period: person("result", period) * 2),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("source", "2020", np.array([1.0]))
    system.data_modified = False
    simulation.macro_cache_read = True
    simulation.dataset = type(
        "Dataset", (), {"file_path": simulation_module.Path("cache"), "name": "d"}
    )()
    monkeypatch.setattr(
        type(simulation),
        "check_macro_cache",
        lambda self, variable, period: variable == "result",
    )

    branch = simulation.get_branch("override")
    branch.set_input("source", "2020", np.array([1.0]))  # the input it already reads

    assert branch.calculate("total", "2020").tolist() == [4.0]


def test_negative_zero_is_not_the_input_zero():
    """Equal as numbers, but a formula dividing by it tells them apart."""
    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable(
            "reciprocal",
            lambda person, period: np.sign(1 / person("source", period)),
        ),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("source", "2020", np.array([0.0]))
    branch = simulation.get_branch("branch")
    with np.errstate(divide="ignore"):
        assert branch.calculate("reciprocal", "2020").tolist() == [1.0]
        branch.set_input("source", "2020", np.array([-0.0]))
        assert branch.calculate("reciprocal", "2020").tolist() == [-1.0]


def test_input_given_to_a_helper_drops_even_if_equal_to_a_stored_year():
    """The helper spreads it over months, which a yearly key does not show."""
    from policyengine_core.country_template import entities
    from policyengine_core.holders import set_input_divide_by_period
    from policyengine_core.variables import Variable

    class m(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "m"
        set_input = set_input_divide_by_period

    class r(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "r"

        def formula(person, period):
            return person("m", period) * 2

    def build():
        system = _one_person_system(m, r)
        system.auto_carry_over_input_variables = True
        return SimulationBuilder().build_default_simulation(system)

    root = build()
    # An input stored for the year itself, not through the helper.
    root.get_holder("m").put_in_cache(np.array([12.0]), periods.period("2020"))
    branch = root.get_branch("branch")
    assert branch.calculate("r", "2020-03").tolist() == [24.0]  # carried from 2020

    branch.set_input("m", "2020", np.array([12.0]))  # divided: 1 a month

    fresh = build()
    fresh.set_input("m", "2020", np.array([12.0]))
    assert branch.calculate("r", "2020-03").tolist() == [2.0]
    assert fresh.calculate("r", "2020-03").tolist() == [2.0]


@pytest.mark.parametrize("input_first", [False, True])
def test_callback_that_changes_its_input_taints_the_simulation_it_returns_to(
    input_first,
):
    """A branch formula calls a worker whose formula calls back into the branch."""

    def changes_and_doubles(person, period):
        previous = person("source", period)
        if np.any(previous != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return previous * 2

    simulations = {}
    worker = (
        SimulationBuilder()
        .build_default_simulation(
            _one_person_system(
                _yearly_variable(
                    "calls_back",
                    lambda person, period: simulations["branch"].calculate(
                        "changes_and_doubles", period
                    ),
                )
            )
        )
        .get_branch("worker")
    )
    root = SimulationBuilder().build_default_simulation(
        _one_person_system(
            _yearly_variable("source"),
            _yearly_variable("changes_and_doubles", changes_and_doubles),
            _yearly_variable(
                "result", lambda person, period: worker.calculate("calls_back", period)
            ),
        )
    )
    root.set_input("source", "2020", np.array([1.0]))
    branch = simulations["branch"] = root.get_branch("branch")
    if input_first:
        branch.set_input("source", "2020", np.array([3.0]))

    assert branch.calculate("result", "2020").tolist() == [6.0]
    assert worker.calculate("calls_back", "2020").tolist() == [6.0]
