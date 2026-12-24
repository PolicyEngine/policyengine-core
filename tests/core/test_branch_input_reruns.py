"""``set_input`` on a branch: results calculated again, and restored values.

Results calculated again after an input change, macro-cache reads, store
history handed back between simulations, and restored simulations.

These are examples of the invariant ``test_branch_input_invalidation.py``
describes: a calculation in a branch equals the same calculation in a new
simulation given the branch's inputs before calculating anything.
"""

from __future__ import annotations

import numpy as np
import pytest

import policyengine_core.simulations.simulation as simulation_module
from policyengine_core import periods
from policyengine_core.data_storage.store_history import StoreHistory
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations import (
    _simulation_cached_calculation as cached_calculation_module,
)
from policyengine_core.simulations import _simulation_calculation as calculation_module
from tests.fixtures.branch_input_invalidation import (
    _one_person_system,
    _stored_keys,
    _yearly_variable,
)


def test_result_calculated_across_its_own_input_change_is_calculated_again():
    """A formula that read an input and then replaced it runs again from the new one."""

    def result(person, period):
        source = person("source", period)
        person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return source * 2

    system = _one_person_system(
        _yearly_variable("source", lambda person, period: np.ones(person.count)),
        _yearly_variable("result", result),
    )
    branch = SimulationBuilder().build_default_simulation(system).get_branch("b")
    assert branch.calculate("result", "2020").tolist() == [6.0]

    assert branch.calculate("result", "2020").tolist() == [6.0]


def test_result_calculated_again_is_kept():
    """A result calculated again after the input change its formula made is cached."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    class flag(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "flag"

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "source"

        def formula_2021(person, period):
            if np.any(person("flag", "2021") == 0):
                person.simulation.set_input("flag", "2021", np.ones(person.count))
            return np.full(person.count, 3.0)

        def formula_2022(person, period):
            return None

    system = _one_person_system(flag, source)
    system.auto_carry_over_input_variables = True
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("flag", "2021", np.array([0.0]))
    branch = root.get_branch("branch")

    assert branch.calculate("source", "2021").tolist() == [3.0]
    assert _stored_keys(branch, "source") == {"branch:2021"}
    # Only inputs carry over, so a later year reads the default either way.
    assert branch.calculate("source", "2022").tolist() == [0.0]


def test_result_is_calculated_again_until_no_input_changes():
    """Each run may change another input it read; the kept result follows the last."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def flag(name):
        return type(
            name,
            (Variable,),
            {
                "value_type": float,
                "entity": entities.Person,
                "definition_period": periods.YEAR,
                "label": name,
            },
        )

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "source"

        def formula_2021(person, period):
            for name in ("first_flag", "second_flag"):
                if np.any(person(name, "2021") == 0):
                    person.simulation.set_input(name, "2021", np.ones(person.count))
                    break
            return np.full(person.count, 3.0)

        def formula_2022(person, period):
            return None

    system = _one_person_system(flag("first_flag"), flag("second_flag"), source)
    system.auto_carry_over_input_variables = True
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("first_flag", "2021", np.array([0.0]))
    root.set_input("second_flag", "2021", np.array([0.0]))
    branch = root.get_branch("branch")

    assert branch.calculate("source", "2021").tolist() == [3.0]
    assert _stored_keys(branch, "source") == {"branch:2021"}
    # Only inputs carry over, so a later year reads the default either way.
    assert branch.calculate("source", "2022").tolist() == [0.0]


def test_direct_sum_is_taken_again_when_a_term_changes_an_earlier_input():
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "source"

    class result(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "result"

        def formula(person, period):
            if str(period) == "2020-02":
                january = person("source", "2020-01")
                if np.any(january == 1):
                    person.simulation.set_input(
                        "source", "2020-01", np.full(person.count, 3.0)
                    )
            return person("source", period)

    system = _one_person_system(source, result)
    root = SimulationBuilder().build_default_simulation(system)
    for month in periods.period("2020").get_subperiods(periods.MONTH):
        root.set_input("source", month, np.array([1.0]))
    branch = root.get_branch("branch")

    assert branch.calculate_add("result", "2020").tolist() == [14.0]


def test_input_a_formula_sets_wins_over_a_carried_over_default():
    """A formula returning None after setting its own period's input."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "source"

        def formula_2020(person, period):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))

    system = _one_person_system(source)
    system.auto_carry_over_input_variables = True
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", "2021", np.array([9.0]))  # later: no carry-over
    branch = root.get_branch("branch")

    assert branch.calculate("source", "2020").tolist() == [3.0]


def test_input_set_under_the_default_key_during_a_branch_calculation_wins():
    """Holder.set_input stores under "default", which the branch reads."""

    def source(person, period):
        person.simulation.get_holder("source").set_input(
            period, np.full(person.count, 3.0)
        )
        return np.ones(person.count)

    system = _one_person_system(_yearly_variable("source", source))
    branch = SimulationBuilder().build_default_simulation(system).get_branch("b")

    assert branch.calculate("source", "2020").tolist() == [3.0]
    assert branch.calculate("source", "2020").tolist() == [3.0]


def test_direct_divide_keeps_ignoring_an_earlier_monthly_input():
    """Only an input set during the calculation wins; one stored before does not."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def store_whole_period(holder, period, array):
        holder._set(period, array)

    class flag(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "flag"

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "source"
        set_input = store_whole_period

        def formula(person, period):
            if np.any(person("flag", "2020") == 0):
                person.simulation.set_input("flag", "2020", np.ones(person.count))
            return np.full(person.count, 120.0)

    system = _one_person_system(flag, source)

    def branch(final_inputs):
        root = SimulationBuilder().build_default_simulation(system)
        root.set_input("flag", "2020", np.array([0.0]))
        root.set_input("source", "2020-01", np.array([99.0]))
        child = root.get_branch("b")
        if final_inputs:
            child.set_input("flag", "2020", np.array([1.0]))
        return child

    fresh = branch(final_inputs=True).calculate_divide("source", "2020-01")
    assert fresh.tolist() == [10.0]
    assert branch(final_inputs=False).calculate_divide(
        "source", "2020-01"
    ).tolist() == [10.0]


def test_reruns_do_not_multiply_through_nested_calculations():
    """Only the outermost calculation runs again; the inner ones run with it."""
    from collections import Counter

    calls = Counter()

    def leaf(person, period):
        calls["leaf"] += 1
        value = person("source", period)
        person.simulation.set_input("source", period, value + 1)  # every run
        return value

    def level(name, inner):
        def formula(person, period):
            calls[name] += 1
            return person(inner, period)

        return formula

    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable("level1", leaf),
        _yearly_variable("level2", level("level2", "level1")),
        _yearly_variable("level3", level("level3", "level2")),
    )
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", "2020", np.array([0.0]))
    branch = root.get_branch("branch")
    branch.calculate("level3", "2020")

    reruns = simulation_module._RERUNS_AFTER_INPUT_CHANGE
    assert calls == {"leaf": reruns + 1, "level2": reruns + 1, "level3": reruns + 1}
    assert branch._calculations_in_flight == 0


def test_input_handler_calling_calculate_directly_still_drops():
    """A private _calculate (a carry-over, no formula) also counts as calculating."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def two_months(holder, period, array):
        holder._set(period.first_month, array)
        holder.simulation._calculate("source", periods.period("2020-03"))
        holder._set(period.first_month.offset(1), array)

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "source"
        set_input = two_months

    system = _one_person_system(source)
    system.auto_carry_over_input_variables = True

    def branch(handler_input):
        root = SimulationBuilder().build_default_simulation(system)
        root.set_input("source", "2020-01", np.array([1.0]))
        root.set_input("source", "2020-02", np.array([1.0]))
        child = root.get_branch("branch")
        if handler_input:
            child.set_input("source", "2020", np.array([3.0]))
        else:
            child.set_input("source", "2020-01", np.array([3.0]))
            child.set_input("source", "2020-02", np.array([3.0]))
        return child

    assert branch(handler_input=False).calculate("source", "2020-03").tolist() == [3.0]
    assert branch(handler_input=True).calculate("source", "2020-03").tolist() == [3.0]


def _person_variable(name, formula=None, definition_period=periods.YEAR):
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    namespace = {
        "value_type": float,
        "entity": entities.Person,
        "definition_period": definition_period,
        "label": name,
    }
    if formula is not None:
        namespace["formula"] = formula
    return type(name, (Variable,), namespace)


def _leaf_that_sets_its_source(person, period):
    previous = person("source", period.this_year)
    if np.any(previous != 3.0):
        person.simulation.set_input(
            "source", period.this_year, np.full(person.count, 3.0)
        )
    return previous * 2


def _child_outer(person, period):
    return person.simulation.parent_branch.calculate("from_child", period)


@pytest.mark.parametrize("mode", ["calculate", "add", "divide"])
def test_result_refused_in_one_simulation_is_not_kept_by_its_caller_in_another(mode):
    """A parent formula calling into a branch whose formula changes its own input."""

    def from_child(person, period):
        worker = person.simulation.get_branch("worker")
        if mode == "add":
            return worker.calculate_add("leaf", period)
        if mode == "divide":
            return worker.calculate_divide("leaf", period.first_month)
        return worker.calculate("leaf", period)

    def result_with(input_first):
        def result(person, period):
            simulation = person.simulation
            worker = simulation.get_branch("worker")
            try:
                if input_first:
                    worker.set_input("source", period, np.full(person.count, 3.0))
                return worker.calculate("child_outer", period)
            finally:
                del simulation.branches["worker"]

        return result

    def run(input_first):
        leaf_period = periods.MONTH if mode == "add" else periods.YEAR
        system = _one_person_system(
            _person_variable("source"),
            _person_variable("leaf", _leaf_that_sets_its_source, leaf_period),
            _person_variable("from_child", from_child),
            _person_variable("child_outer", _child_outer),
            _person_variable("result", result_with(input_first)),
        )
        root = SimulationBuilder().build_default_simulation(system)
        root.set_input("source", "2020", np.array([1.0]))
        return (
            root.calculate("result", "2020").tolist(),
            root.calculate("from_child", "2020").tolist(),
        )

    assert run(input_first=False) == run(input_first=True)


def test_input_stored_with_an_earlier_number_still_wins():
    """Inputs are numbered when stored, whatever number a caller passes."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def january_only(holder, period, array):
        holder._set(period.first_month, array, sequence_number=1)

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "source"
        set_input = january_only

        def formula(person, period):
            person.simulation.set_input("source", "2020", np.full(person.count, 42.0))
            return np.ones(person.count)

    system = _one_person_system(source)
    branch = SimulationBuilder().build_default_simulation(system).get_branch("b")

    assert branch.calculate("source", "2020-01").tolist() == [42.0]
    assert branch.get_holder("source")._is_input(periods.period("2020-01"), "b")


def test_direct_sum_runs_its_terms_again_only_as_a_whole():
    from collections import Counter

    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    calls = Counter()

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "source"

    class counted(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "counted"

        def formula(person, period):
            calls["counted"] += 1
            value = person("source", period)
            person.simulation.set_input("source", period, value + 1)  # every run
            return value

    system = _one_person_system(source, counted)
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", "2020-01", np.array([0.0]))
    branch = root.get_branch("branch")
    branch.calculate_add("counted", "2020-01")

    assert calls["counted"] == simulation_module._RERUNS_AFTER_INPUT_CHANGE + 1


def test_input_change_in_an_unrelated_simulation_leaves_this_one_caching():
    """A settled result from another family's simulation is kept."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def leaf(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return person("source", period) * 2

    other_root = SimulationBuilder().build_default_simulation(
        _one_person_system(_yearly_variable("source"), _yearly_variable("leaf", leaf))
    )
    other_root.set_input("source", "2020", np.array([1.0]))
    other = other_root.get_branch("worker")

    class result(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "result"

        def formula_2020(person, period):
            return other.calculate("leaf", "2020")

        def formula_2021(person, period):
            return None

    system = _one_person_system(result)
    system.auto_carry_over_input_variables = True
    branch = SimulationBuilder().build_default_simulation(system).get_branch("consumer")

    assert branch.calculate("result", "2020").tolist() == [6.0]
    assert _stored_keys(branch, "result") == {"consumer:2020"}
    # Only inputs carry over, so a later year reads the default either way.
    assert branch.calculate("result", "2021").tolist() == [0.0]


def test_refused_result_is_not_kept_by_a_caller_in_another_family():
    """A worker in its own family calls the consumer, which calls the worker again."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def variable(name, formula=None):
        namespace = {
            "value_type": float,
            "entity": entities.Person,
            "definition_period": periods.YEAR,
            "label": name,
        }
        if formula is not None:
            namespace["formula"] = formula
        return type(name, (Variable,), namespace)

    def run(input_first):
        holders = {}

        def leaf(person, period):
            previous = person("source", period)
            if np.any(previous != 3.0):
                person.simulation.set_input(
                    "source", period, np.full(person.count, 3.0)
                )
            return previous * 2

        def worker_outer(person, period):
            return holders["consumer"].calculate("from_worker", period)

        worker_root = SimulationBuilder().build_default_simulation(
            _one_person_system(
                variable("source"),
                variable("leaf", leaf),
                variable("worker_outer", worker_outer),
            )
        )
        worker_root.set_input("source", "2020", np.array([1.0]))
        worker = worker_root.get_branch("worker")
        if input_first:
            worker.set_input("source", "2020", np.array([3.0]))

        consumer = (
            SimulationBuilder()
            .build_default_simulation(
                _one_person_system(
                    variable(
                        "from_worker",
                        lambda person, period: worker.calculate("leaf", period),
                    ),
                    variable(
                        "result",
                        lambda person, period: worker.calculate("worker_outer", period),
                    ),
                )
            )
            .get_branch("consumer")
        )
        holders["consumer"] = consumer
        return (
            consumer.calculate("result", "2020").tolist(),
            consumer.calculate("from_worker", "2020").tolist(),
        )

    assert run(input_first=False) == run(input_first=True) == ([6.0], [6.0])


def test_caller_in_the_same_family_runs_again_after_the_change():
    """A parent read its branch; a formula it then called changed the branch's input."""

    def run(input_first):
        def changes_source(person, period):
            if np.any(person("source", period) != 3.0):
                person.simulation.set_input(
                    "source", period, np.full(person.count, 3.0)
                )
            return np.zeros(person.count)

        def result(person, period):
            branch = person.simulation.branches["kept"]
            doubled = branch.calculate("doubled", period)  # read before the change
            branch.calculate("changes_source", period)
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
        kept = root.get_branch("kept")
        if input_first:
            kept.set_input("source", "2020", np.array([3.0]))
        first = root.calculate("result", "2020").tolist()
        return first, root.get_array("result", "2020").tolist()

    # The first run read 2 before the change, so the formula ran again.
    assert run(input_first=False) == run(input_first=True) == ([6.0], [6.0])


def _worker_and_consumer(leaf, *, auto_carry_over=False, worker_inputs=()):
    """Return ``run``, which builds a worker family that calls into a consumer.

    The worker family's ``worker_outer`` calls back into the consumer's
    ``from_worker``. ``run(input_first)`` builds both, calculates the
    consumer's ``result`` for 2020 twice, and returns both results as lists.
    """
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def variable(name, formula=None):
        namespace = {
            "value_type": float,
            "entity": entities.Person,
            "definition_period": periods.YEAR,
            "label": name,
        }
        if formula is not None:
            namespace["formula"] = formula
        return type(name, (Variable,), namespace)

    def run(input_first):
        holders = {}
        worker_system = _one_person_system(
            variable("source"),
            variable("leaf", leaf),
            variable(
                "worker_outer",
                lambda person, period: holders["consumer"].calculate(
                    "from_worker", period
                ),
            ),
        )
        worker_system.auto_carry_over_input_variables = auto_carry_over
        worker_root = SimulationBuilder().build_default_simulation(worker_system)
        worker_root.set_input("source", "2020", np.array([1.0]))
        for variable_name, period, value in worker_inputs:
            worker_root.set_input(variable_name, period, np.array([value]))
        worker = worker_root.get_branch("worker")
        if input_first:
            worker.set_input("source", "2020", np.array([3.0]))
        consumer = (
            SimulationBuilder()
            .build_default_simulation(
                _one_person_system(
                    variable(
                        "from_worker",
                        lambda person, period: worker.calculate("leaf", period),
                    ),
                    variable(
                        "result",
                        lambda person, period: worker.calculate("worker_outer", period),
                    ),
                )
            )
            .get_branch("consumer")
        )
        holders["consumer"] = consumer
        first = consumer.calculate("result", "2020").tolist()
        return first, consumer.calculate("result", "2020").tolist()

    return run


def test_refused_result_that_returns_early_still_taints_its_caller():
    """A carry-over default returned before any cache decision.

    It is returned after an input change.
    """

    def leaf(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
            return None  # carry-over finds only 2021: the default, early
        return np.full(person.count, 6.0)

    run = _worker_and_consumer(
        leaf, auto_carry_over=True, worker_inputs=[("leaf", "2021", 9.0)]
    )

    assert run(input_first=False) == run(input_first=True) == ([6.0], [6.0])


def test_caller_that_catches_an_error_after_an_input_change_runs_again():

    def leaf(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
            msg = "changed"
            raise ValueError(msg)
        return np.full(person.count, 6.0)

    worker_root = SimulationBuilder().build_default_simulation(
        _one_person_system(_yearly_variable("source"), _yearly_variable("leaf", leaf))
    )
    worker_root.set_input("source", "2020", np.array([1.0]))
    worker = worker_root.get_branch("worker")

    def result(person, period):
        try:
            return worker.calculate("leaf", period)
        except ValueError:
            return np.zeros(person.count)

    consumer = (
        SimulationBuilder()
        .build_default_simulation(
            _one_person_system(_yearly_variable("result", result))
        )
        .get_branch("consumer")
    )

    # The first run fell back to 0 after the change, so the formula ran again.
    assert consumer.calculate("result", "2020").tolist() == [6.0]
    assert consumer.get_array("result", "2020").tolist() == [6.0]


@pytest.mark.parametrize("worker_kind", ["other_family", "own_branch_in_a_thread"])
def test_earlier_read_is_read_again_after_the_worker_changes_its_input(worker_kind):
    """A formula that read a value before its simulation's input changed runs again."""
    import threading

    def changes_source(person, period):
        if np.any(person("source", period) != 3.0):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return np.zeros(person.count)

    worker_variables = (
        _yearly_variable("source"),
        _yearly_variable(
            "doubled", lambda person, period: person("source", period) * 2
        ),
        _yearly_variable("changes_source", changes_source),
    )

    if worker_kind == "other_family":
        worker_root = SimulationBuilder().build_default_simulation(
            _one_person_system(*worker_variables)
        )
        worker_root.set_input("source", "2020", np.array([1.0]))
        worker = worker_root.get_branch("worker")

        def result(person, period):
            doubled = worker.calculate("doubled", period)
            worker.calculate("changes_source", period)
            return doubled

        simulation = SimulationBuilder().build_default_simulation(
            _one_person_system(_yearly_variable("result", result))
        )
    else:

        def result(person, period):
            branch = person.simulation.branches["kept"]
            doubled = branch.calculate("doubled", period)
            thread = threading.Thread(
                target=branch.calculate, args=("changes_source", period)
            )
            thread.start()
            thread.join()
            return doubled

        simulation = SimulationBuilder().build_default_simulation(
            _one_person_system(*worker_variables, _yearly_variable("result", result))
        )
        simulation.set_input("source", "2020", np.array([1.0]))
        simulation.get_branch("kept")

    assert simulation.calculate("result", "2020").tolist() == [6.0]
    assert simulation.get_array("result", "2020").tolist() == [6.0]


def test_settled_call_into_own_branch_keeps_the_result():
    """The branch's change settles before returning: nothing the caller holds is old."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def leaf(person, period):
        if np.any(person("source", period) != 3):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return person("source", period) * 2

    class result(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "result"

        def formula_2020(person, period):
            return person.simulation.branches["worker"].calculate("leaf", "2020")

        def formula_2021(person, period):
            return None

    system = _one_person_system(
        _yearly_variable("source"), _yearly_variable("leaf", leaf), result
    )
    system.auto_carry_over_input_variables = True
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", "2020", np.array([1.0]))
    root.get_branch("worker")

    assert root.calculate("result", "2020").tolist() == [6.0]
    assert _stored_keys(root, "result") == {"default:2020"}
    # Only inputs carry over, so a later year reads the default either way.
    assert root.calculate("result", "2021").tolist() == [0.0]


def test_input_a_formula_sets_for_its_own_period_wins():
    """As it would had the input been set before the calculation."""

    def source(person, period):
        person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return np.ones(person.count)

    system = _one_person_system(_yearly_variable("source", source))
    branch = SimulationBuilder().build_default_simulation(system).get_branch("b")

    assert branch.calculate("source", "2020").tolist() == [3.0]
    assert branch.calculate("source", "2020").tolist() == [3.0]
    assert branch.get_holder("source")._is_input(periods.period("2020"), "b")


def test_input_handler_that_calculates_between_its_stores():
    """Values a handler calculates before its last store are dropped after it."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def two_months(holder, period, array):
        holder._set(period.first_month, array)
        holder.simulation.calculate("total", period)
        holder._set(period.first_month.offset(1), array)

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "source"
        set_input = two_months

    class total(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "total"

        def formula(person, period):
            first = period.first_month
            return person("source", first) + person("source", first.offset(1))

    system = _one_person_system(source, total)
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", "2020-01", np.array([1.0]))
    root.set_input("source", "2020-02", np.array([1.0]))
    branch = root.get_branch("branch")
    branch.set_input("source", "2020", np.array([3.0]))

    assert branch.calculate("total", "2020").tolist() == [6.0]


def test_input_handler_that_fails_after_calculating():
    """The inputs it stored stay, so what it calculated before them drops."""
    from policyengine_core.country_template import entities
    from policyengine_core.variables import Variable

    def two_months_then_fail(holder, period, array):
        holder._set(period.first_month, array)
        holder.simulation.calculate("total", period)
        holder._set(period.first_month.offset(1), array)
        msg = "handler failed"
        raise RuntimeError(msg)

    class source(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.MONTH
        label = "source"
        set_input = two_months_then_fail

    class total(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "total"

        def formula(person, period):
            first = period.first_month
            return person("source", first) + person("source", first.offset(1))

    system = _one_person_system(source, total)
    root = SimulationBuilder().build_default_simulation(system)
    root.set_input("source", "2020-01", np.array([1.0]))
    root.set_input("source", "2020-02", np.array([1.0]))
    branch = root.get_branch("branch")
    with pytest.raises(RuntimeError, match="handler failed"):
        branch.set_input("source", "2020", np.array([3.0]))

    assert branch.calculate("total", "2020").tolist() == [6.0]


def test_branch_input_stops_macro_reads_before_any_read(monkeypatch):
    """A macro file for the branch's name may come from a branch without the input."""
    import policyengine_core.simulations.simulation as simulation_module

    class CachedResult:
        def __init__(self, tax_benefit_system):
            pass

        def set_cache_path(self, *args):
            pass

        def get_cache_path(self):
            return type("Path", (), {"exists": lambda self: True})()

        def get_cache_value(self, path):
            return np.array([2.0])  # written by another simulation's "override"

        def set_cache_value(self, path, value):
            pass

    monkeypatch.setattr(calculation_module, "SimulationMacroCache", CachedResult)
    monkeypatch.setattr(cached_calculation_module, "SimulationMacroCache", CachedResult)
    system = _one_person_system(
        _yearly_variable("source", lambda person, period: np.ones(person.count)),
        _yearly_variable("result", lambda person, period: person("source", period) * 2),
        _yearly_variable("total", lambda person, period: person("result", period) * 2),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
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
    branch.set_input("source", "2020", np.array([3.0]))  # before any calculation

    assert branch.calculate("total", "2020").tolist() == [12.0]


def test_result_obsolete_after_its_own_input_change_is_not_written_to_the_macro_cache(
    monkeypatch,
):
    import policyengine_core.simulations.simulation as simulation_module

    written = []

    class RecordingCache:
        def __init__(self, tax_benefit_system):
            pass

        def set_cache_path(self, *args):
            pass

        def get_cache_path(self):
            return type("Path", (), {"exists": lambda self: False})()

        def get_cache_value(self, path):
            return None

        def set_cache_value(self, path, value):
            written.append(np.array(value).tolist())

    def result(person, period):
        source = person("source", period)
        if np.any(source == 1):
            person.simulation.set_input("source", period, np.full(person.count, 3.0))
        return source * 2

    monkeypatch.setattr(calculation_module, "SimulationMacroCache", RecordingCache)
    monkeypatch.setattr(
        cached_calculation_module, "SimulationMacroCache", RecordingCache
    )
    system = _one_person_system(
        _yearly_variable("source", lambda person, period: np.ones(person.count)),
        _yearly_variable("result", result),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.dataset = type(
        "Dataset", (), {"file_path": simulation_module.Path("cache"), "name": "d"}
    )()
    monkeypatch.setattr(
        type(simulation),
        "check_macro_cache",
        lambda self, variable, period: variable == "result",
    )
    branch = simulation.get_branch("b")

    assert branch.calculate("result", "2020").tolist() == [6.0]
    assert [2.0] not in written  # the first run's result, from the old input


def test_macro_cache_read_counts_as_depending_on_every_input(monkeypatch):
    """What a macro-cache value was calculated from was never calculated here."""
    import policyengine_core.simulations.simulation as simulation_module

    class CachedResult:
        def __init__(self, tax_benefit_system):
            pass

        def set_cache_path(self, *args):
            pass

        def get_cache_path(self):
            return type("Path", (), {"exists": lambda self: True})()

        def get_cache_value(self, path):
            return np.array([2.0])

        def set_cache_value(self, path, value):
            pass

    monkeypatch.setattr(calculation_module, "SimulationMacroCache", CachedResult)
    monkeypatch.setattr(cached_calculation_module, "SimulationMacroCache", CachedResult)
    system = _one_person_system(
        _yearly_variable("source", lambda person, period: np.ones(person.count)),
        _yearly_variable("result", lambda person, period: person("source", period) * 2),
        _yearly_variable("total", lambda person, period: person("result", period) * 2),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    system.data_modified = False  # adding variables marks the system modified
    simulation.macro_cache_read = True
    simulation.dataset = type(
        "Dataset", (), {"file_path": simulation_module.Path("cache"), "name": "d"}
    )()
    monkeypatch.setattr(
        type(simulation),
        "check_macro_cache",
        lambda self, variable, period: variable == "result",
    )
    assert simulation.calculate("total", "2020").tolist() == [4.0]
    assert not simulation.get_holder("source").get_known_periods()  # never calculated

    branch = simulation.get_branch("branch")
    branch.set_input("source", "2020", np.array([3.0]))  # never calculated here

    assert branch.calculate("total", "2020").tolist() == [12.0]


def test_history_hand_back_failure_still_ends_the_calculation(monkeypatch):
    def fail(self):
        msg = "hand-back failed"
        raise RuntimeError(msg)

    system = _one_person_system(
        _yearly_variable("source", lambda person, period: np.ones(person.count))
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    monkeypatch.setattr(type(simulation), "_share_store_history_with_caller", fail)

    with pytest.raises(RuntimeError, match="hand-back failed"):
        simulation.calculate("source", "2020")

    assert simulation._calculations_in_flight == 0
    assert not simulation.tracer.stack


def test_failed_calculation_in_another_simulation_hands_its_history_back():
    """Whether a calculation fails can depend on what it read."""

    def checked(person, period):
        source = person("source", period)
        if (source == 0).any():
            msg = "source is zero"
            raise ValueError(msg)
        return source * 2

    def result(person, period):
        simulation = person.simulation
        child = simulation.get_branch("child")
        try:
            return child.calculate("checked", period)
        except ValueError:
            return np.full(person.count, 7.0)
        finally:
            del simulation.branches["child"]

    system = _one_person_system(
        _yearly_variable("source", lambda person, period: np.zeros(person.count)),
        _yearly_variable("checked", checked),
        _yearly_variable("result", result),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    assert simulation.calculate("result", "2020").tolist() == [7.0]

    branch = simulation.get_branch("branch")
    branch.set_input("source", "2020", np.array([3.0]))

    assert branch.calculate("result", "2020").tolist() == [6.0]


def test_restored_simulation_drops_restored_values_an_input_may_have_fed(tmp_path):
    from policyengine_core.tools.simulation_dumper import (
        dump_simulation,
        restore_simulation,
    )

    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable("result", lambda person, period: person("source", period) * 2),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("source", "2020", np.array([1.0]))
    simulation.calculate("result", "2020")
    dump_simulation(simulation, str(tmp_path / "dump"))

    restored = restore_simulation(str(tmp_path / "dump"), system)
    branch = restored.get_branch("branch")
    branch.set_input("source", "2020", np.array([3.0]))

    assert branch.calculate("result", "2020").tolist() == [6.0]
    assert restored.calculate("source", "2020").tolist() == [1.0]  # still an input


@pytest.mark.parametrize("read", ["carried_over", "not_kept"])
def test_restored_values_drop_without_records_of_what_they_read(tmp_path, read):
    """A dump keeps values, not what each was calculated from."""
    from policyengine_core.tools.simulation_dumper import (
        dump_simulation,
        restore_simulation,
    )

    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable(
            "result", lambda person, period: person("source", period) * 2 + 7
        ),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    if read == "carried_over":
        system.auto_carry_over_input_variables = True
        simulation.set_input("source", "2020", np.array([1.0]))
        override, fresh_inputs = "2021", {"2020": 1.0, "2021": 3.0}
    else:
        system.cache_blacklist = {"source"}
        simulation.opt_out_cache = True
        override, fresh_inputs = "2022", {"2022": 3.0}
    simulation.calculate("result", "2022")
    dump_simulation(simulation, str(tmp_path / "dump"))

    restored = restore_simulation(str(tmp_path / "dump"), system)
    branch = restored.get_branch("branch")
    branch.set_input("source", override, np.array([3.0]))

    fresh = SimulationBuilder().build_default_simulation(system)
    for period, value in fresh_inputs.items():
        fresh.set_input("source", period, np.array([value]))
    assert (
        branch.calculate("result", "2022").tolist()
        == fresh.calculate("result", "2022").tolist()
    )


def test_dump_of_a_branch_holds_the_branch_values(tmp_path):
    from policyengine_core.tools.simulation_dumper import (
        dump_simulation,
        restore_simulation,
    )

    system = _one_person_system(
        _yearly_variable("source"),
        _yearly_variable("result", lambda person, period: person("source", period) * 2),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("source", "2020", np.array([1.0]))
    simulation.set_input("source", "2021", np.array([5.0]))
    branch = simulation.get_branch("branch")
    branch.set_input("source", "2020", np.array([3.0]))
    branch.calculate("result", "2020")
    dump_simulation(branch, str(tmp_path / "dump"))

    restored = restore_simulation(str(tmp_path / "dump"), system)

    assert restored.calculate("source", "2020").tolist() == [3.0]
    assert restored.calculate("source", "2021").tolist() == [5.0]  # inherited
    assert restored.calculate("result", "2020").tolist() == [6.0]
    holder = restored.get_holder("source")
    assert holder._is_input(periods.period("2020"))
    assert holder._is_input(periods.period("2021"))


def test_merge_reads_again_what_was_recorded_while_it_merged():
    """A record added to the source during a merge (another thread) is not skipped."""
    source = StoreHistory()
    source.record_store("a", periods.period("2020"), 1)
    destination = StoreHistory()
    original = destination.record_store
    calls = []

    def record_store(variable_name, period, sequence_number):
        if not calls:  # the other thread records while this merge runs
            source.record_store("v", periods.period("2020"), 2)
        calls.append(variable_name)
        original(variable_name, period, sequence_number)

    destination.record_store = record_store
    destination.merge(source)
    destination.merge(source)

    assert destination.earliest_dependency("v", periods.period("2020")) == 2


def test_history_pickled_before_journals_still_records():
    import pickle

    history = StoreHistory()
    history.record_store("v", periods.period("2020"), 1)
    del history._journal, history._generation  # as pickled before journals
    restored = pickle.loads(pickle.dumps(history))  # noqa: S301  # reads a pickle this test wrote itself

    restored.record_store("w", periods.period("2020"), 2)

    assert restored.earliest_dependency("w", periods.period("2020")) == 2
