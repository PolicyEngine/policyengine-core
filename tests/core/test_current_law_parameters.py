"""Reading current law's parameter values with ``parameters.current_law(period)``.

A formula receives its simulation's parameters, which hold the reform's values
in a reform simulation. ``parameters.current_law(period)`` gives the
current-law system's values at the same date. A traced or recorded simulation
keeps those reads apart from the formula's own, because a reform that changes a
parameter's value does not change current law's value of it.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import gc
import pickle
import weakref
from typing import Any

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.country_template.entities import Person
from policyengine_core.parameters import CalculationInputs, Parameter, ParameterNode
from policyengine_core.periods import MONTH
from policyengine_core.reforms import Reform
from policyengine_core.simulations import (
    DependencyKey,
    DependencyRecord,
    _simulation_current_law,
)
from policyengine_core.simulations import Simulation as CoreSimulation
from policyengine_core.simulations.dependency_record import (
    CURRENT_LAW_PARAMETERS,
    CurrentLawCallRecord,
)
from policyengine_core.simulations.reform_matching import classify_keys
from policyengine_core.taxbenefitsystems.parameter_build import (
    apply_parameter_changes,
)
from policyengine_core.taxscales import TaxScaleLike
from policyengine_core.tools.dependency_map import collect_edges
from policyengine_core.tracers import SimpleTracer
from policyengine_core.variables import Variable
from tests.fixtures.tree_kept_elsewhere import keep_tree_elsewhere

PERIOD = "2022-01"
INCOME_TAX_RATE = "taxes.income_tax_rate"
SOCIAL_SECURITY_SCALE = "taxes.social_security_contribution"
CURRENT_LAW_RATE = 0.15
REFORM_RATE = 0.42
SALARIES = [1000.0, 3000.0]
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: SALARIES[0]}},
        "b": {"salary": {PERIOD: SALARIES[1]}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}
ZONES = np.array(["zone_2", "zone_1"])
NO_VALUE = "no value at this date"


class SystemWithZones(CountryTaxBenefitSystem):
    """The country template with an amount that differs by zone."""

    def load_parameters(self, path_to_yaml_dir):
        super().load_parameters(path_to_yaml_dir)
        assert self.parameters is not None
        self.parameters.add_child(
            "zones",
            ParameterNode(
                "zones",
                data={
                    "amount": {
                        "zone_1": {"values": {"2015-01-01": 100}},
                        "zone_2": {"values": {"2015-01-01": 200}},
                    }
                },
            ),
        )


def person_variable(name, formula):
    """Return a monthly variable of a person, calculated by ``formula``."""
    return type(
        name,
        (Variable,),
        {
            "value_type": float,
            "entity": Person,
            "definition_period": MONTH,
            "label": name,
            "formula": formula,
        },
    )


@functools.cache
def zones_simulation_class() -> Any:
    """Return a simulation class whose current law is the template with zones."""

    class ZonesSimulation(Simulation):
        default_tax_benefit_system = SystemWithZones
        default_tax_benefit_system_instance = SystemWithZones()

    return ZonesSimulation


def simulation_with(formulas, reform_values=None, *, trace=False) -> Any:
    """Return a simulation whose system also has a variable for each formula."""

    class SystemWithFormulas(SystemWithZones):
        def __init__(self, reform=None):
            super().__init__(reform=reform)
            for name, formula in formulas.items():
                self.add_variable(person_variable(name, formula))

    class SimulationWithFormulas(Simulation):
        default_tax_benefit_system = SystemWithFormulas
        default_tax_benefit_system_instance = SystemWithFormulas()

    simulation_class: Any = SimulationWithFormulas
    reform = None if reform_values is None else Reform.from_dict(reform_values)
    return simulation_class(situation=SITUATION, reform=reform, trace=trace)


def reform_run_of(simulation, reform_values):
    """Return a reform run of ``simulation``'s class, whose variables are the same."""
    return type(simulation)(situation=SITUATION, reform=Reform.from_dict(reform_values))


def key(variable, *branch_names):
    return DependencyKey.of(("default", *branch_names), variable, PERIOD)


def set_income_tax_rate(system, rate):
    system.parameters.taxes.income_tax_rate.update(start="2015-01-01", value=rate)


def current_law_tax(person, period, parameters):
    rate = parameters.current_law(period).taxes.income_tax_rate
    return person("salary", period) * rate


def own_and_current_law_reader(person, period, parameters):
    own_rate = parameters(period).taxes.income_tax_rate
    current_law_age = parameters.current_law(period).general.age_of_majority
    return person("salary", period) * own_rate + current_law_age


RATE_REFORM = {INCOME_TAX_RATE: {"2015-01-01": REFORM_RATE}}
AGE_REFORM = {"general.age_of_majority": {"2015-01-01": 21}}


# ----- Values ----- #


@pytest.mark.parametrize("trace", [False, True])
def test_formula_reads_current_law_parameters(trace):
    def own_tax(person, period, parameters):
        return person("salary", period) * parameters(period).taxes.income_tax_rate

    simulation = simulation_with(
        {"current_law_tax": current_law_tax, "own_tax": own_tax},
        RATE_REFORM,
        trace=trace,
    )

    current_law_values = simulation.calculate("current_law_tax", PERIOD)
    np.testing.assert_allclose(
        current_law_values, np.array(SALARIES) * CURRENT_LAW_RATE, rtol=1e-6
    )
    np.testing.assert_allclose(
        simulation.calculate("own_tax", PERIOD),
        np.array(SALARIES) * REFORM_RATE,
        rtol=1e-6,
    )
    # Reading a parameter needs no copy of the simulation under current law.
    assert "baseline" not in simulation.branches


def parameter_values(parameters_at_instant, tree, path=""):
    """Return every value and scale under a node at an instant, by path.

    A parameter or node with no value at the instant is given as ``NO_VALUE``.
    """
    values = {}
    for name, child in tree.children.items():
        child_path = f"{path}.{name}" if path else name
        value = getattr(parameters_at_instant, name, NO_VALUE)
        if isinstance(child, ParameterNode) and value is not NO_VALUE:
            values.update(parameter_values(value, child, child_path))
        elif isinstance(value, TaxScaleLike):
            values[child_path] = (
                value.thresholds,
                getattr(value, "rates", None),
                getattr(value, "amounts", None),
            )
        else:
            values[child_path] = value
    return values


@pytest.mark.parametrize("date", ["2013-06-01", "2016-01-01", "2022-01-01"])
def test_current_law_parameters_equal_own_without_reform(date):
    found = {}

    def reads_everything(person, period, parameters):
        tree = person.simulation.tax_benefit_system.parameters
        found["own"] = parameter_values(parameters(date), tree)
        found["current law"] = parameter_values(parameters.current_law(date), tree)
        return person("salary", period)

    simulation = simulation_with({"reads_everything": reads_everything})
    simulation.calculate("reads_everything", PERIOD)

    assert INCOME_TAX_RATE in found["own"]
    assert SOCIAL_SECURITY_SCALE in found["own"]
    assert found["current law"] == found["own"]


def test_current_law_parameters_are_the_simulations_own_when_it_compares_with_nothing():
    """A system given with its changes, and no reform, is that run's current law."""
    system = zones_simulation_class().default_tax_benefit_system_instance.clone()
    set_income_tax_rate(system, REFORM_RATE)
    system.add_variable(person_variable("current_law_tax", current_law_tax))
    simulation = zones_simulation_class()(
        tax_benefit_system=system, situation=SITUATION
    )

    np.testing.assert_allclose(
        simulation.calculate("current_law_tax", PERIOD),
        np.array(SALARIES) * REFORM_RATE,
        rtol=1e-6,
    )


def test_current_law_parameters_are_those_of_a_simulation_assigned_to_baseline():
    simulation = simulation_with({"current_law_tax": current_law_tax}, RATE_REFORM)
    system = simulation.default_tax_benefit_system_instance.clone()
    set_income_tax_rate(system, 0.05)
    simulation.baseline = type(simulation)(
        tax_benefit_system=system, situation=SITUATION
    )

    np.testing.assert_allclose(
        simulation.calculate("current_law_tax", PERIOD),
        np.array(SALARIES) * 0.05,
        rtol=1e-6,
    )


@pytest.mark.parametrize("trace", [False, True])
def test_current_law_gives_arrays_scales_and_missing_paths(trace):
    def reads_each_kind(person, period, parameters):
        current_law = parameters.current_law(period)
        with pytest.raises(AttributeError, match="no_such_tax"):
            _ = current_law.taxes.no_such_tax
        by_zone = current_law.zones.amount[ZONES]
        contribution = current_law.taxes.social_security_contribution.calc(
            person("salary", period) * 12
        )
        return by_zone + contribution

    simulation = simulation_with(
        {"reads_each_kind": reads_each_kind},
        {
            "zones.amount.zone_1": {"2015-01-01": 999},
            f"{SOCIAL_SECURITY_SCALE}[0].rate": {"2015-01-01": 0.5},
        },
        trace=trace,
    )
    values = simulation.calculate("reads_each_kind", PERIOD)

    current_law_system = simulation.default_tax_benefit_system_instance
    scale = current_law_system.parameters(PERIOD).taxes.social_security_contribution
    expected = np.array([200, 100]) + scale.calc(np.array(SALARIES) * 12)
    np.testing.assert_allclose(values, expected, rtol=1e-6)
    if trace:
        (tree,) = simulation.tracer.trees
        assert [read.name for read in tree.current_law_parameters] == [
            "taxes.no_such_tax",
            "zones.amount",
            SOCIAL_SECURITY_SCALE,
        ]


@pytest.mark.parametrize("trace", [False, True])
def test_parameters_still_give_the_undated_tree(trace):
    """Many formulas pick a parameter before they pick the date."""

    def reads_the_tree(person, period, parameters):
        by_attribute = parameters.taxes.income_tax_rate(period)
        by_path = parameters.get_child(INCOME_TAX_RATE)(period)
        by_children = parameters.children["taxes"].children["income_tax_rate"](period)
        assert by_attribute == by_path == by_children
        assert not hasattr(parameters, "no_such_folder")
        return person("salary", period) * by_attribute

    simulation = simulation_with(
        {"reads_the_tree": reads_the_tree}, RATE_REFORM, trace=trace
    )

    np.testing.assert_allclose(
        simulation.calculate("reads_the_tree", PERIOD),
        np.array(SALARIES) * REFORM_RATE,
        rtol=1e-6,
    )


@pytest.mark.parametrize("trace", [False, True])
def test_parameters_take_the_date_as_instant_and_can_be_copied(trace):
    """The parameter tree, which formulas received before, allowed both."""

    def copies_the_parameters(person, period, parameters):
        rate = parameters(instant=period).taxes.income_tax_rate
        assert pickle.dumps(parameters)
        for copied in (copy.copy(parameters), copy.deepcopy(parameters)):
            assert copied(period).taxes.income_tax_rate == rate
            current_law = copied.current_law(period)
            assert current_law.taxes.income_tax_rate == CURRENT_LAW_RATE
        return person("salary", period) * rate

    simulation = simulation_with(
        {"copies_the_parameters": copies_the_parameters}, RATE_REFORM, trace=trace
    )

    np.testing.assert_allclose(
        simulation.calculate("copies_the_parameters", PERIOD),
        np.array(SALARIES) * REFORM_RATE,
        rtol=1e-6,
    )


def test_parameters_can_be_copied_when_there_is_no_current_law_system():
    """Core's own class has no default system to compare a reform with."""

    def reads_a_copy(person, period, parameters):
        with pytest.raises(ValueError, match="no current-law parameters to read"):
            parameters.current_law(period)
        copied = copy.deepcopy(parameters)
        with pytest.raises(ValueError, match="no current-law parameters to read"):
            copied.current_law(period)
        return person("salary", period) * copied(period).taxes.income_tax_rate

    system = zones_simulation_class().default_tax_benefit_system_instance.clone()
    system.add_variable(person_variable("reads_a_copy", reads_a_copy))
    core_simulation_class: Any = CoreSimulation
    simulation = core_simulation_class(
        tax_benefit_system=system,
        situation=SITUATION,
        reform=Reform.from_dict(RATE_REFORM),
    )

    np.testing.assert_allclose(
        simulation.calculate("reads_a_copy", PERIOD),
        np.array(SALARIES) * REFORM_RATE,
        rtol=1e-6,
    )


# ----- Records of reads ----- #


def test_current_law_parameter_reads_are_recorded_apart(tmp_path):
    simulation = simulation_with(
        {"reader": own_and_current_law_reader, "current_law_tax": current_law_tax}
    )
    with simulation.record_dependencies() as recorder:
        simulation.calculate("reader", PERIOD)
        simulation.calculate("current_law_tax", PERIOD)
    record = recorder.record()

    reader = record.keys[key("reader")]
    assert reader.parameter_paths == (INCOME_TAX_RATE,)
    assert reader.current_law_parameter_paths == ("general.age_of_majority",)
    # The variable and period that made the read name its record.
    current_law_reader = record.keys[key("current_law_tax")]
    assert current_law_reader.parameter_paths == ()
    assert current_law_reader.current_law_parameter_paths == (INCOME_TAX_RATE,)
    # Not a declared current-law call, which would stop the value's reuse.
    assert not current_law_reader.flagged

    record.save(tmp_path / "record.json.gz")
    assert DependencyRecord.load(tmp_path / "record.json.gz") == record


def test_value_stored_for_another_key_keeps_the_current_law_reads_before_it():
    """An input a formula sets on a branch was calculated from what it had read."""

    def sets_salary_on_a_branch(person, period, parameters):
        rate = parameters.current_law(period).taxes.income_tax_rate
        branch = person.simulation.get_branch("raised")
        branch.set_input("salary", period, person("salary", period) * (1 + rate))
        return branch.calculate("income_tax", period)

    simulation = simulation_with({"branching": sets_salary_on_a_branch}, RATE_REFORM)
    with simulation.record_dependencies() as recorder:
        simulation.calculate("branching", PERIOD)

    branch_salary = DependencyKey.of(("default", "raised"), "salary", PERIOD)
    stored = recorder.record().keys[branch_salary]
    assert stored.current_law_parameter_paths == (INCOME_TAX_RATE,)


def test_full_tracer_keeps_current_law_parameter_reads_apart():
    simulation = simulation_with(
        {"reader": own_and_current_law_reader}, RATE_REFORM, trace=True
    )
    simulation.calculate("reader", PERIOD)

    (tree,) = simulation.tracer.trees
    assert [(read.name, read.value) for read in tree.parameters] == [
        (INCOME_TAX_RATE, REFORM_RATE)
    ]
    assert [
        (read.name, read.period, read.branch_name)
        for read in tree.current_law_parameters
    ] == [("general.age_of_majority", "2022-01-01", "default")]


def test_tracer_without_the_current_law_method_is_not_told_of_the_reads():
    """A country package's tracer may have been written before core had it."""

    class OlderTracer(SimpleTracer):
        record_current_law_parameter_access: Any = property()

    simulation = simulation_with({"current_law_tax": current_law_tax}, trace=True)
    simulation.tracer = OlderTracer()
    assert not hasattr(simulation.tracer, "record_current_law_parameter_access")

    np.testing.assert_allclose(
        simulation.calculate("current_law_tax", PERIOD),
        np.array(SALARIES) * CURRENT_LAW_RATE,
        rtol=1e-6,
    )


def test_dependency_map_lists_current_law_parameter_reads():
    """A change to the law's own value changes the result of such a formula."""
    simulation = simulation_with({"current_law_tax": current_law_tax}, trace=True)
    simulation.calculate("current_law_tax", PERIOD)

    readers, _ = collect_edges(simulation)
    assert readers[INCOME_TAX_RATE] == {"current_law_tax"}


# ----- Reusing a recorded current-law run ----- #


def test_reform_matching_ignores_current_law_parameter_reads():
    formulas = {
        "current_law_tax": current_law_tax,
        "reader": own_and_current_law_reader,
    }
    current_law_run = simulation_with(formulas)
    with current_law_run.record_dependencies() as recorder:
        for variable in formulas:
            current_law_run.calculate(variable, PERIOD)
    reform_run = reform_run_of(current_law_run, RATE_REFORM)

    classification = classify_keys(recorder.record(), reform_run)

    assert classification.refusal is None
    assert key("reader") in classification.recomputed
    assert key("current_law_tax") in classification.reusable
    assert key("current_law_tax") not in classification.conditional
    np.testing.assert_array_equal(
        reform_run.calculate("current_law_tax", PERIOD),
        current_law_run.calculate("current_law_tax", PERIOD),
    )


def test_reform_matching_flags_current_law_reads_on_a_branch_with_its_own_system():
    """Without a reform, current law on such a branch is the branch's system."""

    def taxes_a_changed_branch(person, period, parameters):
        branch = person.simulation.get_branch("changed", clone_system=True)
        set_income_tax_rate(branch.tax_benefit_system, REFORM_RATE)
        return branch.calculate("current_law_tax", period)

    current_law_run = simulation_with(
        {"current_law_tax": current_law_tax, "branching": taxes_a_changed_branch}
    )
    with current_law_run.record_dependencies() as recorder:
        recorded_values = current_law_run.calculate("branching", PERIOD)
    # The reform changes a parameter none of these formulas reads.
    reform_run = reform_run_of(current_law_run, AGE_REFORM)

    classification = classify_keys(recorder.record(), reform_run)

    # The value calculated from it is reusable only if the branch's is unchanged.
    branch_key = key("current_law_tax", "changed")
    assert recorder.record().keys[branch_key].current_law_calls == (
        CurrentLawCallRecord(CURRENT_LAW_PARAMETERS),
    )
    assert branch_key in classification.flagged
    assert classification.conditional[key("branching")] == {branch_key}
    np.testing.assert_allclose(
        recorded_values, np.array(SALARIES) * REFORM_RATE, rtol=1e-6
    )
    np.testing.assert_allclose(
        reform_run.calculate("branching", PERIOD),
        np.array(SALARIES) * CURRENT_LAW_RATE,
        rtol=1e-6,
    )


def branch_with_cloned_system(simulation):
    branch = simulation.get_branch("changed", clone_system=True)
    set_income_tax_rate(branch.tax_benefit_system, REFORM_RATE)
    return branch


def branch_with_assigned_system(simulation):
    branch = simulation.get_branch("changed")
    system = simulation.tax_benefit_system.clone()
    set_income_tax_rate(system, REFORM_RATE)
    branch.tax_benefit_system = system
    return branch


@pytest.mark.parametrize(
    "make_branch", [branch_with_cloned_system, branch_with_assigned_system]
)
@pytest.mark.parametrize("before_recording", [True, False])
def test_reform_matching_flags_current_law_reads_on_a_branch_the_caller_changed(
    make_branch, before_recording
):
    """No formula replaced the system, so the record lists no system change."""
    current_law_run = simulation_with({"current_law_tax": current_law_tax})
    if before_recording:
        branch = make_branch(current_law_run)
        with current_law_run.record_dependencies() as recorder:
            branch.calculate("current_law_tax", PERIOD)
    else:
        with current_law_run.record_dependencies() as recorder:
            make_branch(current_law_run).calculate("current_law_tax", PERIOD)
    reform_run = reform_run_of(current_law_run, AGE_REFORM)

    classification = classify_keys(recorder.record(), reform_run)

    branch_key = key("current_law_tax", "changed")
    assert classification.refusal is None
    assert branch_key in classification.flagged
    assert branch_key not in classification.reusable


def stops_comparing(person, period, parameters):
    branch = person.simulation.get_branch("other")
    branch.baseline = None
    return branch.calculate("current_law_tax", period)


def compares_with_another(person, period, parameters):
    branch = person.simulation.get_branch("other")
    branch.baseline = person.simulation.get_branch("plain")
    return branch.calculate("current_law_tax", period)


@pytest.mark.parametrize("formula", [stops_comparing, compares_with_another])
def test_reform_matching_flags_current_law_reads_after_a_formula_sets_baseline(formula):
    """The branch's current law is then the run's own system, reform included."""
    current_law_run = simulation_with(
        {"current_law_tax": current_law_tax, "branching": formula}
    )
    with current_law_run.record_dependencies() as recorder:
        recorded_values = current_law_run.calculate("branching", PERIOD)
    reform_run = reform_run_of(current_law_run, RATE_REFORM)

    classification = classify_keys(recorder.record(), reform_run)

    branch_key = key("current_law_tax", "other")
    assert branch_key in classification.flagged
    assert classification.conditional[key("branching")] == {branch_key}
    assert not np.array_equal(
        reform_run.calculate("branching", PERIOD), recorded_values
    )


def test_reform_matching_flags_a_current_law_read_that_an_error_left_unfinished():
    """The formula that catches the error is the one that depends on the read."""

    def refuses_a_high_rate(person, period, parameters):
        if parameters.current_law(period).taxes.income_tax_rate > 0.3:
            msg = "The rate is too high."
            raise ValueError(msg)
        return person("salary", period)

    def catches_the_error(person, period, parameters):
        branch = branch_with_cloned_system(person.simulation)
        try:
            return branch.calculate("refuses_a_high_rate", period)
        except ValueError:
            return person.empty_array()

    current_law_run = simulation_with(
        {
            "refuses_a_high_rate": refuses_a_high_rate,
            "catches_the_error": catches_the_error,
        }
    )
    with current_law_run.record_dependencies() as recorder:
        current_law_run.calculate("catches_the_error", PERIOD)
    reform_run = reform_run_of(current_law_run, AGE_REFORM)

    classification = classify_keys(recorder.record(), reform_run)

    assert key("catches_the_error") in classification.flagged
    np.testing.assert_allclose(
        reform_run.calculate("catches_the_error", PERIOD), SALARIES, rtol=1e-6
    )


def calculates_on_a_plain_branch(person, period, parameters):
    branch = person.simulation.get_branch("plain")
    return branch.calculate("current_law_tax", period)


def compares_with_nothing(simulation):
    """Leave ``simulation`` as a run without a reform is."""


def compares_with_its_clone(simulation):
    """Assign ``baseline`` as policyengine-uk does in every run."""
    simulation.baseline = simulation.clone()


def loses_its_current_law_record(simulation):
    """Leave ``simulation`` as one that core's constructor did not build."""
    del simulation.__dict__["_current_law"]


@pytest.mark.parametrize(
    "prepare",
    [compares_with_nothing, compares_with_its_clone, loses_its_current_law_record],
)
def test_reform_matching_reuses_current_law_reads_of_a_run_under_current_law(prepare):
    current_law_run = simulation_with(
        {
            "current_law_tax": current_law_tax,
            "branching": calculates_on_a_plain_branch,
        }
    )
    prepare(current_law_run)
    with current_law_run.record_dependencies() as recorder:
        # The branch would read the simulation's own value if it had one.
        current_law_run.calculate("branching", PERIOD)
        current_law_run.calculate("current_law_tax", PERIOD)

    classification = classify_keys(
        recorder.record(), reform_run_of(current_law_run, RATE_REFORM)
    )

    reused = {
        key("current_law_tax"),
        key("branching"),
        key("current_law_tax", "plain"),
    }
    assert reused <= classification.reusable
    assert not reused & classification.conditional.keys()


def test_reform_matching_reuses_current_law_reads_where_branches_copy_the_system():
    """As in policyengine-us, whose branches each have a system object of their own.

    The copies hold the parameters of the system they were made from.
    """

    def on_a_temporary_branch(person, period, parameters):
        with person.simulation.temporary_branch("trial") as branch:
            return branch.calculate("current_law_tax", period)

    simulation_class: Any = type(
        simulation_with(
            {
                "current_law_tax": current_law_tax,
                "on_a_plain_branch": calculates_on_a_plain_branch,
                "on_a_temporary_branch": on_a_temporary_branch,
                "on_another_temporary_branch": on_a_temporary_branch,
            }
        )
    )

    class CopiesItsSystem(simulation_class):
        def clone(self, *args, **options):
            cloned = super().clone(*args, **options)
            system = copy.copy(cloned.tax_benefit_system)
            system.parameters = copy.copy(system.parameters)
            cloned.tax_benefit_system = system
            return cloned

    current_law_run: Any = CopiesItsSystem(situation=SITUATION)
    readers = (
        "on_a_plain_branch",
        "on_a_temporary_branch",
        "on_another_temporary_branch",
    )
    with current_law_run.record_dependencies() as recorder:
        for reader in readers:
            current_law_run.calculate(reader, PERIOD)
        branch = current_law_run.branches["plain"]
        assert branch.tax_benefit_system is not current_law_run.tax_benefit_system

    classification = classify_keys(
        recorder.record(), reform_run_of(current_law_run, RATE_REFORM)
    )

    assert classification.flagged == frozenset()
    assert {key(reader) for reader in readers} <= classification.reusable


def test_reform_matching_reuses_current_law_reads_of_a_run_given_its_own_system():
    """The run compares with nothing, so its own system is its current law."""
    simulation_class: Any = type(simulation_with({"current_law_tax": current_law_tax}))
    system = simulation_class.default_tax_benefit_system_instance.clone()
    set_income_tax_rate(system, REFORM_RATE)
    recorded_run = simulation_class(tax_benefit_system=system, situation=SITUATION)
    with recorded_run.record_dependencies() as recorder:
        recorded_run.calculate("current_law_tax", PERIOD)

    assert recorder.record().flagged_keys() == frozenset()


def test_recorder_keeps_no_system_after_the_block():
    simulation = simulation_with({"current_law_tax": current_law_tax}, RATE_REFORM)
    with simulation.record_dependencies() as recorder:
        simulation.calculate("current_law_tax", PERIOD)
    system_reference = weakref.ref(simulation.tax_benefit_system)

    del simulation
    gc.collect()

    assert system_reference() is None
    assert key("current_law_tax") in recorder.record().keys


def test_reform_matching_flags_current_law_reads_of_a_run_with_a_reform():
    """Its current law isn't the system it ran under, which the record stands for."""
    recorded_run = simulation_with({"current_law_tax": current_law_tax}, RATE_REFORM)
    with recorded_run.record_dependencies() as recorder:
        recorded_values = recorded_run.calculate("current_law_tax", PERIOD)
    second_reform = reform_run_of(recorded_run, {**RATE_REFORM, **AGE_REFORM})
    second_reform.baseline = recorded_run

    classification = classify_keys(recorder.record(), second_reform)

    assert classification.refusal is None
    assert key("current_law_tax") in classification.flagged
    assert not np.array_equal(
        second_reform.calculate("current_law_tax", PERIOD), recorded_values
    )


def test_reform_matching_flags_current_law_reads_recorded_on_a_changed_branch():
    current_law_run = simulation_with({"current_law_tax": current_law_tax})
    branch = branch_with_cloned_system(current_law_run)
    with branch.record_dependencies() as recorder:
        branch.calculate("current_law_tax", PERIOD)

    classification = classify_keys(
        recorder.record(), reform_run_of(current_law_run, AGE_REFORM)
    )

    assert key("current_law_tax", "changed") in classification.flagged


def raises_salary_on_a_branch(person, period, parameters):
    rate = parameters.current_law(period).taxes.income_tax_rate
    branch = person.simulation.get_branch("target")
    branch.set_input("salary", period, person("salary", period) * (1 + rate))
    return person.empty_array()


def raises_salary_on_a_branch_and_stops(person, period, parameters):
    raises_salary_on_a_branch(person, period, parameters)
    msg = "Stopped."
    raise ValueError(msg)


def doubles_the_rate_on_a_branch(person, period, parameters):
    rate = parameters.current_law(period).taxes.income_tax_rate
    branch = person.simulation.get_branch("target", clone_system=True)
    set_income_tax_rate(branch.tax_benefit_system, float(rate) * 2)
    return person.empty_array()


def makes_a_branch_and_doubles_its_rate(person, period, parameters):
    branch = person.simulation.get_branch("target", clone_system=True)
    rate = parameters.current_law(period).taxes.income_tax_rate
    set_income_tax_rate(branch.tax_benefit_system, float(rate) * 2)
    return person.empty_array()


def makes_a_branch_doubles_its_rate_and_stops(person, period, parameters):
    makes_a_branch_and_doubles_its_rate(person, period, parameters)
    msg = "Stopped."
    raise ValueError(msg)


@pytest.mark.parametrize(
    "formula",
    [
        raises_salary_on_a_branch,
        raises_salary_on_a_branch_and_stops,
        doubles_the_rate_on_a_branch,
        makes_a_branch_and_doubles_its_rate,
        makes_a_branch_doubles_its_rate_and_stops,
    ],
)
def test_reform_matching_flags_what_a_flagged_read_was_used_for(formula):
    """The formula's own value is 0 in both runs; what it left on the branch isn't."""

    def tax_on_target(simulation):
        branch = branch_with_cloned_system(simulation)
        with contextlib.suppress(ValueError):
            branch.calculate("prepares", PERIOD)
        return branch.calculate("reads_the_target", PERIOD)

    def reads_the_target(person, period, parameters):
        return person.simulation.get_branch("target").calculate("income_tax", period)

    current_law_run = simulation_with(
        {"prepares": formula, "reads_the_target": reads_the_target}
    )
    with current_law_run.record_dependencies() as recorder:
        recorded_values = tax_on_target(current_law_run)
    reform_run = reform_run_of(current_law_run, AGE_REFORM)

    classification = classify_keys(recorder.record(), reform_run)

    reader = key("reads_the_target", "changed")
    on_target = {
        flagged for flagged in classification.flagged if "target" in flagged.branch_path
    }
    assert on_target
    assert classification.conditional[reader] & on_target
    assert not np.array_equal(tax_on_target(reform_run), recorded_values)


def reads_the_age_then_makes_a_branch(person, period, parameters):
    age = parameters.current_law(period).general.age_of_majority
    return age, person.simulation.get_branch("target", clone_system=True)


def makes_a_branch_then_reads_the_age(person, period, parameters):
    branch = person.simulation.get_branch("target", clone_system=True)
    return parameters.current_law(period).general.age_of_majority, branch


@pytest.mark.parametrize(
    "age_and_branch",
    [reads_the_age_then_makes_a_branch, makes_a_branch_then_reads_the_age],
)
def test_reform_matching_follows_current_law_reads_into_a_system_built_from_them(
    age_and_branch,
):
    """A reform run without a comparison reads its own values as current law's."""

    def sets_the_rate_and_stops(person, period, parameters):
        age, branch = age_and_branch(person, period, parameters)
        set_income_tax_rate(branch.tax_benefit_system, float(age) / 100)
        msg = "Stopped."
        raise ValueError(msg)

    def reads_the_target(person, period, parameters):
        return person.simulation.get_branch("target").calculate("income_tax", period)

    current_law_run = simulation_with(
        {
            "sets_the_rate_and_stops": sets_the_rate_and_stops,
            "reads_the_target": reads_the_target,
        }
    )
    with current_law_run.record_dependencies() as recorder:
        with contextlib.suppress(ValueError):
            current_law_run.calculate("sets_the_rate_and_stops", PERIOD)
        current_law_run.calculate("reads_the_target", PERIOD)
    record = recorder.record()
    change = record.system_changes["default", "target"]
    assert change.current_law_parameter_paths == ("general.age_of_majority",)
    system = current_law_run.default_tax_benefit_system_instance.clone()
    system.parameters.general.age_of_majority.update(start="2015-01-01", value=21)
    reform_run = type(current_law_run)(tax_benefit_system=system, situation=SITUATION)

    classification = classify_keys(record, reform_run)

    assert key("reads_the_target") in classification.recomputed


def test_a_branch_change_does_not_repeat_the_later_reads_of_a_recorded_formula():
    """They are in the formula's own record, which is filed with the change."""

    def makes_a_branch_then_reads(person, period, parameters):
        branch = person.simulation.get_branch("target", clone_system=True)
        rate = parameters(period).taxes.income_tax_rate
        set_income_tax_rate(branch.tax_benefit_system, float(rate) * 2)
        return branch.calculate("income_tax", period)

    simulation = simulation_with({"makes_a_branch": makes_a_branch_then_reads})
    with simulation.record_dependencies() as recorder:
        simulation.calculate("makes_a_branch", PERIOD)
    record = recorder.record()

    change = record.system_changes["default", "target"]
    assert change.changed_by == (key("makes_a_branch"),)
    assert INCOME_TAX_RATE in record.keys[key("makes_a_branch")].parameter_paths
    assert change.parameter_paths == ()
    assert change.current_law_calls == ()


def test_no_value_is_conditional_on_a_flagged_key_with_two_values():
    """Comparing the key's value in the two runs would compare only the last one."""

    def on_a_changed_branch(person, period, parameters):
        with person.simulation.temporary_branch("trial", clone_system=True) as branch:
            set_income_tax_rate(branch.tax_benefit_system, REFORM_RATE)
            return branch.calculate("current_law_tax", period)

    def on_an_unchanged_branch(person, period, parameters):
        with person.simulation.temporary_branch("trial", clone_system=True) as branch:
            return branch.calculate("current_law_tax", period)

    formulas = {
        "current_law_tax": current_law_tax,
        "on_a_changed_branch": on_a_changed_branch,
        "on_an_unchanged_branch": on_an_unchanged_branch,
    }
    current_law_run = simulation_with(formulas)
    with current_law_run.record_dependencies() as recorder:
        current_law_run.calculate("on_a_changed_branch", PERIOD)
        current_law_run.calculate("on_an_unchanged_branch", PERIOD)

    classification = classify_keys(
        recorder.record(), reform_run_of(current_law_run, AGE_REFORM)
    )

    assert key("current_law_tax", "trial") in classification.flagged
    readers = {key("on_a_changed_branch"), key("on_an_unchanged_branch")}
    assert not readers & classification.reusable
    assert not readers & classification.conditional.keys()


def test_no_value_is_conditional_on_a_flagged_key_stored_twice_with_one_value():
    """In the reform run the two values can differ, and only the last is kept."""

    def sets_salary_twice(person, period, parameters):
        rate = parameters.current_law(period).taxes.income_tax_rate
        target = person.simulation.get_branch("target")
        salary = person("salary", period)
        target.set_input(
            "salary", period, salary * (1 if rate > CURRENT_LAW_RATE else 2)
        )
        first_salary = person("reads_the_target", period)
        target.set_input("salary", period, salary * 1)
        return first_salary * 0

    def reads_the_target(person, period, parameters):
        return person.simulation.get_branch("target").calculate("salary", period)

    def values(simulation):
        branch = branch_with_cloned_system(simulation)
        branch.calculate("sets_salary_twice", PERIOD)
        return branch.calculate("reads_the_target", PERIOD)

    current_law_run = simulation_with(
        {"sets_salary_twice": sets_salary_twice, "reads_the_target": reads_the_target}
    )
    with current_law_run.record_dependencies() as recorder:
        recorded_values = values(current_law_run)
    reform_run = reform_run_of(current_law_run, AGE_REFORM)

    classification = classify_keys(recorder.record(), reform_run)

    reader = key("reads_the_target", "changed")
    assert key("salary", "changed", "target") in classification.flagged
    assert reader not in classification.reusable
    assert reader not in classification.conditional
    assert not np.array_equal(values(reform_run), recorded_values)


def test_no_value_is_conditional_on_a_flagged_key_that_is_never_stored():
    """There is no value of the key to compare."""

    def doubled(person, period, parameters):
        return person("current_law_tax", period) * 2

    current_law_run = simulation_with(
        {"current_law_tax": current_law_tax, "doubled": doubled}
    )
    current_law_run.opt_out_cache = True
    current_law_run.tax_benefit_system.cache_blacklist = {"current_law_tax"}
    branch = branch_with_cloned_system(current_law_run)
    with current_law_run.record_dependencies() as recorder:
        branch.calculate("doubled", PERIOD)
    record = recorder.record()

    classification = classify_keys(record, reform_run_of(current_law_run, AGE_REFORM))

    flagged_key = key("current_law_tax", "changed")
    assert flagged_key in classification.flagged
    assert not record.keys[flagged_key].stored
    assert key("doubled", "changed") not in classification.reusable
    assert key("doubled", "changed") not in classification.conditional


def test_reform_matching_recomputes_current_law_reads_without_a_comparison():
    """Current law, in such a run, is the run's own system."""
    current_law_run = simulation_with({"current_law_tax": current_law_tax})
    with current_law_run.record_dependencies() as recorder:
        current_law_run.calculate("current_law_tax", PERIOD)
    reform_system = current_law_run.default_tax_benefit_system_instance.clone()
    set_income_tax_rate(reform_system, REFORM_RATE)
    reform_run = type(current_law_run)(
        tax_benefit_system=reform_system, situation=SITUATION
    )

    classification = classify_keys(recorder.record(), reform_run)

    assert classification.refusal is None
    assert key("current_law_tax") in classification.recomputed


# ----- Index parameters, whose values current law takes from the run ----- #

PRICE_INDEX = "economy.price_index"
EARNINGS_INDEX = "economy.earnings_index"
DOUBLED_INDEX = "economy.doubled_index"
INDEXED_AMOUNT = "benefits.indexed_amount"
PRICE_INDEX_IN_THE_REFORM = 220
INDEX_AND_RATE_REFORM = {
    PRICE_INDEX: {"2022-01-01.2022-12-31": PRICE_INDEX_IN_THE_REFORM},
    **RATE_REFORM,
}


def double_the_price_index(inputs: CalculationInputs) -> dict[str, float]:
    return {entry.date: entry.value * 2 for entry in inputs.input_values(PRICE_INDEX)}


class SystemWithIndex(CountryTaxBenefitSystem):
    """The country template with a marked price index and what follows it.

    An amount grows with the index, and another index is calculated from it. The
    earnings index isn't marked.
    """

    def load_parameters(self, path_to_yaml_dir):
        super().load_parameters(path_to_yaml_dir)
        assert self.parameters is not None
        economy = ParameterNode("economy", data={})
        self.parameters.add_child("economy", economy)
        price_index = {
            "values": {"2020-01-01": 100, "2021-01-01": 110, "2022-01-01": 121},
            "metadata": {"index_parameter": True},
        }
        earnings_index = {"values": {"2020-01-01": 100, "2021-01-01": 104}}
        calculation = {
            "function": f"{__name__}:{double_the_price_index.__name__}",
            "inputs": [PRICE_INDEX],
        }
        doubled_index = {
            "values": {"2020-01-01": None},
            "metadata": {"calculated": calculation},
        }
        for path, data in {
            PRICE_INDEX: price_index,
            EARNINGS_INDEX: earnings_index,
            DOUBLED_INDEX: doubled_index,
        }.items():
            economy.add_child(
                path.removeprefix("economy."), Parameter(path, data, file_path=__file__)
            )
        benefits: Any = self.parameters.children["benefits"]
        benefits.add_child(
            "indexed_amount",
            Parameter(
                INDEXED_AMOUNT,
                {
                    "values": {"2020-01-01": 1000},
                    "metadata": {"uprating": PRICE_INDEX},
                },
            ),
        )


def index_simulation_class(formulas=None) -> Any:
    """Return a simulation class whose current law is the template with an index."""

    class SystemWithFormulas(SystemWithIndex):
        def __init__(self, reform=None):
            super().__init__(reform=reform)
            for name, formula in (formulas or {}).items():
                self.add_variable(person_variable(name, formula))

    class IndexSimulation(Simulation):
        default_tax_benefit_system = SystemWithFormulas
        default_tax_benefit_system_instance = SystemWithFormulas()

    return IndexSimulation


@pytest.fixture
def current_law_systems_built(monkeypatch):
    """Return the systems whose parameters core calculated again, in order."""
    built = []

    def apply_and_note(system, reform):
        built.append(system)
        return apply_parameter_changes(system, reform)

    monkeypatch.setattr(
        _simulation_current_law, "apply_parameter_changes", apply_and_note
    )
    return built


def index_values(parameters):
    """Return the price index, what follows it, and the income tax rate."""
    return (
        parameters.economy.price_index,
        parameters.economy.doubled_index,
        parameters.benefits.indexed_amount,
        parameters.taxes.income_tax_rate,
    )


def values_with_index(price_index, rate=CURRENT_LAW_RATE):
    """Return what ``index_values`` gives where the price index has this value."""
    return (
        price_index,
        pytest.approx(price_index * 2),
        pytest.approx(1000 * price_index / 100),
        rate,
    )


def test_current_law_side_reads_run_index_values(current_law_systems_built):
    read = {}

    def reads_current_law(person, period, parameters):
        read["formula"] = index_values(parameters.current_law(period))
        return person("salary", period)

    simulation_class = index_simulation_class({"reads_current_law": reads_current_law})
    simulation = simulation_class(
        situation=SITUATION, reform=Reform.from_dict(INDEX_AND_RATE_REFORM)
    )
    branch = simulation.get_branch("before the copy")
    current_law_system = simulation.current_law_system
    simulation.calculate("reads_current_law", PERIOD)

    # The run's index, what follows it, and current law's rate.
    expected = values_with_index(PRICE_INDEX_IN_THE_REFORM)
    assert index_values(current_law_system.parameters(PERIOD)) == expected
    assert read["formula"] == expected
    # Every way to read current law gives this one system, built once.
    current_law_simulation = simulation.current_law_simulation()
    assert current_law_simulation.tax_benefit_system is current_law_system
    assert simulation.branches["baseline"] is current_law_simulation
    assert branch.current_law_system is current_law_system
    assert simulation.current_law_system is current_law_system
    assert current_law_systems_built == [current_law_system]
    # The system every simulation of the package shares is left as it was.
    shared_system = simulation_class.default_tax_benefit_system_instance
    assert index_values(shared_system.parameters(PERIOD)) == values_with_index(121)
    assert simulation_class(situation=SITUATION).current_law_system is shared_system


def test_current_law_side_reads_the_run_s_index_on_the_dates_it_changes_it():
    """As a policyengine-uk reform does, with the dates of a tax year."""
    simulation = index_simulation_class()(
        situation=SITUATION,
        reform=Reform.from_dict({PRICE_INDEX: {"2021-04-06.2022-04-05": 220}}),
    )

    values = {
        date: index_values(simulation.current_law_system.parameters(date))[:2]
        for date in ("2021-04-05", "2021-04-06", "2022-04-05", "2022-04-06")
    }

    assert values == {
        "2021-04-05": (110, 220),
        "2021-04-06": (220, 440),
        "2022-04-05": (220, 440),
        "2022-04-06": (121, 242),
    }


def test_current_law_side_reads_the_values_that_the_run_s_index_grows_to():
    """The run's index follows earnings, which current law doesn't take."""
    follows_earnings = {"index": {"parameter": EARNINGS_INDEX}}
    simulation = index_simulation_class()(
        situation=SITUATION,
        reform=Reform.from_dict(
            {
                EARNINGS_INDEX: {"2022-01-01": 208},
                PRICE_INDEX: {
                    "2021-01-01": {"value": 150, "indexing": follows_earnings}
                },
            }
        ),
    )
    current_law = simulation.current_law_system.parameters(PERIOD)

    assert simulation.tax_benefit_system.parameters(PERIOD).economy.price_index == 300
    assert index_values(current_law) == values_with_index(300)
    assert current_law.economy.earnings_index == 104


def test_current_law_side_reads_the_index_of_a_system_that_names_its_tree():
    """As a policyengine-us simulation given both a system and a reform does."""
    simulation_class = index_simulation_class()
    system = keep_tree_elsewhere(simulation_class.default_tax_benefit_system())

    simulation = simulation_class(
        tax_benefit_system=system,
        reform=Reform.from_dict(INDEX_AND_RATE_REFORM),
        situation=SITUATION,
    )

    assert index_values(
        simulation.current_law_system.parameters(PERIOD)
    ) == values_with_index(PRICE_INDEX_IN_THE_REFORM)


def test_clones_do_not_build_the_run_s_current_law_system_again(
    current_law_systems_built,
):
    simulation = index_simulation_class()(
        situation=SITUATION, reform=Reform.from_dict(INDEX_AND_RATE_REFORM)
    )
    current_law_system = simulation.current_law_system

    assert simulation.clone().current_law_system is current_law_system
    simulation.current_law_simulation()
    assert index_values(
        simulation.clone().current_law_system.parameters(PERIOD)
    ) == values_with_index(PRICE_INDEX_IN_THE_REFORM)
    assert current_law_systems_built == [current_law_system]


def test_current_law_system_follows_a_reform_applied_after_it_was_built():
    simulation = index_simulation_class()(
        situation=SITUATION, reform=Reform.from_dict(RATE_REFORM)
    )
    before = index_values(simulation.current_law_system.parameters(PERIOD))

    simulation.apply_reform(Reform.from_dict(INDEX_AND_RATE_REFORM))

    after = index_values(simulation.current_law_system.parameters(PERIOD))
    assert before == values_with_index(121)
    assert after == values_with_index(PRICE_INDEX_IN_THE_REFORM)


def test_current_law_system_is_shared_without_index_change(current_law_systems_built):
    simulation_class = index_simulation_class()
    simulation = simulation_class(
        situation=SITUATION, reform=Reform.from_dict(RATE_REFORM)
    )
    shared_system = simulation_class.default_tax_benefit_system_instance

    assert simulation.current_law_system is shared_system
    assert simulation.current_law_simulation().tax_benefit_system is shared_system
    assert current_law_systems_built == []


def test_simulation_assigned_to_baseline_keeps_its_system(current_law_systems_built):
    simulation_class = index_simulation_class()
    simulation = simulation_class(
        situation=SITUATION, reform=Reform.from_dict(INDEX_AND_RATE_REFORM)
    )
    simulation.baseline = simulation_class(situation=SITUATION)

    current_law = simulation.current_law_system.parameters(PERIOD)
    assert index_values(current_law) == values_with_index(121)
    assert current_law_systems_built == []


def test_reform_matching_refuses_index_parameter_changes(current_law_systems_built):
    simulation_class = index_simulation_class({"current_law_tax": current_law_tax})
    current_law_run = simulation_class(situation=SITUATION)
    with current_law_run.record_dependencies() as recorder:
        current_law_run.calculate("current_law_tax", PERIOD)
    reform_run = simulation_class(
        situation=SITUATION, reform=Reform.from_dict(INDEX_AND_RATE_REFORM)
    )

    classification = classify_keys(recorder.record(), reform_run)

    assert classification.refusal is not None
    assert PRICE_INDEX in classification.refusal
    assert INCOME_TAX_RATE not in classification.refusal
    assert not classification.reusable
    assert current_law_systems_built == []
