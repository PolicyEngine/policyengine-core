"""Counters for caches and formulas, kept while ``count_calculations`` runs.

``Simulation.count_calculations`` counts, for a simulation and its branches
(its current-law copy among them), the calculations and formula runs per
variable, period and branch with their times, and the hits and misses of the
caches a calculation reads. It keeps no arrays. Peak memory per formula is
counted only when asked for.
"""

import copy
import json
import pickle
import threading
import time
import tracemalloc

import numpy as np
import pytest

import policyengine_core.simulations.simulation as simulation_module
from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.country_template import Simulation as TemplateSimulation
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable

ONE_PERSON = {
    "persons": {"bill": {"salary": {"2017-01": 3000.0}}},
    "households": {"household": {"parents": ["bill"]}},
}


def _person_variable(name, formula=None, definition_period=periods.MONTH):
    attributes = {
        "value_type": float,
        "entity": entities.Person,
        "definition_period": definition_period,
        "label": name,
    }
    if formula is not None:
        attributes["formula"] = formula
    return type(name, (Variable,), attributes)


def _system_with(*variables):
    system = CountryTaxBenefitSystem()
    system.add_variables(*variables)
    return system


def _one_person_simulation(tax_benefit_system):
    return SimulationBuilder().build_from_entities(tax_benefit_system, ONE_PERSON)


def _formula_record(counts, variable, period, branch="default", parent_branches=None):
    """Return the one formula record for a variable, period and branch.

    ``parent_branches`` also picks the branches it was made from, outermost
    first. The test fails unless exactly one record matches.
    """
    matching = [
        record
        for record in counts.to_dict()["formulas"]
        if record["variable"] == variable
        and record["period"] == period
        and record["branch"] == branch
        and (
            parent_branches is None
            or record.get("parent_branches") == list(parent_branches)
        )
    ]
    assert len(matching) == 1, counts.to_dict()["formulas"]
    return matching[0]


def _cache_figures(counts, cache, branch="default"):
    """(hits, misses) of one cache for one branch; (0, 0) if never read."""
    matching = [
        record
        for record in counts.to_dict()["caches"]
        if record["cache"] == cache and record["branch"] == branch
    ]
    assert len(matching) <= 1, matching
    if not matching:
        return (0, 0)
    return (matching[0]["hits"], matching[0]["misses"])


def test_counts_calculations_and_formula_runs_per_variable_period_and_branch():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations() as counts:
        simulation.calculate("income_tax", "2017-01")
        simulation.calculate("income_tax", "2017-01")

    income_tax = _formula_record(counts, "income_tax", "2017-01")
    # The second request is answered by the cache of computed values.
    assert income_tax["calculations"] == 1
    assert income_tax["formula_runs"] == 1
    assert income_tax["formula_seconds"] > 0
    assert income_tax["calculation_seconds"] >= income_tax["formula_seconds"]
    # An input is calculated (read from storage) but runs no formula.
    salary = _formula_record(counts, "salary", "2017-01")
    assert salary["calculations"] == 1
    assert salary["formula_runs"] == 0
    assert salary["formula_seconds"] == 0


def test_counts_hits_and_misses_of_the_three_calculation_caches():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations() as counts:
        simulation.calculate("income_tax", "2017-01")
        simulation.calculate("income_tax", "2017-01")

    # income_tax misses, then hits; salary, read by its formula, misses
    # (storage answers it, which does not fill the cache of computed values).
    assert _cache_figures(counts, "computed_values") == (1, 2)
    # income_tax is not stored yet; salary is.
    assert _cache_figures(counts, "stored_values") == (1, 1)
    # The outermost calculation looks in its retry cache; salary is found in
    # storage first.
    assert _cache_figures(counts, "retry_results") == (0, 1)


def test_formula_seconds_exclude_the_calculations_a_formula_runs():
    def inner(person, period):
        time.sleep(0.1)
        return person("salary", period)

    def outer(person, period):
        time.sleep(0.01)
        return person("cc_inner", period) + 1

    simulation = _one_person_simulation(
        _system_with(
            _person_variable("cc_inner", inner), _person_variable("cc_outer", outer)
        )
    )
    with simulation.count_calculations() as counts:
        simulation.calculate("cc_outer", "2017-01")

    inner_record = _formula_record(counts, "cc_inner", "2017-01")
    outer_record = _formula_record(counts, "cc_outer", "2017-01")
    assert inner_record["formula_seconds"] >= 0.1
    assert 0.01 <= outer_record["formula_seconds"] < 0.1
    assert outer_record["calculation_seconds"] >= 0.11
    assert (
        outer_record["calculation_seconds"]
        >= outer_record["formula_seconds"] + inner_record["formula_seconds"]
    )


def test_counts_branches_made_before_and_during_the_block_under_their_names():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    earlier_branch = simulation.get_branch("earlier")
    with simulation.count_calculations() as counts:
        earlier_branch.calculate("income_tax", "2017-01")
        simulation.get_branch("later").calculate("income_tax", "2017-01")
        simulation.calculate("income_tax", "2017-01")

    for branch in ("earlier", "later", "default"):
        record = _formula_record(counts, "income_tax", "2017-01", branch)
        assert record["calculations"] == 1
        assert record["formula_runs"] == 1
        assert _cache_figures(counts, "computed_values", branch) == (0, 2)


def test_counts_the_current_law_copy_built_before_or_during_the_block():
    reform = {"taxes.income_tax_rate": {"2017-01-01": 0.42}}
    copy_built_before = TemplateSimulation(situation=ONE_PERSON, reform=reform)
    copy_built_during = TemplateSimulation(situation=ONE_PERSON, reform=reform)
    current_law_before = copy_built_before.current_law_simulation()

    with copy_built_before.count_calculations() as counts_before:
        current_law_before.calculate("income_tax", "2017-01")
    with copy_built_during.count_calculations() as counts_during:
        current_law_during = copy_built_during.current_law_simulation()
        current_law_during.calculate("income_tax", "2017-01")

    for counts, current_law in (
        (counts_before, current_law_before),
        (counts_during, current_law_during),
    ):
        assert current_law.branch_name == "baseline"
        record = _formula_record(counts, "income_tax", "2017-01", "baseline")
        assert record["formula_runs"] == 1


def test_counts_the_parameter_caches_for_the_calculation_that_reads_them():
    def reads_the_system_twice(person, period):
        system = person.simulation.tax_benefit_system
        system.get_parameters_at_instant(period.start)
        system.get_parameters_at_instant(period.start)
        return person("salary", period)

    simulation = _one_person_simulation(
        _system_with(_person_variable("cc_system_reader", reads_the_system_twice))
    )
    with simulation.count_calculations() as counts:
        simulation.calculate("income_tax", "2017-01")
        simulation.calculate("income_tax", "2017-02")
        simulation.calculate("cc_system_reader", "2017-03")

    # Each income_tax month: the check for abolished variables misses the
    # top node's values at that date; salary's check and the formula hit
    # them; the formula's ``.taxes`` misses that node's own values at the
    # date. cc_system_reader: its check misses and its salary's check hits. The
    # system gives the top node's values, so each of its two lookups is a hit
    # of both.
    assert _cache_figures(counts, "parameter_node_at_date") == (7, 5)
    assert _cache_figures(counts, "system_parameters_at_date") == (2, 0)


def test_period_parsing_caches_report_their_hits_and_misses_during_the_block():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations() as counts:
        for _ in range(3):
            periods.period("2011-07")

    hits, misses = _cache_figures(counts, "period_from_string", branch=None)
    assert hits + misses == 3
    assert hits >= 2
    names = {record["cache"] for record in counts.to_dict()["caches"]}
    assert {"instant_from_string", "parse_simple_period"} <= names


def test_retry_cache_figures_match_what_the_calculation_frames_returned(monkeypatch):
    def source_read(person, period):
        return person.simulation.get_branch("worker").calculate("sf_source", period)

    def credit_formula(index):
        def formula(person, period):
            return source_read(person, period) + sum(
                person(f"sf_credit_{previous}", period) for previous in range(index)
            )

        return formula

    def outer(person, period):
        worker = person.simulation.get_branch("worker")
        previous = worker.calculate("sf_source", period)
        if np.any(previous == 1):
            worker.set_input("sf_source", period, np.array([3.0]))
        return person("sf_credit_2", period)

    system = _system_with(
        _person_variable("sf_source", definition_period=periods.YEAR),
        *[
            _person_variable(f"sf_credit_{index}", credit_formula(index), periods.YEAR)
            for index in range(3)
        ],
        _person_variable("sf_outer", outer, periods.YEAR),
    )
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("sf_source", "2020", np.array([1.0]))

    returned = {"hits": 0, "misses": 0}
    original_recall = simulation_module._Frame.recall

    def recall_and_note(frame, variable, period):
        found = original_recall(frame, variable, period)
        returned["hits" if found is not None else "misses"] += 1
        return found

    monkeypatch.setattr(simulation_module._Frame, "recall", recall_and_note)
    with simulation.count_calculations() as counts:
        np.testing.assert_array_equal(simulation.calculate("sf_outer", "2020"), [12.0])

    assert returned["hits"] > 0
    assert _cache_figures(counts, "retry_results") == (
        returned["hits"],
        returned["misses"],
    )


def test_peak_memory_is_counted_per_formula_only_when_asked_for():
    def allocates_16_megabytes(person, period):
        temporary = np.ones(2_000_000)
        return person("salary", period) + temporary.sum() * 0

    def allocates_32_megabytes_then_calls(person, period):
        temporary = np.ones(4_000_000)
        total = temporary.sum()
        del temporary
        return person("cc_small_peak", period) + total * 0

    system = _system_with(
        _person_variable("cc_small_peak", allocates_16_megabytes),
        _person_variable("cc_large_peak", allocates_32_megabytes_then_calls),
    )
    was_tracing = tracemalloc.is_tracing()

    counted = _one_person_simulation(system)
    with counted.count_calculations(peak_memory=True) as counts:
        counted.calculate("cc_large_peak", "2017-01")
    assert tracemalloc.is_tracing() == was_tracing
    # The calling formula's peak came before the formula it called, which
    # measures its own peak from its start.
    assert _formula_record(counts, "cc_small_peak", "2017-01")["peak_bytes"] >= 16e6
    assert _formula_record(counts, "cc_large_peak", "2017-01")["peak_bytes"] >= 32e6

    uncounted = _one_person_simulation(system)
    with uncounted.count_calculations() as counts:
        uncounted.calculate("cc_large_peak", "2017-01")
    assert "peak_bytes" not in _formula_record(counts, "cc_large_peak", "2017-01")


def test_nothing_is_counted_after_the_block_ends():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations() as counts:
        simulation.calculate("income_tax", "2017-01")
        branch_made_inside = simulation.get_branch("inside")
    recorded = counts.to_dict()
    assert _formula_record(counts, "income_tax", "2017-01")["formula_runs"] == 1

    simulation.calculate("income_tax", "2017-02")
    branch_made_inside.calculate("income_tax", "2017-01")
    simulation.tax_benefit_system.parameters("2019-03")
    assert counts.to_dict() == recorded


def test_a_clone_or_a_restored_copy_does_not_count():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations() as counts:
        simulation.calculate("income_tax", "2017-01")
        simulation.clone().calculate("income_tax", "2017-02")
        pickle.loads(pickle.dumps(simulation)).calculate("income_tax", "2017-03")  # noqa: S301  # reads a pickle this test wrote itself
        copy.deepcopy(simulation).calculate("income_tax", "2017-04")

    assert _formula_record(counts, "income_tax", "2017-01")["formula_runs"] == 1
    counted_periods = {
        record["period"]
        for record in counts.to_dict()["formulas"]
        if record["variable"] == "income_tax"
    }
    assert counted_periods == {"2017-01"}


def test_a_second_block_on_a_counted_simulation_or_its_branch_is_refused():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    branch = simulation.get_branch("branch")
    with simulation.count_calculations() as counts:
        with (
            pytest.raises(RuntimeError, match="already"),
            simulation.count_calculations(),
        ):
            pass
        with (
            pytest.raises(RuntimeError, match="already"),
            branch.count_calculations(),
        ):
            pass
        # The refused blocks left counting on.
        simulation.calculate("income_tax", "2017-01")
        branch.calculate("income_tax", "2017-01")

    assert _formula_record(counts, "income_tax", "2017-01")["formula_runs"] == 1
    assert (
        _formula_record(counts, "income_tax", "2017-01", "branch")["formula_runs"] == 1
    )
    # Once the block has ended, counting can start again.
    with simulation.count_calculations() as later_counts:
        simulation.calculate("income_tax", "2017-02")
    assert _formula_record(later_counts, "income_tax", "2017-02")["formula_runs"] == 1


def test_a_formula_that_raises_leaves_no_calculation_open():
    def raises(person, period):
        msg = "cc_raises"
        raise ValueError(msg)

    simulation = _one_person_simulation(
        _system_with(_person_variable("cc_raises", raises))
    )
    branch = simulation.get_branch("raising")
    with simulation.count_calculations() as counts:
        with pytest.raises(ValueError, match="cc_raises"):
            branch.calculate("cc_raises", "2017-01")
        # Not part of a calculation, so not counted. Had the failed
        # calculation stayed open, this read would count for its branch.
        simulation.tax_benefit_system.parameters("2019-03")

    record = _formula_record(counts, "cc_raises", "2017-01", "raising")
    assert record["calculations"] == 1
    assert record["formula_runs"] == 1
    lookups = sum(
        entry["hits"] + entry["misses"]
        for entry in counts.to_dict()["caches"]
        if entry["cache"] == "parameter_node_at_date"
    )
    # Only the failed calculation's check for abolished variables.
    assert lookups == 1


def test_the_report_is_plain_data_with_one_field_per_fact():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations(peak_memory=True) as counts:
        simulation.calculate("income_tax", "2017-01")

    report = counts.to_dict()
    assert json.loads(json.dumps(report)) == report
    assert set(report) == {"formulas", "caches"}
    assert set(_formula_record(counts, "income_tax", "2017-01")) == {
        "variable",
        "period",
        "branch",
        "parent_branches",
        "calculations",
        "calculation_seconds",
        "formula_runs",
        "formula_seconds",
        "peak_bytes",
    }
    assert report["caches"]
    for entry in report["caches"]:
        assert set(entry) == {"cache", "branch", "parent_branches", "hits", "misses"}


def test_branches_with_the_same_name_in_different_simulations_are_kept_apart():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    first = simulation.get_branch("first")
    second = simulation.get_branch("second")
    with simulation.count_calculations() as counts:
        # Two different branches named "raised", made from different
        # branches (as a reform simulation and its current-law copy each make
        # a branch of the same name).
        first.get_branch("raised").calculate("income_tax", "2017-01")
        second.get_branch("raised").calculate("income_tax", "2017-01")

    for parent in ("first", "second"):
        record = _formula_record(
            counts, "income_tax", "2017-01", "raised", ["default", parent]
        )
        assert record["calculations"] == 1
        assert record["formula_runs"] == 1
    computed_values = [
        (entry["parent_branches"], entry["misses"])
        for entry in counts.to_dict()["caches"]
        if entry["cache"] == "computed_values" and entry["branch"] == "raised"
    ]
    assert sorted(computed_values) == [
        (["default", "first"], 2),
        (["default", "second"], 2),
    ]


def test_a_calculation_still_running_when_the_block_ends_is_not_counted():
    started = threading.Event()
    release = threading.Event()

    def waits(person, period):
        started.set()
        assert release.wait(10)
        return person("salary", period)

    simulation = _one_person_simulation(
        _system_with(_person_variable("cc_waits", waits))
    )
    errors = []

    def calculate_in_thread():
        try:
            simulation.calculate("cc_waits", "2017-01")
        except BaseException as error:  # noqa: BLE001  # reported below  # pragma: no cover
            errors.append(error)

    worker = threading.Thread(target=calculate_in_thread)
    with simulation.count_calculations() as counts:
        worker.start()
        assert started.wait(10)
    at_end_of_block = counts.to_dict()
    release.set()
    worker.join(10)

    assert not worker.is_alive()
    assert errors == []
    assert counts.to_dict() == at_end_of_block


def test_a_failing_counter_leaves_the_calculation_cleaned_up(monkeypatch):
    from policyengine_core import _calculation_counts
    from policyengine_core._calculation_counts import CalculationCounts

    def fails(*arguments):
        msg = "counter failed"
        raise RuntimeError(msg)

    # The failing end calls leave their entries in this thread's list of
    # counted calculations in progress; a list of its own keeps them out of
    # later tests.
    monkeypatch.setattr(_calculation_counts, "_in_progress", threading.local())
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    monkeypatch.setattr(CalculationCounts, "_end_calculation", fails)
    with (
        simulation.count_calculations(),
        pytest.raises(RuntimeError, match="counter failed"),
    ):
        simulation.calculate("income_tax", "2017-01")
    # The calculation is no longer in flight, and its frame is closed.
    assert simulation._calculations_in_flight == 0
    assert simulation_module._calculation_frames.get() == ()

    monkeypatch.setattr(
        CalculationCounts,
        "_end_calculation",
        CalculationCounts.__dict__["_end_calculation"],
    )
    monkeypatch.setattr(CalculationCounts, "_end_formula", fails)
    with (
        simulation.count_calculations(),
        pytest.raises(RuntimeError, match="counter failed"),
    ):
        simulation.calculate("income_tax", "2017-02")
    # The formula no longer runs in the simulation.
    assert simulation_module._formula_simulation.get() is None
    assert simulation._calculations_in_flight == 0


def test_counting_changes_no_calculated_value():
    def reads_parameters(person, period, parameters):
        return person("salary", period) * parameters(period).taxes.income_tax_rate

    system = _system_with(_person_variable("cc_taxed_salary", reads_parameters))
    uncounted = _one_person_simulation(system)
    counted = _one_person_simulation(system)
    expected = {
        variable: uncounted.calculate(variable, "2017-01")
        for variable in ("income_tax", "cc_taxed_salary", "disposable_income")
    }
    with counted.count_calculations(peak_memory=True):
        for variable, values in expected.items():
            np.testing.assert_array_equal(
                counted.calculate(variable, "2017-01"), values
            )


def test_peak_memory_leaves_tracemalloc_running_when_it_was_already():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    tracing_before = tracemalloc.is_tracing()
    if not tracing_before:
        tracemalloc.start()
    try:
        with simulation.count_calculations(peak_memory=True) as counts:
            simulation.calculate("income_tax", "2017-01")
        assert tracemalloc.is_tracing()
        assert _formula_record(counts, "income_tax", "2017-01")["peak_bytes"] >= 0
    finally:
        if not tracing_before:
            tracemalloc.stop()


def test_a_report_copied_during_the_block_keeps_the_period_cache_figures():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations() as counts:
        for _ in range(3):
            periods.period("2011-08")
        copied = pickle.loads(pickle.dumps(counts))  # noqa: S301  # reads a pickle this test wrote itself
        periods.period("2011-08")

    hits, misses = _cache_figures(copied, "period_from_string", branch=None)
    assert hits + misses == 3
    hits, misses = _cache_figures(counts, "period_from_string", branch=None)
    assert hits + misses == 4


def test_branch_paths_of_the_current_law_copy_and_of_temporary_and_unkept_branches():
    reform = {"taxes.income_tax_rate": {"2017-01-01": 0.42}}
    reformed = TemplateSimulation(situation=ONE_PERSON, reform=reform)
    read_only = _one_person_simulation(CountryTaxBenefitSystem())
    read_only.make_read_only()
    with reformed.count_calculations() as counts:
        reformed.current_law_simulation().calculate("income_tax", "2017-01")
        with reformed.temporary_branch("raised") as raised:
            raised.calculate("income_tax", "2017-02")
    with read_only.count_calculations() as read_only_counts:
        # A read-only simulation does not keep the branch in ``branches``.
        read_only.get_branch("unkept").calculate("income_tax", "2017-01")

    assert _formula_record(counts, "income_tax", "2017-01", "baseline", ["default"])
    assert _formula_record(counts, "income_tax", "2017-02", "raised", ["default"])
    assert _formula_record(
        read_only_counts, "income_tax", "2017-01", "unkept", ["default"]
    )


def test_a_block_on_a_branch_gives_the_path_from_the_outermost_simulation():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    outer = simulation.get_branch("outer")
    with outer.count_calculations() as counts:
        outer.calculate("income_tax", "2017-01")
        outer.get_branch("inner").calculate("income_tax", "2017-01")
        # The simulation the branch was made from is not counted.
        simulation.calculate("income_tax", "2017-01")

    assert _formula_record(counts, "income_tax", "2017-01", "outer", ["default"])
    assert _formula_record(
        counts, "income_tax", "2017-01", "inner", ["default", "outer"]
    )
    branches = {record["branch"] for record in counts.to_dict()["formulas"]}
    assert branches == {"outer", "inner"}


def test_a_shallow_copy_of_the_report_keeps_the_figures_it_had():
    simulation = _one_person_simulation(CountryTaxBenefitSystem())
    with simulation.count_calculations() as counts:
        simulation.calculate("income_tax", "2017-01")
        copied = copy.copy(counts)
        simulation.calculate("income_tax", "2017-02")

    copied_periods = {
        record["period"]
        for record in copied.to_dict()["formulas"]
        if record["variable"] == "income_tax"
    }
    assert copied_periods == {"2017-01"}
    assert _cache_figures(copied, "computed_values") == (0, 2)
    assert _cache_figures(counts, "computed_values") == (0, 4)


def test_the_calculation_body_runs_on_an_object_that_is_not_a_simulation():
    # Country packages' test fixtures run Core's ``_calculate`` on stand-ins
    # that forward to a simulation but do not inherit from ``Simulation``,
    # so they lack its class attributes.
    simulation = _one_person_simulation(CountryTaxBenefitSystem())

    class StandIn:
        def __init__(self, wrapped):
            self.__dict__["wrapped"] = wrapped

        def __getattr__(self, name):
            if name == "_calculation_counts":
                raise AttributeError(name)
            return getattr(self.wrapped, name)

        _calculate = simulation_module.Simulation._calculate

    values = StandIn(simulation)._calculate("income_tax", periods.period("2017-01"))
    np.testing.assert_allclose(values, [450.0], rtol=1e-6)
