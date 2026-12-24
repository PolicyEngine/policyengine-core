"""Results that depend on values core's modules keep and change while it runs.

- ``_calculation_counts``: how many counting blocks are open, which the
  parameter caches of parameter nodes and of tax-benefit systems read before
  counting a lookup, and whether counting started ``tracemalloc``.
- ``parameter_node_at_instant``: the lock held while a child is first
  resolved, which a forked process replaces.
- ``tax_benefit_system``: reforms given as dictionaries, tuples or import
  paths.
"""

import os
import signal
import threading
import tracemalloc
from typing import Any

import pytest

from policyengine_core import _calculation_counts
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable

ONE_PERSON = {
    "persons": {"bill": {"salary": {"2017-01": 3000.0}}},
    "households": {"household": {"parents": ["bill"]}},
}


def _reads_the_system_twice(person, period):
    system = person.simulation.tax_benefit_system
    system.get_parameters_at_instant(period.start)
    system.get_parameters_at_instant(period.start)
    return person("salary", period)


def _simulation() -> Any:
    system_reader = type(
        "module_state_system_reader",
        (Variable,),
        {
            "value_type": float,
            "entity": entities.Person,
            "definition_period": MONTH,
            "label": "Reads the system's parameters twice",
            "formula": _reads_the_system_twice,
        },
    )
    system = CountryTaxBenefitSystem()
    system.add_variables(system_reader)
    return SimulationBuilder().build_from_entities(system, ONE_PERSON)


def _cache_figures(counts, cache):
    matching = [
        (record["hits"], record["misses"])
        for record in counts.to_dict()["caches"]
        if record["cache"] == cache and record["branch"] == "default"
    ]
    assert len(matching) == 1, counts.to_dict()["caches"]
    return matching[0]


def test_parameter_cache_lookups_are_counted_only_while_a_block_is_open(
    monkeypatch,
):
    lookups = []
    count_parameter_cache = _calculation_counts.count_parameter_cache

    def record_lookup(cache, *, hit):
        lookups.append(cache)
        count_parameter_cache(cache, hit=hit)

    monkeypatch.setattr(_calculation_counts, "count_parameter_cache", record_lookup)
    simulation = _simulation()

    simulation.calculate("income_tax", "2016-12")
    assert lookups == []

    with simulation.count_calculations() as counts:
        simulation.calculate("income_tax", "2017-01")
        simulation.calculate("income_tax", "2017-02")
        simulation.calculate("module_state_system_reader", "2017-03")

    assert lookups.count("parameter_node_at_date") == 11
    assert lookups.count("system_parameters_at_date") == 2
    assert len(lookups) == 13
    assert _cache_figures(counts, "parameter_node_at_date") == (6, 5)
    assert _cache_figures(counts, "system_parameters_at_date") == (1, 1)

    lookups.clear()
    simulation.calculate("income_tax", "2017-04")
    simulation.calculate("module_state_system_reader", "2017-04")
    assert lookups == []


def test_nested_blocks_count_until_the_last_one_ends(monkeypatch):
    lookups = []
    monkeypatch.setattr(
        _calculation_counts,
        "count_parameter_cache",
        lambda cache, *, hit: lookups.append((cache, hit)),
    )
    outer, inner = _simulation(), _simulation()

    with outer.count_calculations():
        with inner.count_calculations():
            inner.calculate("income_tax", "2017-01")
        assert lookups
        lookups.clear()
        outer.calculate("income_tax", "2017-01")
        assert lookups
        lookups.clear()
    outer.calculate("income_tax", "2017-02")
    assert lookups == []


def test_peak_memory_blocks_trace_memory_until_the_last_one_ends():
    if tracemalloc.is_tracing():
        pytest.skip("another test left tracemalloc running")
    first, second, third = _simulation(), _simulation(), _simulation()

    with third.count_calculations():
        assert not tracemalloc.is_tracing()
    with first.count_calculations(peak_memory=True):
        assert tracemalloc.is_tracing()
        with second.count_calculations(peak_memory=True):
            assert tracemalloc.is_tracing()
        assert tracemalloc.is_tracing()
        with third.count_calculations():
            assert tracemalloc.is_tracing()
        assert tracemalloc.is_tracing()
    assert not tracemalloc.is_tracing()


def test_peak_memory_blocks_leave_tracing_started_elsewhere_running():
    if tracemalloc.is_tracing():
        pytest.skip("another test left tracemalloc running")
    tracemalloc.start()
    try:
        simulation = _simulation()
        with simulation.count_calculations(peak_memory=True) as counts:
            simulation.calculate("income_tax", "2017-01")
        assert tracemalloc.is_tracing()
        record = next(
            record
            for record in counts.to_dict()["formulas"]
            if record["variable"] == "income_tax"
        )
        assert record["peak_bytes"] is not None
    finally:
        tracemalloc.stop()


class _BlockingChild:
    """A parameter child whose first resolution waits until released."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def _get_at_instant(self, _instant):
        self.entered.set()
        assert self.release.wait(10), "never released"
        return 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_process_forked_while_a_child_resolves_can_resolve_others():
    tree: Any = ParameterNode("", data={"other": {"values": {"2010-01-01": 2}}})
    slow = _BlockingChild()
    tree.children = {"slow": slow, **tree.children}
    held = tree("2015-01-01")
    reader = threading.Thread(target=lambda: held.slow)
    reader.start()
    assert slow.entered.wait(10)
    # The reader holds the resolution lock now; the forked process has a copy
    # of the lock but not the reader.
    try:
        pid = os.fork()
        if pid == 0:  # pragma: no cover - runs in the forked process
            exit_code = 2
            try:
                signal.alarm(10)
                exit_code = 0 if held.other == 2 else 1
            finally:
                os._exit(exit_code)
        _, wait_status = os.waitpid(pid, 0)
    finally:
        slow.release.set()
        reader.join(10)

    assert os.WIFEXITED(wait_status), wait_status
    assert os.WEXITSTATUS(wait_status) == 0, wait_status
    assert held.slow == 1


def test_reforms_given_as_dictionaries_and_tuples():
    one: Any = CountryTaxBenefitSystem(
        reform={"taxes.income_tax_rate": {"2017-01-01": 0.5}}
    )
    both: Any = CountryTaxBenefitSystem(
        reform=(
            {"taxes.income_tax_rate": {"2017-01-01": 0.5}},
            ({"benefits.basic_income": {"2017-01-01": 7}},),
        )
    )

    assert one.parameters.taxes.income_tax_rate("2017-06-01") == 0.5
    assert one.parameters.taxes.income_tax_rate("2016-06-01") == 0.15
    assert both.parameters.taxes.income_tax_rate("2017-06-01") == 0.5
    assert both.parameters.benefits.basic_income("2017-06-01") == 7


def test_a_reform_given_as_an_import_path():
    baseline = CountryTaxBenefitSystem()
    reformed = baseline.apply_reform(
        "policyengine_core.country_template.reforms.removal_basic_income"
        ".removal_basic_income"
    )
    assert type(reformed).__name__ == "removal_basic_income"
    assert reformed is not baseline


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("noreformpath", "`noreformpath` does not seem to be a path"),
        ("policyengine_core.no_such_module.reform", "Could not import"),
        (
            "policyengine_core.country_template.reforms.removal_basic_income.missing",
            "removal_basic_income has no attribute missing",
        ),
    ],
)
def test_a_reform_import_path_that_names_no_reform_raises(path, message):
    with pytest.raises(ValueError, match=message):
        CountryTaxBenefitSystem().apply_reform(path)
