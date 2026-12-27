"""Results of ``YamlItem.runtest``, recorded before it was split.

Each test builds a YAML test item on core's country template, runs it, and
checks what it raises, the system and simulation it builds and the outputs
it writes when asked.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.errors import SituationParsingError, VariableNotFoundError
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tools.test_runner import YamlFile, YamlItem

ADD_NEW_TAX = "policyengine_core.country_template.reforms.add_new_tax.add_new_tax"
OUTPUT_METHODS = (
    "print_computation_log",
    "generate_performance_graph",
    "generate_performance_tables",
    "generate_variable_graph",
)


def yaml_item(request, test, options=None, system=None):
    """Build a ``YamlItem`` for ``test`` under the running session."""
    system = system if system is not None else CountryTaxBenefitSystem()
    options = options if options is not None else {}
    parent = YamlFile.from_parent(
        request.session,
        path=Path(__file__),
        tax_benefit_system=system,
        options=options,
    )
    return YamlItem.from_parent(
        parent,
        name="",
        baseline_tax_benefit_system=system,
        test=test,
        options=options,
    )


def built_simulation(item: YamlItem) -> Simulation:
    """Return the simulation a run of ``item`` built."""
    assert item.simulation is not None
    return item.simulation


def built_system(item: YamlItem) -> TaxBenefitSystem:
    """Return the system a run of ``item`` built for its test."""
    assert item.tax_benefit_system is not None
    return item.tax_benefit_system


def salaries(item: YamlItem) -> list:
    """Return each person's January 2017 salary in the simulation ``item`` built."""
    january = periods.Period((periods.MONTH, periods.Instant((2017, 1, 1)), 1))
    salary = built_simulation(item).calculate("salary", january)
    return np.asarray(salary).tolist()


def record_outputs(item, monkeypatch):
    """Replace the item's output writers with ones that list their calls."""
    calls = []
    for method in OUTPUT_METHODS:

        def write(tracer, method=method):
            calls.append((method, tracer))

        monkeypatch.setattr(item, method, write)
    return calls


def test_a_test_without_output_is_refused(request):
    item = yaml_item(request, {"name": "no output", "input": {"salary": 1}})
    with pytest.raises(ValueError, match=r"^Missing key 'output' in test") as raised:
        item.runtest()
    assert str(raised.value) == (
        f"Missing key 'output' in test 'no output' in file '{item.fspath}'"
    )
    assert item.name == "no output"
    assert item.simulation is None
    assert item.tax_benefit_system is None


def test_a_test_with_an_unknown_key_is_refused(request):
    item = yaml_item(request, {"output": {"income_tax": 0}, "outputs": {}})
    with pytest.raises(ValueError, match=r"^Unexpected keys") as raised:
        item.runtest()
    assert str(raised.value) == (
        f"Unexpected keys {{'outputs'}} in test '' in file '{item.fspath}'"
    )
    assert item.simulation is None
    assert item.tax_benefit_system is None


def test_a_passing_test_builds_its_simulation_untraced(request, monkeypatch):
    item = yaml_item(
        request,
        {
            "name": "income tax",
            "period": "2017-01",
            "input": {"salary": 10000},
            "output": {"income_tax": 1500},
        },
    )
    calls = record_outputs(item, monkeypatch)
    item.runtest()
    assert item.name == "income tax"
    assert calls == []
    simulation = built_simulation(item)
    assert not simulation.trace
    assert str(simulation.default_calculation_period) == "2017-01"
    assert item.tax_benefit_system is not item.baseline_tax_benefit_system
    assert simulation.tax_benefit_system is item.tax_benefit_system
    assert salaries(item) == [10000]


def test_an_input_of_none_is_an_empty_situation(request):
    item = yaml_item(
        request, {"period": "2017-01", "input": None, "output": {"income_tax": 0}}
    )
    item.runtest()
    assert salaries(item) == [0]


def test_reforms_named_by_one_path_and_by_a_list_build_one_system(request):
    system = CountryTaxBenefitSystem()
    test = {
        "period": "2017-01",
        "input": {"salary": 2000, "has_car": True},
        "output": {"income_tax": 300, "new_tax": 400},
    }
    one_path = yaml_item(request, {**test, "reforms": ADD_NEW_TAX}, system=system)
    one_path.runtest()
    listed = yaml_item(request, {**test, "reforms": [ADD_NEW_TAX]}, system=system)
    listed.runtest()
    assert one_path.tax_benefit_system is listed.tax_benefit_system
    assert built_system(one_path).get_variable("new_tax") is not None
    assert system.get_variable("new_tax") is None


def test_dotted_input_keys_change_parameters_for_the_test_only(request):
    system = CountryTaxBenefitSystem()
    test = {
        "period": "2017-01",
        "input": {"salary": 10000, "taxes.income_tax_rate": 0.2},
        "output": {"income_tax": 2000},
    }
    first = yaml_item(request, test, system=system)
    first.runtest()
    again = yaml_item(request, dict(test), system=system)
    again.runtest()
    other_rate = yaml_item(
        request,
        {
            **test,
            "input": {"salary": 10000, "taxes.income_tax_rate": 0.3},
            "output": {"income_tax": 3000},
        },
        system=system,
    )
    other_rate.runtest()
    unreformed = yaml_item(
        request,
        {
            "period": "2017-01",
            "input": {"salary": 10000},
            "output": {"income_tax": 1500},
        },
        system=system,
    )
    unreformed.runtest()
    assert first.tax_benefit_system is again.tax_benefit_system
    assert other_rate.tax_benefit_system is not first.tax_benefit_system
    assert unreformed.tax_benefit_system is not first.tax_benefit_system
    reform_names = [
        type(reformed).__name__
        for reformed in (first.tax_benefit_system, other_rate.tax_benefit_system)
    ]
    assert reform_names == ["inline_reform_class", "inline_reform_class"]


def test_dotted_input_keys_and_a_named_reform_are_applied_together(request):
    item = yaml_item(
        request,
        {
            "period": "2017-01",
            "reforms": [ADD_NEW_TAX],
            "input": {"salary": 2000, "has_car": True, "taxes.income_tax_rate": 0.2},
            "output": {"income_tax": 400, "new_tax": 500},
        },
    )
    item.runtest()
    assert built_system(item).get_variable("new_tax") is not None


def test_an_extension_is_loaded_into_the_tests_system(request, tmp_path, monkeypatch):
    extension = tmp_path / "yaml_item_results_extension"
    extension.mkdir()
    (extension / "__init__.py").write_text("# Bonus\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    (extension / "bonus.py").write_text(
        "from policyengine_core.country_template.entities import Person\n"
        "from policyengine_core.periods import MONTH\n"
        "from policyengine_core.variables import Variable\n\n\n"
        "class bonus(Variable):\n"
        "    value_type = float\n"
        "    entity = Person\n"
        "    definition_period = MONTH\n"
        "    label = 'Bonus'\n\n"
        "    def formula(person, period):\n"
        "        return person('salary', period) * 0.5\n",
        encoding="utf-8",
    )
    item = yaml_item(
        request,
        {
            "period": "2017-01",
            "extensions": "yaml_item_results_extension",
            "input": {"salary": 1000},
            "output": {"bonus": 500},
        },
    )
    item.runtest()
    assert built_system(item).get_variable("bonus") is not None
    assert item.baseline_tax_benefit_system.get_variable("bonus") is None


@pytest.mark.parametrize(
    ("option", "methods"),
    [
        ("verbose", ["print_computation_log"]),
        ("performance_graph", ["generate_performance_graph"]),
        ("performance_tables", ["generate_performance_tables"]),
        ("visualize", ["generate_variable_graph"]),
    ],
)
def test_each_output_option_traces_and_writes_its_output(
    request, monkeypatch, option, methods
):
    item = yaml_item(
        request,
        {
            "period": "2017-01",
            "input": {"salary": 10000},
            "output": {"income_tax": 1500},
        },
        options={option: True},
    )
    calls = record_outputs(item, monkeypatch)
    item.runtest()
    simulation = built_simulation(item)
    assert simulation.trace
    assert calls == [(method, simulation.tracer) for method in methods]


def test_every_output_is_written_after_a_failed_check(request, monkeypatch):
    item = yaml_item(
        request,
        {"period": "2017-01", "input": {"salary": 10000}, "output": {"income_tax": 1}},
        options={
            "verbose": True,
            "performance_graph": True,
            "performance_tables": True,
            "visualize": True,
        },
    )
    calls = record_outputs(item, monkeypatch)
    with pytest.raises(AssertionError, match="income_tax@2017-01"):
        item.runtest()
    tracer = built_simulation(item).tracer
    assert calls == [(method, tracer) for method in OUTPUT_METHODS]


def test_an_unknown_input_variable_is_raised_as_it_is(request):
    item = yaml_item(
        request,
        {"period": "2017-01", "input": {"no_such_input": 1}, "output": {"salary": 0}},
    )
    with pytest.raises(VariableNotFoundError) as raised:
        item.runtest()
    assert raised.value.variable_name == "no_such_input"
    assert item.simulation is None


def test_an_input_that_cannot_be_parsed_is_raised_as_it_is(request):
    item = yaml_item(
        request,
        {
            "period": "2017-01",
            "input": {"persons": {"a": {"salary": "many"}}},
            "output": {"salary": 0},
        },
    )
    with pytest.raises(SituationParsingError):
        item.runtest()
    assert item.simulation is None


def test_any_other_error_while_building_names_the_test_file(request):
    item = yaml_item(
        request,
        {"period": "not a period", "input": {"salary": 1}, "output": {"salary": 1}},
    )
    with pytest.raises(
        ValueError, match="Unexpected error raised while parsing"
    ) as raised:
        item.runtest()
    message = str(raised.value)
    cause = raised.value.__cause__
    assert cause is not None
    assert message == os.linesep.join(
        [str(cause), "", f"Unexpected error raised while parsing '{item.fspath}'"]
    )
    assert raised.value.__traceback__ is not None
    assert item.simulation is None
