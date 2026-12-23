"""Results of the version comparison recorder's parts, recorded before splitting.

The population run, the reading of a YAML test's output block and the exact
value forms, recorded before those functions were split into smaller ones.
"""

import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from policyengine_core import country_template
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.tools._version_comparison import (
    _recorder_population,
    _recorder_test_cases,
    households,
    recorder,
)

TEMPLATE = "policyengine_core.country_template"
TEMPLATE_HOUSEHOLDS = (
    Path(__file__).parents[2]
    / "fixtures"
    / "version_comparison"
    / "country_template_households.yaml"
)
EMPTY_RECORD = {
    "kind": "population",
    "reform": None,
    "error": None,
    "skipped": None,
    "households_selected": [],
    "export": {},
    "inputs": {},
    "arrays": {},
    "totals": {},
    "errors": {},
}
EXPORT_COLUMNS = [
    "accommodation_size__2022-01",
    "household_id__ETERNITY",
    "household_weight__2022",
    "person_household_id__ETERNITY",
    "person_household_role__ETERNITY",
    "person_id__ETERNITY",
    "salary__2022-01",
]
INPUT_KEYS = [
    "root|accommodation_size|default|2022-01",
    "root|household_id|default|ETERNITY",
    "root|household_weight|default|2022",
    "root|person_household_id|default|ETERNITY",
    "root|person_household_role|default|ETERNITY",
    "root|person_id|default|ETERNITY",
    "root|salary|default|2022-01",
]
UNKNOWN_VARIABLE_ERROR = {
    "type": "LookupError",
    "message": "no_such_variable is not a variable of this system",
}


def population_plan(dataset=None):
    return {
        "format": 1,
        "country_package": TEMPLATE,
        "years": [2022],
        "households": households.read_households(TEMPLATE_HOUSEHOLDS),
        "extra_variables": ["no_such_variable"],
        "reforms": {
            "higher rate": {
                "parameters": {"taxes.income_tax_rate": 0.2},
                "scale": {},
            }
        },
        "switch_on": [],
        "population": {"size": 2, "seed": "test", "dataset": dataset},
    }


@pytest.fixture
def fresh_samples(monkeypatch):
    """Clear the population samples cached by earlier tests."""
    monkeypatch.setattr(_recorder_population, "_population_samples", {})


# The population run


def stand_in_package(name: str, **attributes: object) -> ModuleType:
    """Return a module named ``name`` that holds only ``attributes``."""
    package = ModuleType(name)
    for attribute, value in attributes.items():
        setattr(package, attribute, value)
    return package


def test_a_package_without_microsimulation_skips_the_population():
    record = _recorder_population._run_population(
        population_plan(), stand_in_package("package_without_microsimulation"), None
    )
    assert record == {
        **EMPTY_RECORD,
        "skipped": "the country package has no Microsimulation",
    }


def test_a_microsimulation_without_a_default_dataset_needs_one():
    class MicrosimulationWithoutDataset:
        default_dataset = None

    package = stand_in_package(
        "package_without_dataset", Microsimulation=MicrosimulationWithoutDataset
    )
    record = _recorder_population._run_population(
        population_plan(), package, "higher rate"
    )
    assert record == {
        **EMPTY_RECORD,
        "reform": "higher rate",
        "skipped": (
            "the country package's Microsimulation has no default dataset; "
            "pass --dataset"
        ),
    }


def test_a_dataset_that_cannot_be_loaded_is_the_records_error(fresh_samples):
    class MicrosimulationThatFails:
        default_dataset = None

        def __init__(self, dataset=None):
            message = f"cannot read {dataset}"
            raise OSError(message)

    package = stand_in_package(
        "failing_package", Microsimulation=MicrosimulationThatFails
    )
    plan = {**population_plan("missing.h5"), "country_package": "failing_package"}
    record = _recorder_population._run_population(plan, package, None)
    assert record == {
        **EMPTY_RECORD,
        "error": {"type": "OSError", "message": "cannot read missing.h5"},
    }


def test_the_population_run_records_totals_inputs_and_arrays(fresh_samples):
    record = _recorder_population._run_population(
        population_plan(), country_template, None
    )
    assert record["error"] is None
    assert record["skipped"] is None
    assert record["kind"] == "population"
    assert record["reform"] is None
    assert record["households_selected"] == [0, 1]
    assert sorted(record["export"]) == EXPORT_COLUMNS
    assert sorted(record["inputs"]) == INPUT_KEYS
    assert len(record["arrays"]) == 90
    # Arrays the calculation left as they were loaded are inputs only.
    assert not set(record["arrays"]) & set(record["inputs"])
    assert "root|income_tax|default|2022" in record["arrays"]
    assert "root|salary|default|2022-02" in record["arrays"]
    assert record["totals"] == pytest.approx(
        {
            "income_tax|2022": 51000003.242492676,
            "total_taxes|2022": 5657800000.0,
            "disposable_income|2022": 23322200000.0,
        },
        rel=1e-12,
    )
    assert record["errors"] == {"no_such_variable|2022": UNKNOWN_VARIABLE_ERROR}


def test_a_reformed_population_run_records_the_reforms_totals(fresh_samples):
    record = _recorder_population._run_population(
        population_plan(), country_template, "higher rate"
    )
    assert record["error"] is None
    assert record["reform"] == "higher rate"
    # The reform's baseline copy repeats the first simulation's inputs.
    assert sorted(record["inputs"]) == sorted(
        [*INPUT_KEYS, "root/baseline|arrays equal to the first simulation's"]
    )
    assert len(record["arrays"]) == 90
    assert record["totals"] == pytest.approx(
        {
            "income_tax|2022": 68000000.0,
            "total_taxes|2022": 5674800000.0,
            "disposable_income|2022": 23305200000.0,
        },
        rel=1e-12,
    )
    assert record["errors"] == {"no_such_variable|2022": UNKNOWN_VARIABLE_ERROR}


def test_an_entity_without_a_weight_variable_has_no_totals(fresh_samples, monkeypatch):
    weight_variable = _recorder_population._weight_variable

    def without_person_weight(system, entity_key):
        if entity_key == "person":
            return None
        return weight_variable(system, entity_key)

    monkeypatch.setattr(_recorder_population, "_weight_variable", without_person_weight)
    record = _recorder_population._run_population(
        population_plan(), country_template, None
    )
    assert record["error"] is None
    assert record["totals"] == pytest.approx(
        {
            "income_tax|2022": None,
            "total_taxes|2022": 5657800000.0,
            "disposable_income|2022": None,
        },
        rel=1e-12,
    )
    assert record["errors"] == {"no_such_variable|2022": UNKNOWN_VARIABLE_ERROR}
    # The person weight was never calculated.
    assert "root|person_weight|default|2022" not in record["arrays"]


def test_a_weight_that_cannot_be_calculated_is_an_error_and_leaves_no_totals(
    fresh_samples, monkeypatch
):
    calculate = _recorder_population._calculate

    def failing_household_weight(simulation, variable_name, year):
        if variable_name == "household_weight":
            message = "no household weights"
            raise RuntimeError(message)
        return calculate(simulation, variable_name, year)

    monkeypatch.setattr(_recorder_population, "_calculate", failing_household_weight)
    record = _recorder_population._run_population(
        population_plan(), country_template, None
    )
    assert record["error"] is None
    assert record["totals"] == pytest.approx(
        {
            "income_tax|2022": 51000003.242492676,
            "total_taxes|2022": None,
            "disposable_income|2022": 23322200000.0,
        },
        rel=1e-12,
    )
    assert record["errors"] == {
        "household_weight|2022": {
            "type": "RuntimeError",
            "message": "no household weights",
        },
        "no_such_variable|2022": UNKNOWN_VARIABLE_ERROR,
    }


def test_the_recorder_module_runs_the_same_population_function():
    assert recorder._run_population is _recorder_population._run_population


# The variables a YAML test's output checks


def test_output_variables_reads_each_form_of_an_output_block():
    system = CountryTaxBenefitSystem()
    output = {
        "income_tax": 10,
        "salary": {"2022-01": 1, "2022-02": {"nested": 2}},
        "person": {"age": 3, "rent": {"2022": 4}},
        "household": 5,
        "persons": {"a": {"salary": 6}, "b": 7, "c": {"age": {"2022-03": 8}}},
        "households": [9],
        "no_such_variable": 11,
    }
    assert list(_recorder_test_cases._output_variables(output, system)) == [
        ("income_tax", None),
        ("salary", "2022-01"),
        ("salary", "nested"),
        ("age", None),
        ("rent", "2022"),
        ("household", None),
        ("salary", None),
        ("age", "2022-03"),
        ("households", None),
        ("no_such_variable", None),
    ]


@pytest.mark.parametrize("output", [None, 3, "income_tax", ["income_tax"]])
def test_output_variables_reads_nothing_from_an_output_that_is_not_a_mapping(output):
    system = CountryTaxBenefitSystem()
    assert list(_recorder_test_cases._output_variables(output, system)) == []


def test_output_variables_reads_an_empty_entity_block_as_nothing():
    system = CountryTaxBenefitSystem()
    output = {"person": {}, "households": {}, "persons": {"a": {}}}
    assert list(_recorder_test_cases._output_variables(output, system)) == []


# Exact, JSON-safe forms of values


class Unnamed:
    pass


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, True),
        (np.False_, False),
        (7, 7),
        (np.int16(-3), -3),
        ("text", "text"),
        (2.5, 2.5),
        (np.float32(1.5), 1.5),
        (-0.0, -0.0),
        (math.nan, {"float": "nan"}),
        (np.float64("nan"), {"float": "nan"}),
        (math.inf, {"float": "inf"}),
        (-math.inf, {"float": "-inf"}),
        ({1: 2.5, "b": [math.nan]}, {"1": 2.5, "b": [{"float": "nan"}]}),
        ([1, (2, None)], [1, [2, None]]),
        ((), []),
        (np.array([[1, 2], [3, 4]], dtype=np.int32), [[1, 2], [3, 4]]),
        (np.array([math.inf]), [{"float": "inf"}]),
        ({"beta", "alpha"}, ["alpha", "beta"]),
        (frozenset({2, 1}), [1, 2]),
        (b"bytes", {"repr": "b'bytes'"}),
        (np.datetime64("2022-01-01"), {"repr": "datetime.date(2022, 1, 1)"}),
        (Unnamed(), {"repr": f"<{__name__}.Unnamed object>"}),
    ],
    ids=str,
)
def test_canonical_form_of_each_kind_of_value(value, expected):
    result = recorder.canonical(value)
    assert result == expected
    assert recorder.canonical_text(result) == recorder.canonical_text(expected)


def test_canonical_form_keeps_negative_zero_apart_from_zero():
    assert recorder.canonical_text(recorder.canonical(-0.0)) == "-0.0"
    assert recorder.canonical_text(recorder.canonical(0.0)) == "0.0"


def test_canonical_form_of_a_set_does_not_depend_on_its_order():
    first = recorder.canonical({("b", 1), ("a", 2), 3.5})
    second = recorder.canonical({3.5, ("a", 2), ("b", 1)})
    assert first == second == [3.5, ["a", 2], ["b", 1]]
