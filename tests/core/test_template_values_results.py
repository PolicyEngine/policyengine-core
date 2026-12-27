"""What ``calculate_template_values`` in ``scripts/template_values.py`` records.

The function builds a simulation for each scenario of the country template and
records every variable of each for each of its periods. These tests record
which scenarios it builds, in which order, with which periods and calculation,
how the branch scenarios share their household, what it does with warnings,
and that its values are those of each scenario built as described in the
script's own documentation.
"""

import importlib.metadata
import importlib.util
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import policyengine_core
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Microsimulation,
    Simulation,
)
from policyengine_core.errors import VariableNameConflictError

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "template_values.py"


def load_template_values_script():
    spec = importlib.util.spec_from_file_location(
        "template_values_results", SCRIPT_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def template_values():
    return load_template_values_script()


def reference_values(template_values):
    """Return the values of each scenario, built one by one in the test."""
    values = {}

    def household(file_name):
        return lambda: Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(),
            situation=template_values._situation(file_name),
        )

    def couple_with_reformed_system(reform_name):
        return lambda: Simulation(
            tax_benefit_system=template_values._reform(reform_name)(
                CountryTaxBenefitSystem()
            ),
            situation=template_values._situation("couple.json"),
        )

    def couple_with_reform_passed_to_simulation(reform_name):
        return lambda: Simulation(
            situation=template_values._situation("couple.json"),
            reform=template_values._reform(reform_name),
        )

    parents = []

    def couple_branch():
        parent = household("couple.json")()
        parents.append(parent)
        parent.calculate("disposable_income", template_values.BRANCH_SALARY_PERIOD)
        branch = parent.get_branch(template_values.BRANCH_NAME)
        branch.set_input(
            "salary",
            template_values.BRANCH_SALARY_PERIOD,
            template_values.BRANCH_SALARIES,
        )
        return branch

    periods = template_values.HOUSEHOLD_PERIODS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for scenario in ("single", "couple", "housing"):
            template_values.record_scenario(
                values, scenario, household(f"{scenario}.json"), periods
            )
        reform_names = [
            *template_values.REFORM_NAMES,
            template_values.PARAMETER_REFORM_NAME,
        ]
        for reform_name in reform_names:
            template_values.record_scenario(
                values,
                f"couple_{reform_name}",
                couple_with_reformed_system(reform_name),
                periods,
            )
            template_values.record_scenario(
                values,
                f"couple_{reform_name}_passed_to_simulation",
                couple_with_reform_passed_to_simulation(reform_name),
                periods,
            )
        template_values.record_scenario(values, "couple_branch", couple_branch, periods)
        template_values.record_scenario(
            values, "couple_after_branch", lambda: parents[0], periods
        )
        template_values.record_scenario(
            values,
            "dataset",
            lambda: Microsimulation(tax_benefit_system=CountryTaxBenefitSystem()),
            template_values.DATASET_PERIODS,
            calculate=template_values._calculate_microsimulation_entry,
        )
    return values


def test_the_values_are_those_of_each_scenario_built_one_by_one(template_values):
    document = template_values.calculate_template_values()

    expected_values = reference_values(template_values)
    assert list(document) == ["format", "versions", "values"]
    assert document["format"] == template_values.FORMAT_VERSION
    assert list(document["values"]) == list(expected_values)
    assert document["values"] == expected_values
    assert document["versions"] == {
        "policyengine_core": importlib.metadata.version("policyengine-core"),
        "core_path": str(Path(policyengine_core.__file__).parent),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


@pytest.fixture
def recorded_scenarios(template_values, monkeypatch):
    """Replace ``record_scenario`` with one that only builds each simulation.

    Returns the list it appends each call to: the scenario, its periods, its
    calculation, and the simulation built or the name of the error raised.
    """
    calls = []

    def build_only(
        values, scenario, build, periods, calculate=template_values.calculate_entry
    ):
        try:
            built = build()
        except (AttributeError, VariableNameConflictError) as error:
            built = type(error).__name__
        calls.append((scenario, periods, calculate, built))
        values[scenario] = scenario

    monkeypatch.setattr(template_values, "record_scenario", build_only)
    return calls


def test_each_scenario_is_built_once_in_order_with_its_periods_and_calculation(
    template_values, recorded_scenarios
):
    document = template_values.calculate_template_values()

    reform_names = [
        *template_values.REFORM_NAMES,
        template_values.PARAMETER_REFORM_NAME,
    ]
    expected_scenarios = ["single", "couple", "housing"]
    for reform_name in reform_names:
        expected_scenarios += [
            f"couple_{reform_name}",
            f"couple_{reform_name}_passed_to_simulation",
        ]
    expected_scenarios += ["couple_branch", "couple_after_branch", "dataset"]
    assert [call[0] for call in recorded_scenarios] == expected_scenarios
    assert list(document["values"]) == expected_scenarios
    for scenario, periods, calculate, _ in recorded_scenarios:
        if scenario == "dataset":
            assert periods is template_values.DATASET_PERIODS
            assert calculate is template_values._calculate_microsimulation_entry
        else:
            assert periods is template_values.HOUSEHOLD_PERIODS
            assert calculate is template_values.calculate_entry
    built = {call[0]: call[3] for call in recorded_scenarios}
    assert {
        scenario: simulation
        for scenario, simulation in built.items()
        if isinstance(simulation, str)
    } == {
        "couple_add_dynamic_variable_passed_to_simulation": (
            "VariableNameConflictError"
        ),
        "couple_add_new_tax_passed_to_simulation": "VariableNameConflictError",
        "couple_modify_social_security_taxation_passed_to_simulation": (
            "AttributeError"
        ),
    }
    assert isinstance(built["dataset"], Microsimulation)
    assert type(built["single"]) is Simulation


def test_each_scenario_builds_its_own_system(template_values, recorded_scenarios):
    template_values.calculate_template_values()

    systems = [
        call[3].tax_benefit_system
        for call in recorded_scenarios
        if not isinstance(call[3], str)
        and call[0] not in ("couple_branch", "couple_after_branch")
    ]
    assert len({id(system) for system in systems}) == len(systems)
    built = {call[0]: call[3] for call in recorded_scenarios}
    reformed = built["couple_parameter_reform"].tax_benefit_system
    assert reformed.parameters.taxes.income_tax_rate("2016-06-01") == 0.2
    passed = built["couple_parameter_reform_passed_to_simulation"]
    assert passed.tax_benefit_system.parameters.taxes.income_tax_rate(
        "2016-06-01"
    ) == pytest.approx(0.2)


def test_the_branch_scenario_branches_the_household_the_next_scenario_reads(
    template_values, recorded_scenarios
):
    template_values.calculate_template_values()

    built = {call[0]: call[3] for call in recorded_scenarios}
    branch = built["couple_branch"]
    parent = built["couple_after_branch"]
    assert parent.branches[template_values.BRANCH_NAME] is branch
    assert branch.calculate(
        "salary", template_values.BRANCH_SALARY_PERIOD
    ).tolist() == (template_values.BRANCH_SALARIES)
    assert parent.calculate(
        "salary", template_values.BRANCH_SALARY_PERIOD
    ).tolist() != (template_values.BRANCH_SALARIES)


def test_the_after_branch_scenario_builds_the_household_when_the_branch_was_not_built(
    template_values, monkeypatch
):
    calls = []

    def skip_branch(
        values, scenario, build, periods, calculate=template_values.calculate_entry
    ):
        if scenario == "couple_after_branch":
            calls.append(build())
        values[scenario] = calculate

    monkeypatch.setattr(template_values, "record_scenario", skip_branch)

    template_values.calculate_template_values()

    assert len(calls) == 1
    assert all(isinstance(simulation, Simulation) for simulation in calls)
    assert calls[0].branches == {}
    assert calls[0].calculate("salary", "2017-01").tolist() == [4_000, 2_500]


def test_warnings_are_not_shown_and_the_warning_filters_come_back(
    template_values, monkeypatch
):
    def warn(values, scenario, build, periods, calculate=None):
        message = f"{scenario} is deprecated"
        warnings.warn(message, DeprecationWarning, stacklevel=1)
        values[scenario] = [len(periods), calculate is None]

    monkeypatch.setattr(template_values, "record_scenario", warn)

    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        filters_before = list(warnings.filters)
        document = template_values.calculate_template_values()
        filters_after = list(warnings.filters)

    assert shown == []
    assert filters_after == filters_before
    assert document["values"]["single"] == [6, True]
    assert document["values"]["dataset"] == [2, False]


@pytest.mark.parametrize("version", ["9.9.9", None])
def test_cores_version_is_its_own_or_its_distributions(
    template_values, monkeypatch, version
):
    monkeypatch.setattr(
        template_values, "record_scenario", lambda *arguments, **options: None
    )
    if version is None:
        monkeypatch.delattr(policyengine_core, "__version__", raising=False)
    else:
        monkeypatch.setattr(policyengine_core, "__version__", version, raising=False)

    document = template_values.calculate_template_values()

    assert document["values"] == {}
    assert document["versions"]["policyengine_core"] == (
        version or importlib.metadata.version("policyengine-core")
    )


def test_a_distribution_that_is_not_installed_has_no_version(template_values):
    assert template_values._installed_version("no-such-distribution-here") is None
