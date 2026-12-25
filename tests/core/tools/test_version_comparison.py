"""Tests for ``policyengine-core compare-versions`` on core's country template."""

import argparse
import gc
import gzip
import importlib
import json
import shutil
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.parameters import Parameter, ParameterNode, ParameterScale
from policyengine_core.scripts.policyengine_command import get_parser
from policyengine_core.tools import test_runner
from policyengine_core.tools._version_comparison import (
    command,
    compare,
    environments,
    households,
    recorder,
    reforms,
)

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

TEMPLATE = "policyengine_core.country_template"
FIXTURES = Path(__file__).parents[2] / "fixtures" / "version_comparison"
TEMPLATE_HOUSEHOLDS = FIXTURES / "country_template_households.yaml"
SHIPPED_HOUSEHOLDS = Path(households.__file__).parent / "household_files"
# The template calculates in float32, so 15% of 3,000 is 450.0000305...
TAX_ON_3000 = float(np.float32(3000) * np.float32(0.15))


def describe(values):
    return recorder.describe_array(np.asarray(values))


def read_gzip_json(path):
    assert path.exists(), f"no record {path.name}"
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def template_plan(jobs, reforms_by_name=None, population_size=2):
    return {
        "format": 1,
        "country_package": TEMPLATE,
        "years": [2022],
        "households": households.read_households(TEMPLATE_HOUSEHOLDS),
        "extra_variables": [],
        "reforms": reforms_by_name or {},
        "switch_on": [],
        "population": {"size": population_size, "seed": "test"},
        "jobs": jobs,
    }


def compare_versions_parser():
    parser = get_parser()
    subcommands = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    return parser, subcommands


# Parameters and variable definitions


def test_parameter_record_lists_every_dated_value():
    system = CountryTaxBenefitSystem()
    record = recorder.record_parameters(system)
    income_tax_rate = system.parameters.taxes.income_tax_rate
    assert income_tax_rate.name in record
    assert record[income_tax_rate.name]["values"] == [
        [value.instant_str, value.value] for value in income_tax_rate.values_list
    ]


def test_parameter_record_includes_each_scale_bracket_value():
    system = CountryTaxBenefitSystem()
    record = recorder.record_parameters(system)
    first_rate = system.parameters.taxes.social_security_contribution.brackets[0].rate
    assert first_rate.name in record
    assert record[first_rate.name]["values"][0][1] == first_rate.values_list[0].value


def test_a_node_with_a_child_named_brackets_is_recorded_as_a_node():
    system = CountryTaxBenefitSystem()
    system.parameters.taxes.add_child(
        "brackets",
        ParameterScale(
            "taxes.brackets",
            data={
                "brackets": [
                    {
                        "threshold": {"2015-01-01": {"value": 0}},
                        "rate": {"2015-01-01": {"value": 0.1}},
                    }
                ]
            },
            file_path=None,
        ),
    )
    record = recorder.record_parameters(system)
    assert record["taxes.brackets[0].rate"]["values"] == [["2015-01-01", 0.1]]


def test_a_copy_of_a_node_is_recorded_under_its_own_path():
    system = CountryTaxBenefitSystem()
    taxes = system.parameters.taxes
    copy = taxes.housing_tax.clone()
    copy.children["rate"].update(period="year:2015:20", value=99)
    taxes.add_child("housing_tax_copy", copy)
    record = recorder.record_parameters(system)
    assert record["taxes.housing_tax.rate"]["values"] == [["2010-01-01", 10]]
    assert record["taxes.housing_tax_copy.rate"]["values"] == [
        ["2035-01-01", 10],
        ["2015-01-01", 99],
        ["2010-01-01", 10],
    ]


def test_a_parameter_whose_values_cannot_be_read_is_recorded_with_its_error():
    class RemovedParameter(Parameter):
        @property
        def values_list(self):
            msg = "this parameter has been removed"
            raise ValueError(msg)

        @values_list.setter
        def values_list(self, values):
            pass

    system = CountryTaxBenefitSystem()
    system.parameters.taxes.add_child(
        "removed_rate",
        RemovedParameter("taxes.removed_rate", data={"2015-01-01": 0.1}),
    )
    record = recorder.record_parameters(system)["taxes.removed_rate"]
    assert record["values"] is None
    assert record["metadata"]["unreadable"] == {
        "type": "ValueError",
        "message": "this parameter has been removed",
    }


def test_variable_record_holds_each_definition_field():
    record = recorder.record_variables(CountryTaxBenefitSystem())
    assert {"salary", "housing_occupancy_status"} <= set(record)
    salary = record["salary"]["definition"]
    assert salary["entity"] == "person"
    assert salary["definition_period"] == "month"
    assert salary["value_type"] == "float"
    assert salary["set_input"] == "set_input_divide_by_period"
    occupancy = record["housing_occupancy_status"]["definition"]
    assert occupancy["possible_values"] == [
        "owner",
        "tenant",
        "free_lodger",
        "homeless",
    ]
    assert occupancy["default_value"] == "tenant"


# The equality rule


def test_identical_arrays_have_no_difference():
    assert compare.array_difference(describe([1.0, 2.0]), describe([1.0, 2.0])) is None


def test_nan_matches_nan_with_the_same_bits():
    assert (
        compare.array_difference(describe([np.nan, 1.0]), describe([np.nan, 1.0]))
        is None
    )


def test_negative_zero_differs_from_zero():
    assert compare.array_difference(describe([0.0]), describe([-0.0])) == "values"


def test_a_data_type_change_with_equal_values_is_reported_on_its_own():
    assert (
        compare.array_difference(
            describe(np.array([1.0, 2.5], dtype=np.float32)),
            describe(np.array([1.0, 2.5], dtype=np.float64)),
        )
        == "data type only"
    )


def test_enum_arrays_compare_by_member_name():
    class FirstOrder(Enum):
        north = "North"
        south = "South"

    class SecondOrder(Enum):
        south = "South"
        north = "North"

    first = EnumArray(np.array([0, 1], dtype=np.int16), FirstOrder)
    second = EnumArray(np.array([1, 0], dtype=np.int16), SecondOrder)
    assert (
        compare.array_difference(
            recorder.describe_array(first), recorder.describe_array(second)
        )
        is None
    )


def test_text_arrays_compare_element_by_element():
    assert (
        compare.array_difference(
            describe(np.array(["a", "b"], dtype=object)),
            describe(np.array(["a", "c"], dtype=object)),
        )
        == "values"
    )


def test_an_array_on_one_side_only_is_a_difference():
    assert compare.array_difference(describe([1.0]), None) == "only on one side"


# Comparing records


def test_compare_records_reports_a_changed_parameter_value(tmp_path):
    candidate_system = CountryTaxBenefitSystem()
    candidate_system.parameters.taxes.income_tax_rate.update(
        period="year:2015:20", value=0.2
    )
    recorder.write_record(
        tmp_path / "baseline",
        "systems",
        recorder.record_systems(CountryTaxBenefitSystem()),
    )
    recorder.write_record(
        tmp_path / "candidate", "systems", recorder.record_systems(candidate_system)
    )
    comparison = compare.compare_records(tmp_path / "baseline", tmp_path / "candidate")
    assert [
        (difference.category, difference.key) for difference in comparison.counted
    ] == [("parameter values", "taxes.income_tax_rate")]


def test_a_changed_label_is_listed_but_not_counted(tmp_path):
    candidate_system = CountryTaxBenefitSystem()
    candidate_system.variables["rent"].label = "Monthly rent"
    candidate_system.variables["salary"].unit = "currency-GBP"
    recorder.write_record(
        tmp_path / "baseline",
        "systems",
        recorder.record_systems(CountryTaxBenefitSystem()),
    )
    recorder.write_record(
        tmp_path / "candidate", "systems", recorder.record_systems(candidate_system)
    )
    comparison = compare.compare_records(tmp_path / "baseline", tmp_path / "candidate")
    assert [
        (difference.category, difference.key) for difference in comparison.counted
    ] == [("variable definitions", "salary")]
    assert [
        (difference.category, difference.key) for difference in comparison.informational
    ] == [("variable descriptions", "rent")]


# Households, the population sample and reforms


def test_household_run_keeps_every_stored_array_in_full(tmp_path):
    job_id = "households--current-law"
    plan = template_plan([{"id": job_id, "kind": "households", "reform": None}])
    recorder.run_jobs(plan, [job_id], tmp_path)
    run = read_gzip_json(tmp_path / f"{job_id}.json.gz")["runs"][
        "single_earner_renting"
    ]
    assert run["error"] is None
    income_tax = {
        key: description
        for key, description in run["arrays"].items()
        if key.split("|")[1] == "income_tax" and key.endswith("|2022-01")
    }
    assert [description["values"] for description in income_tax.values()] == [
        [TAX_ON_3000]
    ]


def test_a_reform_in_the_plan_changes_household_results(tmp_path):
    job_id = "households--rate_up"
    plan = template_plan(
        [{"id": job_id, "kind": "households", "reform": "rate_up"}],
        reforms_by_name={
            "rate_up": {
                "parameters": {"taxes.income_tax_rate": {"2022-01-01.2022-12-31": 0.2}},
                "scale": {},
            }
        },
    )
    recorder.run_jobs(plan, [job_id], tmp_path)
    run = read_gzip_json(tmp_path / f"{job_id}.json.gz")["runs"][
        "single_earner_renting"
    ]
    income_tax = [
        description["values"]
        for key, description in run["arrays"].items()
        if key.startswith("root|income_tax|") and key.endswith("|2022-01")
    ]
    assert income_tax == [[600.0]]


def test_one_household_run_calculates_every_compared_year(tmp_path):
    job_id = "households--current-law"
    plan = template_plan([{"id": job_id, "kind": "households", "reform": None}])
    plan["years"] = [2022, 2023]
    recorder.run_jobs(plan, [job_id], tmp_path)
    run = read_gzip_json(tmp_path / f"{job_id}.json.gz")["runs"][
        "single_earner_renting"
    ]
    assert run["error"] is None
    assert run["errors"] == {}
    assert {
        "root|income_tax|default|2022-01",
        "root|income_tax|default|2023-01",
    } <= set(run["arrays"])


def test_situation_for_years_dates_each_value_in_every_year():
    system = CountryTaxBenefitSystem()
    situation = {
        "persons": {"earner": {"salary": 3000, "birth": "1980-01-01"}},
        "households": {"home": {"parents": ["earner"], "housing_tax": 10}},
    }
    dated = recorder.situation_for_years(situation, system, [2022, 2023])
    assert dated["persons"]["earner"]["salary"] == {
        f"{year}-{month:02d}": 3000 for year in (2022, 2023) for month in range(1, 13)
    }
    assert dated["persons"]["earner"]["birth"] == {"ETERNITY": "1980-01-01"}
    assert dated["households"]["home"]["parents"] == ["earner"]
    assert dated["households"]["home"]["housing_tax"] == {"2022": 10, "2023": 10}


def test_situation_for_year_dates_each_value_by_its_variable_period():
    system = CountryTaxBenefitSystem()
    situation = {
        "persons": {"earner": {"salary": 3000, "birth": "1980-01-01"}},
        "households": {"home": {"parents": ["earner"], "housing_tax": 10}},
    }
    dated = recorder.situation_for_year(situation, system, 2022)
    assert dated["persons"]["earner"]["salary"] == {
        f"2022-{month:02d}": 3000 for month in range(1, 13)
    }
    assert dated["persons"]["earner"]["birth"] == {"ETERNITY": "1980-01-01"}
    assert dated["households"]["home"]["parents"] == ["earner"]
    assert dated["households"]["home"]["housing_tax"] == {"2022": 10}


def test_population_sample_keeps_households_chosen_by_id(tmp_path):
    job_id = "population--current-law"
    plan = template_plan(
        [{"id": job_id, "kind": "population", "reform": None}], population_size=1
    )
    recorder.run_jobs(plan, [job_id], tmp_path)
    record = read_gzip_json(tmp_path / f"{job_id}.json.gz")
    assert record["error"] is None
    assert len(record["households_selected"]) == 1
    assert record["export"]
    assert record["inputs"]
    assert "income_tax|2022" in record["totals"]


def test_population_sample_loads_when_the_export_has_no_person_ids(
    tmp_path, monkeypatch
):
    # policyengine-us exports no person_id column, because core sets person
    # IDs while building a simulation rather than as an input.
    from policyengine_core.country_template import Microsimulation

    export_with_person_ids = Microsimulation.to_input_dataframe

    def export_without_person_ids(simulation, *arguments, **keyword_arguments):
        frame = export_with_person_ids(simulation, *arguments, **keyword_arguments)
        return frame.drop(
            columns=[name for name in frame.columns if name.startswith("person_id__")]
        )

    monkeypatch.setattr(
        Microsimulation, "to_input_dataframe", export_without_person_ids
    )
    monkeypatch.setattr(recorder._population, "_population_samples", {})
    job_id = "population--current-law"
    plan = template_plan(
        [{"id": job_id, "kind": "population", "reform": None}], population_size=1
    )
    recorder.run_jobs(plan, [job_id], tmp_path)
    record = read_gzip_json(tmp_path / f"{job_id}.json.gz")
    assert record["error"] is None
    assert len(record["households_selected"]) == 1
    assert "income_tax|2022" in record["totals"]


def test_household_selection_does_not_depend_on_row_order():
    frame = pd.DataFrame(
        {
            "person_id__eternity": range(9),
            "person_household_id__eternity": [0, 0, 1, 2, 2, 2, 3, 4, 5],
            "salary__2022-01": range(9),
        }
    )
    chosen = recorder.select_households(frame, size=3, seed="test")
    shuffled = recorder.select_households(
        frame.sample(frac=1, random_state=1), size=3, seed="test"
    )
    column = recorder.household_id_column(frame)
    assert column == "person_household_id__eternity"
    assert chosen[column].nunique() == 3
    assert sorted(chosen["person_id__eternity"]) == sorted(
        shuffled["person_id__eternity"]
    )
    everyone = recorder.select_households(frame, size=100, seed="test")
    assert len(everyone) == len(frame)


def test_scaled_reform_multiplies_each_years_baseline_value():
    system = CountryTaxBenefitSystem()
    basic_income = system.parameters.benefits.basic_income
    changes = recorder.reform_changes(
        {
            "parameters": {"taxes.income_tax_rate": 0.2},
            "scale": {"benefits.basic_income": 2},
        },
        system.parameters,
        [2022, 2023],
    )
    assert changes == {
        "taxes.income_tax_rate": 0.2,
        "benefits.basic_income": {
            "2022": basic_income("2022-01-01") * 2,
            "2023": basic_income("2023-01-01") * 2,
        },
    }


def test_reform_file_reads_named_reforms_and_ignores_other_keys(tmp_path):
    path = tmp_path / "standard_reforms.yaml"
    path.write_text(
        "schema_version: 1\n"
        "reforms:\n"
        "  - id: rate_up\n"
        "    name: Raise the income tax rate\n"
        "    parameters:\n"
        "      taxes.income_tax_rate: 0.2\n"
        "    responds: {variable: income_tax, direction: up}\n"
        "  - id: basic_income_up\n"
        "    scale:\n"
        "      benefits.basic_income: 1.1\n"
    )
    assert reforms.read_reform_files([path]) == {
        "rate_up": {"parameters": {"taxes.income_tax_rate": 0.2}, "scale": {}},
        "basic_income_up": {
            "parameters": {},
            "scale": {"benefits.basic_income": 1.1},
        },
    }


def test_a_reform_file_holding_one_mapping_is_one_reform_named_after_the_file(
    tmp_path,
):
    path = tmp_path / "rate_up.json"
    path.write_text(json.dumps({"taxes.income_tax_rate": {"2022-01-01": 0.2}}))
    assert reforms.read_reform_files([path]) == {
        "rate_up": {
            "parameters": {"taxes.income_tax_rate": {"2022-01-01": 0.2}},
            "scale": {},
        }
    }


# YAML test cases that check a changed variable


def test_listing_finds_cases_that_check_a_changed_variable(tmp_path):
    tests_root = tmp_path / "tests"
    (tests_root / "taxes").mkdir(parents=True)
    (tests_root / "taxes" / "income_tax.yaml").write_text(
        "- name: tax on salary\n"
        "  period: 2022-01\n"
        "  input: {salary: 3000}\n"
        "  output: {income_tax: 450}\n"
        "- name: basic income\n"
        "  period: 2022-01\n"
        "  input: {}\n"
        "  output: {basic_income: 0}\n"
    )
    (tests_root / "household.yml").write_text(
        "name: taxes by household\n"
        "period: 2022-01\n"
        "input: {}\n"
        "output:\n"
        "  households:\n"
        "    home: {total_taxes: 0}\n"
    )
    cases = recorder.find_test_cases(
        tests_root,
        {"income_tax", "total_taxes"},
        {"person", "persons", "household", "households"},
    )
    assert [(case["file"], case["index"]) for case in cases] == [
        ("household.yml", 0),
        ("taxes/income_tax.yaml", 0),
    ]


def test_test_case_run_records_each_checked_output(tmp_path):
    tests_root = tmp_path / "tests"
    tests_root.mkdir()
    (tests_root / "tax.yaml").write_text(
        "- name: tax on salary\n"
        "  period: 2022-01\n"
        "  input:\n"
        "    salary: 3000\n"
        "  output:\n"
        "    income_tax: 450\n"
        "- name: tax at a changed rate\n"
        "  period: 2022-01\n"
        "  input:\n"
        "    taxes.income_tax_rate: 0.2\n"
        "    salary: 3000\n"
        "  output:\n"
        "    income_tax: 600\n"
    )
    results = recorder.run_test_cases(
        importlib.import_module(TEMPLATE),
        tests_root,
        [{"file": "tax.yaml", "index": 0}, {"file": "tax.yaml", "index": 1}],
    )
    assert set(results) == {"tax.yaml#0", "tax.yaml#1"}
    assert results["tax.yaml#0"]["outputs"]["income_tax|2022-01"]["values"] == [
        TAX_ON_3000
    ]
    assert results["tax.yaml#1"]["outputs"]["income_tax|2022-01"]["values"] == [600.0]


def test_test_case_run_records_a_missing_file_or_case(tmp_path):
    tests_root = tmp_path / "tests"
    tests_root.mkdir()
    (tests_root / "tax.yaml").write_text(
        "- name: tax on salary\n"
        "  period: 2022-01\n"
        "  input:\n"
        "    salary: 3000\n"
        "  output:\n"
        "    income_tax: 450\n"
    )
    results = recorder.run_test_cases(
        importlib.import_module(TEMPLATE),
        tests_root,
        [{"file": "missing.yaml", "index": 0}, {"file": "tax.yaml", "index": 1}],
    )
    missing_file = results["missing.yaml#0"]
    assert missing_file["error"]["type"] == "FileNotFoundError"
    assert missing_file["error"]["message"] == (
        f"{tests_root / 'missing.yaml'} does not exist"
    )
    assert missing_file["outputs"] == {}
    missing_case = results["tax.yaml#1"]
    assert missing_case["error"]["type"] == "LookupError"
    assert missing_case["error"]["message"] == "tax.yaml has no case 1"
    assert missing_case["outputs"] == {}


@pytest.fixture
def inline_override_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder._test_cases, "_test_case_systems", {})
    path = tmp_path / "inline_override.yaml"
    path.write_text(
        """\
- name: Inline retirement age at every output period
  period: 2017-01
  input:
    birth: 1980-01-01
    general.age_of_retirement: 1
  output:
    pension:
      1999-12: 1
      2000-01: 1
      2039-12: 1
      2040-01: 1

- name: Future bracket override
  period: 2040-01
  input:
    salary: 1000
    taxes.social_security_contribution[0].rate: 0.10
  output:
    social_security_contribution: 100

- name: Future unmodified bracket
  period: 2040-01
  input:
    salary: 1000
  output:
    social_security_contribution: 20
""",
        encoding="utf-8",
    )
    return path


def test_test_case_run_matches_yaml_runner_for_inline_overrides(
    request, isolated_tax_benefit_system, inline_override_yaml
):
    path = inline_override_yaml
    yaml_file = test_runner.YamlFile.from_parent(
        request.session,
        path=path,
        tax_benefit_system=isolated_tax_benefit_system,
        options={},
    )
    pension, bracket_override, baseline_bracket = yaml_file.collect()
    for item in (pension, bracket_override, baseline_bracket):
        item.runtest()

    results = recorder.run_test_cases(
        importlib.import_module(TEMPLATE),
        path.parent,
        [{"file": path.name, "index": index} for index in range(3)],
    )
    outputs = results[f"{path.name}#0"]["outputs"]
    assert {key: record["values"] for key, record in outputs.items()} == {
        "pension|1999-12": [1.0],
        "pension|2000-01": [1.0],
        "pension|2039-12": [1.0],
        "pension|2040-01": [1.0],
    }
    output_key = "social_security_contribution|2040-01"
    for index, expected in ((1, 100.0), (2, 20.0)):
        output = results[f"{path.name}#{index}"]["outputs"][output_key]
        assert output["values"] == pytest.approx([expected])


def test_test_case_run_preserves_legacy_inline_override_period(
    monkeypatch, inline_override_yaml
):
    monkeypatch.delattr(test_runner, "_inline_parameter_modifiers", raising=False)
    path = inline_override_yaml
    results = recorder.run_test_cases(
        importlib.import_module(TEMPLATE),
        path.parent,
        [{"file": path.name, "index": 0}],
    )
    outputs = results[f"{path.name}#0"]["outputs"]
    assert {key: record["values"] for key, record in outputs.items()} == {
        "pension|1999-12": [0.0],
        "pension|2000-01": [1.0],
        "pension|2039-12": [1.0],
        "pension|2040-01": [0.0],
    }


# Households files shipped with core


def test_core_ships_a_households_file_for_each_country_package():
    assert {path.stem for path in SHIPPED_HOUSEHOLDS.glob("*.yaml")} == {
        "policyengine_us",
        "policyengine_uk",
        "policyengine_canada",
        "policyengine_il",
        "policyengine_ng",
    }
    assert (
        households.default_households_file("policyengine_us")
        == SHIPPED_HOUSEHOLDS / "policyengine_us.yaml"
    )
    assert households.default_households_file("policyengine_unknown") is None


@pytest.mark.parametrize(
    "path", sorted(SHIPPED_HOUSEHOLDS.glob("*.yaml")), ids=lambda path: path.stem
)
def test_shipped_households_files_are_well_formed(path):
    contents = households.read_households(path)
    names = [household["name"] for household in contents["households"]]
    assert contents["household_variables"]
    assert len(names) >= 10
    assert len(set(names)) == len(names)
    assert all(
        isinstance(household["situation"], dict) for household in contents["households"]
    )


def test_us_households_give_social_security_only_under_the_reported_names():
    contents = households.read_households(SHIPPED_HOUSEHOLDS / "policyengine_us.yaml")
    given_names = {
        name
        for household in contents["households"]
        for instances in household["situation"].values()
        for instance_values in instances.values()
        for name in instance_values
    }
    kinds = ("retirement", "disability", "survivors", "dependents")
    assert not given_names & {f"social_security_{kind}" for kind in kinds}
    assert {
        "social_security_retirement_reported",
        "social_security_disability_reported",
    } <= given_names


# Environments


def test_install_builds_a_fresh_environment_with_uv(tmp_path):
    commands = []

    def record_command(arguments, **kwargs):
        commands.append(arguments)
        return subprocess.CompletedProcess(arguments, 0, "", "")

    python = environments.resolve_python(
        environments.SideEnvironment(
            "baseline",
            python=None,
            install=["policyengine-core==3.43.0", "policyengine-us==2.178.0"],
        ),
        workdir=tmp_path,
        python_version="3.13",
        run=record_command,
        which=lambda name: "/usr/local/bin/uv",
    )
    environment = tmp_path / "environments" / "baseline"
    assert len(commands) == 2
    assert commands[0] == [
        "/usr/local/bin/uv",
        "venv",
        "--clear",
        "--python",
        "3.13",
        str(environment),
    ]
    assert commands[1][:5] == [
        "/usr/local/bin/uv",
        "pip",
        "install",
        "--python",
        python,
    ]
    assert commands[1][5:] == ["policyengine-core==3.43.0", "policyengine-us==2.178.0"]
    assert Path(python).parent.parent == environment


def test_install_without_uv_says_uv_is_needed(tmp_path):
    with pytest.raises(environments.SideError, match="uv"):
        environments.resolve_python(
            environments.SideEnvironment(
                "candidate", python=None, install=["policyengine-core"]
            ),
            workdir=tmp_path,
            python_version="3.13",
            which=lambda name: None,
        )


def test_an_existing_python_is_used_as_given(tmp_path):
    assert (
        environments.resolve_python(
            environments.SideEnvironment(
                "baseline", python=sys.executable, install=None
            ),
            workdir=tmp_path,
            python_version="3.13",
        )
        == sys.executable
    )


# The command


def test_compare_versions_is_a_policyengine_core_subcommand():
    _, subcommands = compare_versions_parser()
    assert "compare-versions" in subcommands.choices
    arguments = subcommands.choices["compare-versions"].parse_args(
        [
            "--country-package",
            TEMPLATE,
            "--baseline-python",
            sys.executable,
            "--candidate-install",
            "policyengine-core==3.43.0",
            "policyengine-us==2.178.0",
        ]
    )
    assert arguments.candidate_install == [
        "policyengine-core==3.43.0",
        "policyengine-us==2.178.0",
    ]
    assert arguments.years == [2025, 2026, 2030, 2035]


def test_each_reforms_households_are_split_into_two_jobs_per_worker():
    jobs = command._record_jobs(
        ["households"], ["rate_up"], ["a", "b", "c", "d", "e"], workers=2
    )
    assert [(job["id"], job["reform"], job["households"]) for job in jobs] == [
        ("households-0-0", None, ["a", "b"]),
        ("households-0-1", None, ["c"]),
        ("households-0-2", None, ["d"]),
        ("households-0-3", None, ["e"]),
        ("households-1-0", "rate_up", ["a", "b"]),
        ("households-1-1", "rate_up", ["c"]),
        ("households-1-2", "rate_up", ["d"]),
        ("households-1-3", "rate_up", ["e"]),
    ]


def test_the_population_sample_gets_a_worker_of_its_own():
    jobs = command._record_jobs(
        ["systems", "households", "population"], [], ["a", "b", "c", "d"], workers=2
    )
    groups = command._job_groups(jobs, workers=2)
    assert sorted(groups) == [
        [
            "households-0-0",
            "households-0-1",
            "households-0-2",
            "households-0-3",
            "systems",
        ],
        ["population-0"],
    ]


def test_recorder_runs_as_a_program_with_its_parts_from_its_folder(tmp_path):
    # The command runs recorder.py with each side's Python and -I, which puts
    # no folder on sys.path, under a core that may have no parts or other
    # versions of them; so the parts must come from the file's own folder.
    folder = Path(recorder.__file__).resolve().parent
    copied_folder = tmp_path / "recorder"
    copied_folder.mkdir()
    shutil.copy(folder / "recorder.py", copied_folder)
    parts = sorted(folder.glob("_recorder_*.py"))
    assert parts, f"{folder} holds no _recorder_*.py part to copy"
    for part in parts:
        shutil.copy(part, copied_folder)

    def run_copy():
        return subprocess.run(
            [sys.executable, "-I", str(copied_folder / "recorder.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    loaded = run_copy()
    assert loaded.returncode == 0, loaded.stdout + loaded.stderr
    marker = "the recorder loaded this part from the copy's folder"
    (copied_folder / "_recorder_values.py").write_text(
        f"raise RuntimeError({marker!r})\n"
    )
    marked = run_copy()
    assert marked.returncode != 0
    assert marker in marked.stderr


def test_compare_versions_finds_no_difference_between_an_environment_and_itself(
    tmp_path,
):
    output = tmp_path / "comparison"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "policyengine_core.scripts.policyengine_command",
            "compare-versions",
            "--country-package",
            TEMPLATE,
            "--baseline-python",
            sys.executable,
            "--candidate-python",
            sys.executable,
            "--households",
            str(TEMPLATE_HOUSEHOLDS),
            "--years",
            "2022",
            "--population-size",
            "2",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["counted_differences"] == 0
    assert report["parts"] == ["systems", "households", "population", "tests"]
    assert "No differences" in (output / "report.md").read_text()


def test_compare_versions_exits_with_1_and_names_a_changed_parameter(
    tmp_path, monkeypatch
):
    original_init = CountryTaxBenefitSystem.__init__

    def init_with_a_higher_rate(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.parameters.taxes.income_tax_rate.update(period="year:2015:20", value=0.2)

    def run_side(side_run):
        plan = json.loads(Path(side_run.plan_path).read_text())
        job_ids = [job["id"] for job in plan["jobs"]]
        with monkeypatch.context() as patch:
            if side_run.side == "candidate":
                patch.setattr(
                    CountryTaxBenefitSystem, "__init__", init_with_a_higher_rate
                )
            recorder.run_jobs(plan, job_ids, side_run.record_directory)

    parser, subcommands = compare_versions_parser()
    assert "compare-versions" in subcommands.choices
    arguments = parser.parse_args(
        [
            "compare-versions",
            "--country-package",
            TEMPLATE,
            "--baseline-python",
            sys.executable,
            "--candidate-python",
            sys.executable,
            "--households",
            str(TEMPLATE_HOUSEHOLDS),
            "--parts",
            "systems",
            "--output",
            str(tmp_path / "comparison"),
        ]
    )
    assert command.run_comparison(arguments, run_side=run_side) == 1
    report = json.loads((tmp_path / "comparison" / "report.json").read_text())
    assert [
        (difference["category"], difference["key"])
        for difference in report["differences"]
    ] == [("parameter values", "taxes.income_tax_rate")]


# Found in review round 1


def comparison_arguments(tmp_path, *extra):
    parser, _ = compare_versions_parser()
    return parser.parse_args(
        [
            "compare-versions",
            "--country-package",
            TEMPLATE,
            "--baseline-python",
            sys.executable,
            "--candidate-python",
            sys.executable,
            "--households",
            str(TEMPLATE_HOUSEHOLDS),
            "--years",
            "2022",
            "--output",
            str(tmp_path / "comparison"),
            *extra,
        ]
    )


def run_side_in_this_process(side_run):
    plan = json.loads(Path(side_run.plan_path).read_text())
    recorder.run_jobs(
        plan, [job["id"] for job in plan["jobs"]], side_run.record_directory
    )


def households_record(run):
    return {"kind": "households", "reform": None, "runs": {"home": run}}


def test_a_failure_on_both_sides_is_listed_as_not_compared(tmp_path):
    error = {"type": "SituationParsingError", "message": "unknown variable"}
    variable_error = {"type": "LookupError", "message": "no variable"}
    for side in ("baseline", "candidate"):
        recorder.write_record(
            tmp_path / side,
            "households-0",
            households_record(
                {"arrays": {}, "errors": {"rent|2022": variable_error}, "error": error}
            ),
        )
    comparison = compare.compare_records(tmp_path / "baseline", tmp_path / "candidate")
    assert comparison.counted == []
    assert [
        (difference.category, difference.key, difference.reason)
        for difference in comparison.failed_on_both_sides
    ] == [
        ("failed on both sides", "household", "same error"),
        ("failed on both sides", "rent|2022", "same error"),
    ]


def test_an_error_on_one_side_only_still_counts(tmp_path):
    error = {"type": "LookupError", "message": "no variable"}
    for side, errors in (("baseline", {"rent|2022": error}), ("candidate", {})):
        recorder.write_record(
            tmp_path / side,
            "households-0",
            households_record({"arrays": {}, "errors": errors, "error": None}),
        )
    comparison = compare.compare_records(tmp_path / "baseline", tmp_path / "candidate")
    assert [
        (difference.category, difference.reason) for difference in comparison.counted
    ] == [("calculation errors", "raised on the baseline only")]


def test_a_parameter_unreadable_on_one_or_both_sides_is_reported():
    unreadable = {
        "values": None,
        "uprating": None,
        "metadata": {"unreadable": {"type": "ValueError", "message": "removed"}},
    }
    readable = {"values": [["2020-01-01", 1]], "uprating": None, "metadata": {}}
    comparison = compare.Comparison()
    compare._compare_parameters(
        comparison,
        "systems: baseline",
        {"removed": unreadable, "changed": unreadable},
        {"removed": unreadable, "changed": readable},
    )
    assert sorted(
        (difference.key, difference.category, difference.reason)
        for difference in comparison.differences
    ) == [
        ("changed", "parameter values", "raised on the baseline only"),
        ("removed", "failed on both sides", "same error"),
    ]


def test_a_reform_with_a_misspelled_path_is_reported_as_failed_on_both_sides(
    tmp_path,
):
    reform_file = tmp_path / "misspelled.yaml"
    reform_file.write_text("parameters:\n  taxes.no_such_rate: 0.5\n")
    arguments = comparison_arguments(
        tmp_path,
        "--parts",
        "systems",
        "households",
        "--reform",
        str(reform_file),
    )
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 0
    output = tmp_path / "comparison"
    report = json.loads((output / "report.json").read_text())
    assert report["counted_differences"] == 0
    parts = {entry["part"] for entry in report["failed_on_both_sides"]}
    assert "systems: reform misspelled" in parts
    assert any(part.endswith(", misspelled") for part in parts)
    markdown = (output / "report.md").read_text()
    assert "failed on both sides" in markdown
    assert "**No differences**" not in markdown


def test_reformed_systems_are_recorded_one_at_a_time(monkeypatch):
    built = []
    alive_while_building = []

    def build_system(package, plan, changes):
        gc.collect()
        alive_while_building.append(sum(reference() is not None for reference in built))
        system = CountryTaxBenefitSystem()
        built.append(weakref.ref(system))
        return system

    monkeypatch.setattr(recorder._systems, "_system_under", build_system)
    plan = template_plan(
        [],
        reforms_by_name={
            name: {"parameters": {"taxes.income_tax_rate": 0.2}, "scale": {}}
            for name in ("first", "second", "third")
        },
    )
    record = recorder._run_systems(plan, importlib.import_module(TEMPLATE))
    assert sorted(record["reforms"]) == ["first", "second", "third"]
    assert all(entry["error"] is None for entry in record["reforms"].values())
    assert alive_while_building == [0, 0, 0]


def node_with_a_child_named_parent():
    return ParameterNode(
        "gov",
        data={
            "medicaid": {
                "parent": {
                    "in_effect": {"values": {"2020-01-01": True}},
                    "income_limit": {"values": {"2020-01-01": 100}},
                }
            },
            "tax": {
                "brackets": [
                    {
                        "threshold": {"values": {"2020-01-01": 0}},
                        "rate": {"values": {"2020-01-01": 0.1}},
                    }
                ]
            },
        },
    )


def test_parameter_paths_are_looked_up_among_a_nodes_children():
    root = node_with_a_child_named_parent()
    in_effect = recorder._parameter_at_path(root, "medicaid.parent.in_effect")
    assert (
        in_effect is root.children["medicaid"].children["parent"].children["in_effect"]
    )
    assert recorder._parameter_at_path(root, "tax[0].rate")("2021-01-01") == 0.1
    assert recorder._boolean_leaves(
        cast("TaxBenefitSystem", SimpleNamespace(parameters=root)), "medicaid.parent"
    ) == ["medicaid.parent.in_effect"]
    assert recorder.reform_changes(
        {"scale": {"medicaid.parent.income_limit": 2}}, root, [2025]
    ) == {"medicaid.parent.income_limit": {"2025": 200.0}}


def test_a_households_job_records_a_reform_it_cannot_build(tmp_path):
    job_id = "households--bad-scale"
    plan = template_plan(
        [{"id": job_id, "kind": "households", "reform": "bad_scale"}],
        reforms_by_name={
            "bad_scale": {"parameters": {}, "scale": {"taxes.no_such_rate": 2}}
        },
    )
    recorder.run_jobs(plan, [job_id], tmp_path)
    record = read_gzip_json(tmp_path / f"{job_id}.json.gz")
    assert record["runs"] == {}
    assert record["error"]["type"]


def test_malformed_yaml_inputs_are_usage_errors(tmp_path):
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("parameters: [unclosed\n")
    reform_arguments = comparison_arguments(tmp_path, "--reform", str(malformed))
    assert command.run_comparison(reform_arguments) == 2
    households_arguments = comparison_arguments(tmp_path)
    households_arguments.households = str(malformed)
    assert command.run_comparison(households_arguments) == 2


def test_a_folder_given_as_the_interpreter_exits_with_3(tmp_path):
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    arguments.baseline_python = str(tmp_path)
    assert command.run_comparison(arguments) == 3


def test_an_unexpected_error_exits_with_4(tmp_path, monkeypatch):
    def fail(*arguments):
        msg = "a fault in the comparison"
        raise RuntimeError(msg)

    monkeypatch.setattr(compare, "compare_records", fail)
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 4


def test_a_failed_run_removes_the_earlier_report(tmp_path):
    output = tmp_path / "comparison"
    output.mkdir()
    (output / command.OUTPUT_MARKER).write_text("")
    (output / "report.md").write_text("**No differences** in the compared values.")
    (output / "report.json").write_text("{}")
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    arguments.candidate_python = str(tmp_path / "no-such-python")
    assert command.run_comparison(arguments) == 3
    assert not (output / "report.md").exists()
    assert not (output / "report.json").exists()


def test_an_output_folder_the_command_did_not_write_is_left_alone(tmp_path):
    output = tmp_path / "comparison"
    (output / "baseline").mkdir(parents=True)
    (output / "baseline" / "notes.txt").write_text("someone else's file")
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 2
    assert (output / "baseline" / "notes.txt").exists()


def test_the_command_runs_again_into_its_own_output_folder(tmp_path):
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 0
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 0


def test_the_report_describes_only_the_parts_that_ran(tmp_path):
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 0
    markdown = (tmp_path / "comparison" / "report.md").read_text()
    assert "Population sample" not in markdown
    assert "Households:" not in markdown


def test_enum_export_columns_are_described_by_member_name():
    system = CountryTaxBenefitSystem()
    occupancy = system.variables["housing_occupancy_status"].possible_values
    codes = np.array([0, 2], dtype=np.int16)
    frame = pd.DataFrame(
        {"housing_occupancy_status__2022-01": codes, "salary__2022-01": [1.0, 2.0]}
    )
    descriptions = recorder.describe_export(frame, system)
    assert descriptions["housing_occupancy_status__2022-01"] == recorder.describe_array(
        EnumArray(codes, occupancy)
    )
    assert descriptions["salary__2022-01"] == describe([1.0, 2.0])


def test_an_enum_variable_has_no_weighted_total():
    occupancy = (
        CountryTaxBenefitSystem().variables["housing_occupancy_status"].possible_values
    )
    weights = np.array([1.0, 2.0])
    assert (
        recorder.weighted_total(EnumArray(np.array([0, 2]), occupancy), weights) is None
    )
    assert recorder.weighted_total(np.array([1.0, 3.0]), weights) == 7.0


def test_a_set_is_recorded_in_sorted_order():
    assert recorder.canonical({"beta", "alpha"}) == ["alpha", "beta"]


def test_household_ids_are_ordered_by_value_not_by_type():
    integer_key = recorder._household_order_key("seed", 7)
    assert recorder._household_order_key("seed", 7.0) == integer_key
    assert recorder._household_order_key("seed", np.int32(7)) == integer_key
    assert recorder._household_order_key("seed", np.float32(7.0)) == integer_key
    assert recorder._household_order_key("seed", 7.5) != integer_key


def test_a_clone_records_only_arrays_that_differ_from_the_first_simulation():
    from policyengine_core.simulations import Simulation

    simulation = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(),
        situation={
            "persons": {"earner": {"salary": {"2022-01": 3000}}},
            "households": {"home": {"parents": ["earner"], "rent": {"2022-01": 500}}},
        },
    )
    simulation.calculate("income_tax", "2022-01")
    clone = simulation.clone()
    clone.set_input("salary", "2022-01", np.array([3000.0], dtype=np.float32))
    clone.set_input("rent", "2022-01", np.array([700.0], dtype=np.float32))
    clone.calculate("basic_income", "2022-01")
    arrays = recorder.record_simulation_arrays(simulation, [clone])
    in_clone = {key.split("|", 1)[1] for key in arrays if key.startswith("clone:")}
    assert "rent|default|2022-01" in in_clone
    assert "basic_income|default|2022-01" in in_clone
    assert "salary|default|2022-01" not in in_clone
    assert "income_tax|default|2022-01" not in in_clone
    assert "root|income_tax|default|2022-01" in arrays


# Found in review round 2


def test_an_output_path_that_is_a_file_is_a_usage_error(tmp_path):
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    (tmp_path / "comparison").write_text("not a folder")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 2


def test_an_interpreter_that_cannot_be_run_exits_with_3(tmp_path):
    not_executable = tmp_path / "python"
    not_executable.write_text("")
    not_executable.chmod(0o644)
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    arguments.baseline_python = str(not_executable)
    assert command.run_comparison(arguments) == 3


def test_an_interpreter_named_in_the_current_folder_is_given_by_its_full_path(
    tmp_path, monkeypatch
):
    (tmp_path / "python-here").symlink_to(sys.executable)
    monkeypatch.chdir(tmp_path)
    python = environments.resolve_python(
        environments.SideEnvironment("baseline", "python-here", None),
        tmp_path,
        "3.13",
        which=lambda name: None,
    )
    assert python == str(Path.cwd() / "python-here")


def test_a_usage_error_removes_the_earlier_report(tmp_path):
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 0
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("parameters: [unclosed\n")
    arguments.reform = [str(malformed)]
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 2
    output = tmp_path / "comparison"
    assert not (output / "report.md").exists()
    assert not (output / "baseline").exists()


def test_a_folder_the_command_did_not_write_keeps_its_plan_and_report_files(
    tmp_path,
):
    output = tmp_path / "comparison"
    output.mkdir()
    (output / "plan-mine.json").write_text("{}")
    (output / "report.md").write_text("someone else's report")
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 2
    assert (output / "plan-mine.json").exists()
    assert (output / "report.md").read_text() == "someone else's report"


def template_simulation():
    from policyengine_core.simulations import Simulation

    return Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(),
        situation={
            "persons": {"earner": {"salary": {"2022-01": 3000}}},
            "households": {"home": {"parents": ["earner"]}},
        },
    )


def test_a_clone_array_stored_on_one_side_only_is_reported():
    recorded = {}
    for side, set_in_clone in (("baseline", True), ("candidate", False)):
        simulation = template_simulation()
        clone = simulation.clone()
        simulation.set_input("rent", "2022-01", np.array([500.0], dtype=np.float32))
        if set_in_clone:
            clone.set_input("rent", "2022-01", np.array([500.0], dtype=np.float32))
        recorded[side] = recorder.record_simulation_arrays(simulation, [clone])
    comparison = compare.Comparison()
    compare._add_array_differences(
        comparison, "households", recorded["baseline"], recorded["candidate"]
    )
    assert [difference.key for difference in comparison.counted] != []
    assert all(difference.key.startswith("clone:") for difference in comparison.counted)


def test_a_fast_cache_entry_equal_to_its_stored_array_is_not_recorded():
    simulation = template_simulation()
    clone = simulation.clone()
    simulation.calculate("income_tax", "2022-01")
    clone.calculate("income_tax", "2022-01")
    arrays = recorder.record_simulation_arrays(simulation, [clone])
    assert [key for key in arrays if "|fast cache|" in key] == []


def test_a_branch_records_the_arrays_it_calculates():
    simulation = template_simulation()
    branch = simulation.get_branch("higher_salary")
    branch.set_input("salary", "2022-01", np.array([4000.0], dtype=np.float32))
    branch.calculate("income_tax", "2022-01")
    arrays = recorder.record_simulation_arrays(simulation)
    branch_keys = [key for key in arrays if key.startswith("root/higher_salary|")]
    assert any("|income_tax|higher_salary|" in key for key in branch_keys)
    assert any("|salary|higher_salary|" in key for key in branch_keys)


def systems_record(current_law: dict, reform_changes: dict) -> dict:
    return {
        "baseline": {"parameters": current_law, "variables": {}},
        "reforms": {
            "rate_to_0_2": {
                "error": None,
                "parameters": {"changed": reform_changes, "removed": []},
                "variables": {"changed": {}, "removed": []},
            }
        },
        "switches": {},
    }


def test_reformed_systems_are_compared_by_their_values_not_by_what_they_change():
    def rate(value):
        return {
            "taxes.income_tax_rate": {
                "values": [["2015-01-01", value]],
                "uprating": None,
                "metadata": {},
            }
        }

    comparison = compare.Comparison()
    compare._compare_systems(
        comparison,
        systems_record(current_law=rate(0.15), reform_changes=rate(0.2)),
        systems_record(current_law=rate(0.2), reform_changes={}),
    )
    assert [difference.part for difference in comparison.counted] == [
        "systems: baseline"
    ]


def test_the_tests_part_on_its_own_is_a_usage_error(tmp_path):
    arguments = comparison_arguments(tmp_path, "--parts", "tests")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 2


def test_a_part_skipped_on_both_sides_is_named_instead_of_no_differences(
    tmp_path, monkeypatch
):
    from policyengine_core.country_template import Microsimulation

    monkeypatch.setattr(Microsimulation, "default_dataset", None)
    arguments = comparison_arguments(tmp_path, "--parts", "systems", "population")
    assert command.run_comparison(arguments, run_side=run_side_in_this_process) == 0
    output = tmp_path / "comparison"
    markdown = (output / "report.md").read_text()
    assert "**No differences**" not in markdown
    assert "from the default dataset" not in markdown
    report = json.loads((output / "report.json").read_text())
    assert [entry["part"] for entry in report["skipped"]] == ["population: current law"]


# Found in review round 3


def test_a_switch_on_path_with_no_true_false_parameter_is_reported():
    plan = template_plan([])
    plan["switch_on"] = ["taxes.income_tax_rate"]
    record = recorder._run_systems(plan, importlib.import_module(TEMPLATE))
    assert record["switches"]["taxes.income_tax_rate"]["error"]["type"] == (
        "LookupError"
    )


def test_a_fast_cache_entry_of_an_eternal_variable_is_not_recorded_twice():
    simulation = template_simulation()
    simulation.calculate("age", "2022-01")
    arrays = recorder.record_simulation_arrays(simulation)
    assert "root|birth|default|ETERNITY" in arrays
    assert [key for key in arrays if "|fast cache|" in key] == []


def test_an_interpreter_that_is_not_a_program_exits_with_3(tmp_path):
    not_a_program = tmp_path / "python"
    not_a_program.write_text("this is not a program\n")
    not_a_program.chmod(0o755)
    arguments = comparison_arguments(tmp_path, "--parts", "systems")
    arguments.baseline_python = str(not_a_program)
    assert command.run_comparison(arguments) == 3


def test_the_current_law_copy_is_recorded_under_its_own_label():
    from policyengine_core.country_template import Simulation

    simulation = Simulation(
        situation={
            "persons": {"earner": {"salary": {"2022-01": 3000}}},
            "households": {"home": {"parents": ["earner"]}},
        },
        reform={"taxes.income_tax_rate": {"2022-01-01.2022-12-31": 0.2}},
    )
    simulation.calculate("income_tax", "2022-01")
    simulation.baseline.calculate("income_tax", "2022-01")
    simulation.get_branch("adult_pay_rise")
    arrays = recorder.record_simulation_arrays(simulation)
    labels = {key.split("|")[0] for key in arrays}
    assert "root/baseline" in labels
    assert "root/adult_pay_rise/baseline" not in labels
