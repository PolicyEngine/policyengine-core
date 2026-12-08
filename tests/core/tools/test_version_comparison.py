"""Tests for ``policyengine-core compare-versions`` on core's country template."""

import argparse
import gzip
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.parameters import Parameter, ParameterScale
from policyengine_core.scripts.policyengine_command import get_parser
from policyengine_core.tools._version_comparison import (
    command,
    compare,
    environments,
    households,
    recorder,
    reforms,
)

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
            raise ValueError("this parameter has been removed")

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
    assert run["error"] is None and run["errors"] == {}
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
    monkeypatch.setattr(recorder, "_population_samples", {})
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


# Environments


def test_install_builds_a_fresh_environment_with_uv(tmp_path):
    commands = []

    def record_command(arguments, **kwargs):
        commands.append(arguments)
        return subprocess.CompletedProcess(arguments, 0, "", "")

    python = environments.resolve_python(
        "baseline",
        python=None,
        install=["policyengine-core==3.43.0", "policyengine-us==2.178.0"],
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
            "candidate",
            python=None,
            install=["policyengine-core"],
            workdir=tmp_path,
            python_version="3.13",
            which=lambda name: None,
        )


def test_an_existing_python_is_used_as_given(tmp_path):
    assert (
        environments.resolve_python(
            "baseline",
            python=sys.executable,
            install=None,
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

    def run_side(side, python, plan_path, record_directory, workers, log_directory):
        plan = json.loads(Path(plan_path).read_text())
        job_ids = [job["id"] for job in plan["jobs"]]
        with monkeypatch.context() as patch:
            if side == "candidate":
                patch.setattr(
                    CountryTaxBenefitSystem, "__init__", init_with_a_higher_rate
                )
            recorder.run_jobs(plan, job_ids, record_directory)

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
