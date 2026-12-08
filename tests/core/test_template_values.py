"""The template-values command (``scripts/template_values.py``).

The command calculates a fixed set of variables on the country template under
one version of core, writes the values exactly, and compares two such files.
These tests check the command itself. None of them depends on today's
calculated values, so a change that alters a value does not fail them; the
command, run against a base version, is what shows such a change.
"""

import functools
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from policyengine_core.country_template import CountryTaxBenefitSystem

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "template_values.py"

HOUSEHOLD_PERIODS = {"2015-11", "2015-12", "2016-12", "2017-01", "2016", "2017"}
DATASET_PERIODS = {"2022-01", "2022"}
VARIABLES_ADDED_BY_REFORM = {
    "add_dynamic_variable": {"goes_to_school"},
    "add_new_tax": {"has_car", "new_tax"},
    "flat_social_security_contribution": set(),
    "modify_social_security_taxation": set(),
    "removal_basic_income": set(),
}


def load_template_values_script():
    assert SCRIPT_PATH.is_file(), f"{SCRIPT_PATH} does not exist"
    spec = importlib.util.spec_from_file_location("template_values", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=None)
def calculated_document():
    return load_template_values_script().calculate_template_values()


def document_with(values):
    return {"format": 1, "versions": {}, "values": values}


def float32_entry(*numbers):
    return {"dtype": "float32", "values": [float(np.float32(n)) for n in numbers]}


def test_float_values_are_written_exactly():
    template_values = load_template_values_script()
    array = np.array([0.1, 1 / 3], dtype=np.float32)

    entry = template_values.encode_values(array)

    assert entry == {
        "dtype": "float32",
        "values": [float(np.float32(0.1)), float(np.float32(1 / 3))],
    }


def test_text_stored_as_bytes_is_written_as_text():
    template_values = load_template_values_script()
    array = np.array([b"75001", b""], dtype="S5")

    entry = template_values.encode_values(array)

    assert entry == {"dtype": "|S5", "values": ["75001", ""]}


def test_identical_values_show_no_difference():
    template_values = load_template_values_script()
    values = {"couple/salary/2017-01": float32_entry(4000, 2500)}

    differences = template_values.compare_documents(
        document_with(values), document_with(json.loads(json.dumps(values)))
    )

    assert differences == []


def test_a_change_in_the_last_bit_of_a_float_is_reported():
    template_values = load_template_values_script()
    one = np.float32(1)
    next_after_one = np.nextafter(one, np.float32(2))
    before = {"couple/income_tax/2017-01": float32_entry(one)}
    after = {
        "couple/income_tax/2017-01": {
            "dtype": "float32",
            "values": [float(next_after_one)],
        }
    }

    differences = template_values.compare_documents(
        document_with(before), document_with(after)
    )

    assert [difference.key for difference in differences] == [
        "couple/income_tax/2017-01"
    ]
    assert differences[0].before == before["couple/income_tax/2017-01"]
    assert differences[0].after == after["couple/income_tax/2017-01"]


def test_a_change_of_stored_type_is_reported():
    template_values = load_template_values_script()
    before = {"couple/salary/2017-01": {"dtype": "float32", "values": [1.0]}}
    after = {"couple/salary/2017-01": {"dtype": "float64", "values": [1.0]}}

    differences = template_values.compare_documents(
        document_with(before), document_with(after)
    )

    assert [difference.key for difference in differences] == ["couple/salary/2017-01"]


def test_an_entry_on_one_side_only_is_reported():
    template_values = load_template_values_script()
    shared = {"couple/salary/2017-01": float32_entry(4000, 2500)}
    added = {**shared, "couple/new_variable/2017-01": float32_entry(1)}

    differences = template_values.compare_documents(
        document_with(shared), document_with(added)
    )

    assert len(differences) == 1
    assert differences[0].key == "couple/new_variable/2017-01"
    assert differences[0].before is None
    assert differences[0].after == float32_entry(1)


def test_an_unchanged_nan_is_not_a_difference():
    template_values = load_template_values_script()
    values = {"couple/salary/2017-01": {"dtype": "float32", "values": [float("nan")]}}

    differences = template_values.compare_documents(
        document_with(values), document_with(json.loads(json.dumps(values)))
    )

    assert differences == []


def test_a_failed_calculation_is_recorded_by_its_error_type():
    template_values = load_template_values_script()

    class SimulationThatRefuses:
        def calculate(self, *args, **kwargs):
            raise ValueError("refused")

    entry = template_values.calculate_entry(
        SimulationThatRefuses(), "salary", "2017-01"
    )

    assert entry == {"error": "ValueError"}


def test_values_cover_every_variable_period_and_scenario():
    template_variables = set(CountryTaxBenefitSystem().variables)

    def keys(scenario, variables, periods):
        return {
            f"{scenario}/{variable}/{period}"
            for variable in variables
            for period in periods
        }

    expected_keys = set()
    for scenario in [
        "single",
        "couple",
        "housing",
        "couple_branch",
        "couple_after_branch",
    ]:
        expected_keys |= keys(scenario, template_variables, HOUSEHOLD_PERIODS)
    expected_keys |= keys("dataset", template_variables, DATASET_PERIODS)
    for reform, added_variables in VARIABLES_ADDED_BY_REFORM.items():
        expected_keys |= keys(
            f"couple_{reform}", template_variables | added_variables, HOUSEHOLD_PERIODS
        )
    written_keys = set(calculated_document()["values"])

    assert expected_keys <= written_keys
    # A reform passed to Simulation is recorded either as every variable for
    # every period or, when its simulation cannot be built, as one entry
    # naming the error.
    for reform, added_variables in VARIABLES_ADDED_BY_REFORM.items():
        scenario = f"couple_{reform}_passed_to_simulation"
        scenario_keys = {key for key in written_keys if key.startswith(f"{scenario}/")}
        assert scenario_keys in (
            keys(scenario, template_variables | added_variables, HOUSEHOLD_PERIODS),
            {f"{scenario}/(construction)"},
        )
        written_keys -= scenario_keys
    assert written_keys == expected_keys


def test_a_simulation_that_cannot_be_built_is_recorded_by_its_error_type():
    template_values = load_template_values_script()
    values = {}

    def build_simulation_that_fails():
        raise KeyError("refused")

    template_values.record_scenario(
        values, "couple", build_simulation_that_fails, ["2017-01"]
    )

    assert values == {"couple/(construction)": {"error": "KeyError"}}


def test_enum_values_are_written_as_names():
    entry = calculated_document()["values"]["housing/housing_occupancy_status/2017-01"]

    assert entry == {"dtype": "enum", "values": ["tenant"]}


def test_branch_scenarios_read_their_own_salary_input():
    values = calculated_document()["values"]

    assert values["couple_branch/salary/2017-01"] == float32_entry(5000, 2500)
    assert values["couple_after_branch/salary/2017-01"] == float32_entry(4000, 2500)


def test_two_runs_write_the_same_values():
    template_values = load_template_values_script()

    second_run = template_values.calculate_template_values()

    assert template_values.compare_documents(calculated_document(), second_run) == []


def test_write_and_compare_commands(tmp_path, capsys):
    template_values = load_template_values_script()
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"

    assert template_values.main(["write", str(before_path)]) == 0
    assert template_values.main(["compare", str(before_path), str(before_path)]) == 0

    document = json.loads(before_path.read_text())
    document["values"]["couple/salary/2017-01"] = float32_entry(4001, 2500)
    after_path.write_text(json.dumps(document))
    capsys.readouterr()

    assert template_values.main(["compare", str(before_path), str(after_path)]) == 1
    report = capsys.readouterr().out
    assert "couple/salary/2017-01" in report
    assert "4000.0" in report
    assert "4001.0" in report


def test_the_working_tree_is_copied_as_it_is_on_disk(tmp_path):
    # Installing from a fresh copy keeps uv from reusing a build of an earlier
    # state of the same folder.
    template_values = load_template_values_script()
    export_working_tree = getattr(template_values, "export_working_tree", None)
    assert export_working_tree is not None, "export_working_tree is missing"
    repository = tmp_path / "repository"
    repository.mkdir()

    def git(*arguments):
        subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
            + list(arguments),
            cwd=repository,
            check=True,
            capture_output=True,
        )

    git("init", "--quiet")
    (repository / ".gitignore").write_text("ignored.txt\n")
    (repository / "changed.txt").write_text("committed")
    (repository / "deleted.txt").write_text("committed")
    git("add", ".")
    git("commit", "--quiet", "-m", "first")
    (repository / "changed.txt").write_text("not committed")
    (repository / "deleted.txt").unlink()
    (repository / "new.txt").write_text("untracked")
    (repository / "ignored.txt").write_text("ignored")
    destination = tmp_path / "copy"

    export_working_tree(repository, destination)

    copied = sorted(
        str(path.relative_to(destination))
        for path in destination.rglob("*")
        if path.is_file()
    )
    assert copied == [".gitignore", "changed.txt", "new.txt"]
    assert (destination / "changed.txt").read_text() == "not committed"
