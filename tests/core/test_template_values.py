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
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template.variables.housing import (
    HousingOccupancyStatus,
)
from policyengine_core.enums import Enum, EnumArray

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "template_values.py"
# The part of the script that exports the two versions and installs them.
PART_PATH = SCRIPT_PATH.with_name("_template_values_environments.py")

HOUSEHOLD_PERIODS = {"2015-11", "2015-12", "2016-12", "2017-01", "2016", "2017"}
DATASET_PERIODS = {"2022-01", "2022"}
VARIABLES_ADDED_BY_REFORM = {
    "add_dynamic_variable": {"goes_to_school"},
    "add_new_tax": {"has_car", "new_tax"},
    "flat_social_security_contribution": set(),
    "modify_social_security_taxation": set(),
    "removal_basic_income": set(),
    "parameter_reform": set(),
}


class Colour(Enum):
    red = "Red"
    blue = "Blue"


def load_template_values_script():
    assert SCRIPT_PATH.is_file(), f"{SCRIPT_PATH} does not exist"
    spec = importlib.util.spec_from_file_location("template_values", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@functools.cache
def calculated_document():
    return load_template_values_script().calculate_template_values()


def document_with(values):
    return {"format": 1, "versions": {}, "values": values}


def float32_entry(*numbers):
    return {"dtype": "float32", "values": [float(np.float32(n)) for n in numbers]}


def git_repository(directory):
    """Make a git repository in ``directory``; return a function running git in it."""
    directory.mkdir()

    def git(*arguments):
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                *list(arguments),
            ],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "--quiet")
    return git


def files_in(directory):
    return sorted(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file()
    )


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


def test_negative_zero_differs_from_zero():
    template_values = load_template_values_script()

    differences = template_values.compare_documents(
        document_with(
            {"couple/salary/2017-01": {"dtype": "float32", "values": [-0.0]}}
        ),
        document_with({"couple/salary/2017-01": {"dtype": "float32", "values": [0.0]}}),
    )

    assert [difference.key for difference in differences] == ["couple/salary/2017-01"]


def test_a_result_that_cannot_be_written_stops_the_run_naming_its_entry():
    template_values = load_template_values_script()

    class SimulationWithUnwritableResult:
        tax_benefit_system = SimpleNamespace(variables={"salary": None})

        def calculate(self, *args, **kwargs):
            return object()

    assert hasattr(template_values, "CommandError"), "CommandError is missing"
    with pytest.raises(template_values.CommandError, match="couple/salary/2017-01"):
        template_values.record_scenario(
            {}, "couple", SimulationWithUnwritableResult, ["2017-01"]
        )


def test_a_failed_calculation_is_recorded_by_its_error_type():
    template_values = load_template_values_script()

    class SimulationThatRefuses:
        def calculate(self, *args, **kwargs):
            msg = "refused"
            raise ValueError(msg)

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
        msg = "refused"
        raise KeyError(msg)

    template_values.record_scenario(
        values, "couple", build_simulation_that_fails, ["2017-01"]
    )

    assert values == {"couple/(construction)": {"error": "KeyError"}}


def test_enum_values_are_written_as_names_with_their_storage_type():
    template_values = load_template_values_script()
    array = EnumArray(np.array([1, 0], dtype=np.int16), Colour)

    entry = template_values.encode_values(array)

    assert entry == {"dtype": "enum int16", "values": ["blue", "red"]}


def test_a_change_of_enum_storage_type_is_reported():
    template_values = load_template_values_script()
    before = template_values.encode_values(
        EnumArray(np.array([1], dtype=np.int16), Colour)
    )
    after = template_values.encode_values(
        EnumArray(np.array([1], dtype=np.int64), Colour)
    )

    differences = template_values.compare_documents(
        document_with({"couple/colour/2017-01": before}),
        document_with({"couple/colour/2017-01": after}),
    )

    assert [difference.key for difference in differences] == ["couple/colour/2017-01"]


def test_enum_codes_that_name_no_item_are_written_as_codes():
    template_values = load_template_values_script()
    array = EnumArray(np.array([12, 24, 0], dtype=np.int16), Colour)

    entry = template_values.encode_values(array)

    assert entry["values"] == ["(code 12)", "(code 24)", "red"]


def test_calculated_enum_results_are_written_as_names():
    entry = calculated_document()["values"]["housing/housing_occupancy_status/2017-01"]

    assert entry["dtype"].startswith("enum ")
    assert set(entry["values"]) <= {item.name for item in HousingOccupancyStatus}


def test_branch_scenarios_read_their_own_salary_input():
    values = calculated_document()["values"]

    # Only the values: how core stores them may change.
    assert values["couple_branch/salary/2017-01"]["values"] == [5000, 2500]
    assert values["couple_after_branch/salary/2017-01"]["values"] == [4000, 2500]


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
    repository = tmp_path / "repository"
    git = git_repository(repository)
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

    template_values.export_working_tree(repository, destination)

    assert files_in(destination) == [".gitignore", "changed.txt", "new.txt"]
    assert (destination / "changed.txt").read_text() == "not committed"


def test_a_base_commit_is_exported_as_committed(tmp_path):
    template_values = load_template_values_script()
    export_commit = getattr(template_values, "export_commit", None)
    assert export_commit is not None, "export_commit is missing"
    repository = tmp_path / "repository"
    git = git_repository(repository)
    (repository / "changed.txt").write_text("committed")
    git("add", ".")
    git("commit", "--quiet", "-m", "first")
    (repository / "changed.txt").write_text("not committed")
    (repository / "new.txt").write_text("untracked")
    destination = tmp_path / "copy"

    commit = export_commit(repository, "HEAD", destination)

    assert commit == git("rev-parse", "HEAD")
    assert files_in(destination) == ["changed.txt"]
    assert (destination / "changed.txt").read_text() == "committed"


def test_an_unknown_base_is_reported_with_its_name(tmp_path):
    template_values = load_template_values_script()
    export_commit = getattr(template_values, "export_commit", None)
    assert export_commit is not None, "export_commit is missing"
    repository = tmp_path / "repository"
    git = git_repository(repository)
    (repository / "file.txt").write_text("committed")
    git("add", ".")
    git("commit", "--quiet", "-m", "first")

    assert hasattr(template_values, "CommandError"), "CommandError is missing"
    with pytest.raises(template_values.CommandError, match="no-such-ref"):
        export_commit(repository, "no-such-ref", tmp_path / "copy")


def test_the_base_is_pinned_to_every_package_except_core():
    template_values = load_template_values_script()
    constraints_from_freeze = getattr(template_values, "constraints_from_freeze", None)
    assert constraints_from_freeze is not None, "constraints_from_freeze is missing"
    freeze = (
        "numpy==2.5.5\n"
        "policyengine-core @ file:///tmp/working-tree-source\n"
        "policyengine_core==3.43.0\n"
        "-e file:///tmp/other\n"
        "pandas==2.3.0\n"
        "\n"
    )

    assert constraints_from_freeze(freeze) == "numpy==2.5.5\npandas==2.3.0\n"


def test_a_failure_exits_with_2_so_it_is_not_read_as_a_difference(tmp_path, capsys):
    template_values = load_template_values_script()
    missing = tmp_path / "missing.json"
    other_format = tmp_path / "other-format.json"
    other_format.write_text(json.dumps({"format": 99, "values": {}}))

    assert template_values.main(["compare", str(missing), str(missing)]) == 2
    assert "missing.json" in capsys.readouterr().err
    assert template_values.main(["compare", str(other_format), str(other_format)]) == 2
    assert "format 99" in capsys.readouterr().err


def test_an_output_folder_that_cannot_be_made_fails_before_any_install(tmp_path):
    template_values = load_template_values_script()
    prepare_output_directory = getattr(
        template_values, "prepare_output_directory", None
    )
    assert prepare_output_directory is not None, "prepare_output_directory is missing"
    existing_file = tmp_path / "report"
    existing_file.write_text("not a folder")

    assert hasattr(template_values, "CommandError"), "CommandError is missing"
    with pytest.raises(template_values.CommandError, match="report"):
        prepare_output_directory(existing_file)


def test_every_failure_of_run_exits_with_2(monkeypatch, capsys):
    template_values = load_template_values_script()

    def run_that_fails_in_git(base, output_directory):
        raise subprocess.CalledProcessError(128, ["git", "archive"], stderr=b"broken")

    def run_that_fails_on_disk(base, output_directory):
        msg = "no access to the output folder"
        raise PermissionError(msg)

    monkeypatch.setattr(template_values, "run", run_that_fails_in_git)
    assert template_values.main(["run"]) == 2
    assert "git" in capsys.readouterr().err
    monkeypatch.setattr(template_values, "run", run_that_fails_on_disk)
    assert template_values.main(["run"]) == 2
    assert "no access" in capsys.readouterr().err


def test_the_working_tree_label_says_whether_it_has_uncommitted_changes(tmp_path):
    template_values = load_template_values_script()
    working_tree_label = getattr(template_values, "working_tree_label", None)
    assert working_tree_label is not None, "working_tree_label is missing"
    repository = tmp_path / "repository"
    git = git_repository(repository)
    (repository / "file.txt").write_text("committed")
    git("add", ".")
    git("commit", "--quiet", "-m", "first")
    head = git("rev-parse", "HEAD")

    assert working_tree_label(repository) == head
    (repository / "file.txt").write_text("not committed")
    assert working_tree_label(repository) == f"{head} with uncommitted changes"


def test_a_base_that_refuses_the_pins_is_installed_with_its_own_versions(tmp_path):
    template_values = load_template_values_script()
    install_base = getattr(template_values, "install_base", None)
    assert install_base is not None, "install_base is missing"
    attempts = []

    def install(source, environment, constraints):
        attempts.append(constraints)
        environment.mkdir()
        if constraints is not None:
            msg = "pytest==9.2.0 conflicts with pytest<9"
            raise template_values.CommandError(msg)
        return environment / "bin" / "python"

    constraints = tmp_path / "constraints.txt"
    python, pinned = install_base(
        install, tmp_path / "source", tmp_path / "environment", constraints
    )

    assert attempts == [constraints, None]
    assert pinned is False
    assert python == tmp_path / "environment" / "bin" / "python"


def test_a_base_that_accepts_the_pins_is_installed_once(tmp_path):
    template_values = load_template_values_script()
    install_base = getattr(template_values, "install_base", None)
    assert install_base is not None, "install_base is missing"
    attempts = []

    def install(source, environment, constraints):
        attempts.append(constraints)
        return environment / "bin" / "python"

    constraints = tmp_path / "constraints.txt"
    _, pinned = install_base(
        install, tmp_path / "source", tmp_path / "environment", constraints
    )

    assert attempts == [constraints]
    assert pinned is True


def test_the_report_lists_packages_whose_versions_differ():
    template_values = load_template_values_script()
    package_version_differences = getattr(
        template_values, "package_version_differences", None
    )
    assert package_version_differences is not None, (
        "package_version_differences is missing"
    )
    base_freeze = "numpy==2.4.0\npandas==2.3.0\npytest==8.4.2\n"
    working_tree_freeze = (
        "numpy==2.5.5\npandas==2.3.0\npytest==9.2.0\nnew-package==1.0\n"
    )

    assert package_version_differences(base_freeze, working_tree_freeze) == [
        "new-package: (none) -> 1.0",
        "numpy: 2.4.0 -> 2.5.5",
        "pytest: 8.4.2 -> 9.2.0",
    ]


def test_a_failure_to_import_core_exits_with_2(monkeypatch, capsys):
    template_values = load_template_values_script()

    def calculate_without_core():
        msg = "No module named 'policyengine_core'"
        raise ImportError(msg)

    monkeypatch.setattr(
        template_values, "calculate_template_values", calculate_without_core
    )

    assert template_values.main(["write", "values.json"]) == 2
    assert "policyengine_core" in capsys.readouterr().err


def test_script_runs_with_its_part_from_its_folder(tmp_path):
    """Run as ``run`` runs it: a copy, as a program, with ``python -I``.

    ``-I`` keeps the script's own folder off the import path, so the script
    has to load its part from that folder itself.
    """
    assert PART_PATH.is_file(), f"{PART_PATH} does not exist"
    folder = tmp_path / "scripts"
    folder.mkdir()
    shutil.copy(SCRIPT_PATH, folder / SCRIPT_PATH.name)
    shutil.copy(PART_PATH, folder / PART_PATH.name)
    values = json.dumps(document_with({"couple/salary/2017-01": float32_entry(1)}))
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    before_path.write_text(values)
    after_path.write_text(values)

    result = subprocess.run(
        [
            sys.executable,
            "-I",
            str(folder / SCRIPT_PATH.name),
            "compare",
            str(before_path),
            str(after_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "No calculated value differs." in result.stdout
