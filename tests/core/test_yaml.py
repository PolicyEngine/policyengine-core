import os
import subprocess
from pathlib import Path

import pytest

import policyengine_core.extension_template as openfisca_extension_template
from policyengine_core.tools.test_runner import run_tests
from tests.fixtures import yaml_tests

yaml_tests_dir = str(Path(yaml_tests.__file__).parent)
EXIT_OK = 0
EXIT_TESTSFAILED = 1


def run_yaml_test(tax_benefit_system, path, options=None):
    yaml_path = str(Path(yaml_tests_dir) / path)

    if options is None:
        options = {}

    result = run_tests(tax_benefit_system, yaml_path, options)
    return result


def test_success(tax_benefit_system):
    assert run_yaml_test(tax_benefit_system, "test_success.yml") == EXIT_OK


def test_fail(tax_benefit_system):
    assert run_yaml_test(tax_benefit_system, "test_failure.yaml") == EXIT_TESTSFAILED


def test_relative_error_margin_success(tax_benefit_system):
    assert (
        run_yaml_test(tax_benefit_system, "test_relative_error_margin.yaml") == EXIT_OK
    )


def test_relative_error_margin_fail(tax_benefit_system):
    assert (
        run_yaml_test(tax_benefit_system, "failing_test_relative_error_margin.yaml")
        == EXIT_TESTSFAILED
    )


def test_absolute_error_margin_success(tax_benefit_system):
    assert (
        run_yaml_test(tax_benefit_system, "test_absolute_error_margin.yaml") == EXIT_OK
    )


def test_absolute_error_margin_fail(tax_benefit_system):
    assert (
        run_yaml_test(tax_benefit_system, "failing_test_absolute_error_margin.yaml")
        == EXIT_TESTSFAILED
    )


def test_run_tests_from_directory(tax_benefit_system):
    dir_path = str(Path(yaml_tests_dir) / "directory")
    assert run_yaml_test(tax_benefit_system, dir_path) == EXIT_OK


def test_with_reform(tax_benefit_system):
    assert run_yaml_test(tax_benefit_system, "test_with_reform.yaml") == EXIT_OK


def test_with_extension(tax_benefit_system):
    assert run_yaml_test(tax_benefit_system, "test_with_extension.yaml") == EXIT_OK


def test_with_anchors(tax_benefit_system):
    assert run_yaml_test(tax_benefit_system, "test_with_anchors.yaml") == EXIT_OK


def test_run_tests_from_directory_fail(tax_benefit_system):
    assert run_yaml_test(tax_benefit_system, yaml_tests_dir) == EXIT_TESTSFAILED


def test_name_filter(tax_benefit_system):
    assert (
        run_yaml_test(
            tax_benefit_system,
            yaml_tests_dir,
            options={"name_filter": "success"},
        )
        == EXIT_OK
    )


def test_shell_script():
    yaml_path = str(Path(yaml_tests_dir) / "test_success.yml")
    command = [
        "policyengine-core",
        "test",
        yaml_path,
        "-c",
        "policyengine_core.country_template",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    assert result.returncode == EXIT_OK, result.stdout + result.stderr


def test_failing_shell_script():
    yaml_path = str(Path(yaml_tests_dir) / "test_failure.yaml")
    command = [
        "policyengine-core",
        "test",
        yaml_path,
        "-c",
        "openfisca_dummy_country",
    ]
    with Path(os.devnull).open("wb") as devnull:
        with pytest.raises(subprocess.CalledProcessError):
            subprocess.check_call(command, stdout=devnull, stderr=devnull)


def test_shell_script_with_extension():
    tests_dir = str(Path(openfisca_extension_template.__path__[0]) / "tests")
    command = [
        "policyengine-core",
        "test",
        tests_dir,
        "-c",
        "policyengine_core.country_template",
        "-e",
        "policyengine_core.extension_template",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    assert result.returncode == EXIT_OK, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("flags", "age", "failure"),
    [
        pytest.param([], 40, "salary", id="unfiltered"),
        pytest.param(["--ignore-variables", "salary"], 40, None, id="ignore-salary"),
        pytest.param(["--only-variables", "age"], 40, None, id="only-age"),
        pytest.param(["--ignore-variables", "age"], 40, "salary", id="keep-salary"),
        pytest.param(["--only-variables", "salary"], 40, "salary", id="only-salary"),
        pytest.param(
            ["--ignore-variables", "salary"], 41, "age", id="ignore-salary-check-age"
        ),
        pytest.param(["--only-variables", "age"], 41, "age", id="only-age-mismatch"),
    ],
)
def test_cli_variable_filters(tmp_path, flags, age, failure):
    yaml_path = tmp_path / "filters.yaml"
    yaml_path.write_text(
        "period: 2017-01\n"
        "input: {salary: 12, age: 40}\n"
        f"output: {{salary: 13, age: {age}}}\n",
        encoding="utf-8",
    )
    command = [
        "policyengine-core",
        "test",
        str(yaml_path),
        "-c",
        "policyengine_core.country_template",
        *flags,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    expected_exit = EXIT_TESTSFAILED if failure else EXIT_OK
    assert result.returncode == expected_exit, result.stdout + result.stderr
    if failure:
        assert f"{failure}@2017-01" in result.stdout
