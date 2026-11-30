"""The PolicyEngineUSMain job blames Core only for the tests Core breaks.

It runs policyengine-us main's listed tests with the Core release and then
with the Core under test (.github/country_main_tests.py). These tests check
the run's exit handling on real pytest runs, the comparison on synthetic
JUnit reports, the file selection, the list, and the job's steps.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "country_main_tests.py"
LIST = ROOT / ".github" / "requirements" / "policyengine-us-main-tests.txt"
WORKFLOW = ROOT / ".github" / "workflows" / "pr.yaml"
SPEC = importlib.util.spec_from_file_location("country_main_tests", SCRIPT)
country = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(country)


def junit(path, cases):
    """Write a JUnit report of (classname, name, outcome) cases."""
    body = ""
    for classname, name, outcome in cases:
        child = {
            "passed": "",
            "failed": '<failure message="assert"/>',
            "error": '<error message="teardown"/>',
            "skipped": '<skipped message="skip"/>',
            "uncollected": '<error message="collection failure"/>',
        }[outcome]
        body += f'<testcase classname="{classname}" name="{name}">{child}</testcase>'
    path.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>")
    return path


def test_outcomes_count_a_failure_in_any_entry_of_a_test(tmp_path):
    report = junit(
        tmp_path / "r.xml",
        [
            ("a.test_x", "test_pass", "passed"),
            ("a.test_x", "test_fail", "failed"),
            ("a.test_x", "test_skip", "skipped"),
            ("a.test_x.TestCase", "runTest", "passed"),
            ("a.test_x.TestCase", "runTest", "error"),
        ],
    )
    assert country.outcomes(report) == {
        "a.test_x::test_pass": "passed",
        "a.test_x::test_fail": "failed",
        "a.test_x::test_skip": "skipped",
        "a.test_x.TestCase::runTest": "failed",
    }


def test_compare_sorts_this_cores_failures_and_absences():
    released = {
        "t::a": "passed",
        "t::b": "failed",
        "t::c": "skipped",
        "t::gone": "passed",
        "t::skipped_gone": "skipped",
        "::m.test_x": "failed",  # m/test_x.py did not collect
    }
    candidate = {
        "t::a": "failed",  # this Core breaks it
        "t::b": "failed",  # fails with both Cores
        "t::c": "failed",  # skipped before, fails now
        "t::d": "failed",  # absent before, such as a new collection error
        "t::e": "passed",
        "m.test_x::test_y": "failed",  # no release result to compare
    }
    assert country.compare(released, candidate, {"m.test_x"}) == {
        "broken": ["t::a", "t::c", "t::d"],
        "missing": ["t::gone"],
        "unsure": ["m.test_x::test_y"],
        "both": ["t::b"],
    }


@pytest.mark.parametrize(
    "released_cases, candidate_cases, status, message",
    [
        (
            [("t", "a", "passed")],
            [("t", "a", "failed")],
            1,
            "::error::This Core breaks t::a",
        ),
        (
            [("t", "a", "failed")],
            [("t", "a", "failed")],
            0,
            "::warning::Fails with both Cores: t::a",
        ),
        ([("t", "a", "passed")], [("t", "a", "passed")], 0, "No test fails"),
        (
            [("t", "a", "passed"), ("t", "b", "passed")],
            [("t", "a", "passed"), ("t", "b", "skipped")],
            0,
            "With this Core: 1 passed, 0 failed, 1 skipped",
        ),
        (
            [("t", "a", "passed"), ("t", "b", "passed")],
            [("t", "a", "passed")],
            1,
            "::error::Passed with the Core release but did not run: t::b",
        ),
        (
            [("t", "a", "passed")],
            [],
            1,
            "::error::This Core's run recorded no tests.",
        ),
        (
            None,
            [("t", "a", "passed")],
            1,
            "::error::The Core release's run wrote no JUnit report.",
        ),
        (
            [("t", "a", "passed")],
            None,
            1,
            "::error::This Core's run wrote no JUnit report.",
        ),
        (
            [("", "t.test_b", "uncollected"), ("t.test_a", "test_x", "passed")],
            [("t.test_a", "test_x", "passed"), ("t.test_b", "test_y", "failed")],
            0,
            "the Core release could not collect its file: t.test_b::test_y",
        ),
        (
            [("", "t.test_b", "uncollected"), ("t.test_a", "test_x", "passed")],
            [("", "t.test_b", "uncollected"), ("t.test_a", "test_x", "passed")],
            0,
            "::warning::Fails with both Cores: ::t.test_b",
        ),
    ],
    ids=[
        "broken",
        "fails-with-both",
        "passes",
        "skipped",
        "missing",
        "no-tests",
        "no-release-report",
        "no-report",
        "release-could-not-collect",
        "neither-could-collect",
    ],
)
def test_compare_passes_only_when_every_test_ran_and_none_broke(
    tmp_path, capsys, released_cases, candidate_cases, status, message
):
    released = tmp_path / "released.xml"
    candidate = tmp_path / "candidate.xml"
    if released_cases is not None:
        junit(released, released_cases)
    if candidate_cases is not None:
        junit(candidate, candidate_cases)
    summary = tmp_path / "summary.md"
    assert (
        country.main(
            ["compare", str(released), str(candidate), "--summary", str(summary)]
        )
        == status
    )
    assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    "files, status",
    [
        ({"test_ok.py": "def test_ok():\n    pass\n"}, 0),
        ({"test_bad.py": "def test_bad():\n    assert False\n"}, 0),
        (
            {
                "test_ok.py": "def test_ok():\n    pass\n",
                "test_broken.py": "import a_module_that_does_not_exist\n",
            },
            0,
        ),
        ({"test_empty.py": ""}, 5),
        ({"test_stop.py": "def test_stop():\n    raise KeyboardInterrupt\n"}, 2),
    ],
    ids=["passes", "fails", "collection-error", "no-tests", "interrupted"],
)
def test_run_fails_unless_pytest_ran_every_test(
    tmp_path, monkeypatch, capsys, files, status
):
    # The job's command, without the Hypothesis seed or its uv environment.
    pytest_command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "--continue-on-collection-errors",
    ]
    assert set(pytest_command[3:]) < set(country.PYTEST)
    assert "--hypothesis-seed=0" in country.PYTEST
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    (tmp_path / "selected.txt").write_text("\n".join(files) + "\n")
    assert country.run_tests("selected.txt", "report.xml", pytest_command) == status
    output = capsys.readouterr().out
    assert ("::error::pytest exited" in output) == bool(status)
    # pytest writes its report even when it stops early.
    assert (tmp_path / "report.xml").exists()
    if "test_broken.py" in files:
        assert country.collection_errors("report.xml") == {"test_broken"}
        assert country.outcomes("report.xml")["test_ok::test_ok"] == "passed"


def test_select_skips_files_the_checkout_lacks(tmp_path, capsys):
    repo = tmp_path / "policyengine-us"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_kept.py").write_text("")
    listing = tmp_path / "list.txt"
    listing.write_text(
        "# comment\n\ntests/test_kept.py  # trailing comment\ntests/test_gone.py\n"
        "deselect tests/test_kept.py::test_slow  # downloads data\n"
        "deselect tests/test_gone.py::test_other\n"
    )
    assert country.select(listing, repo) == (
        ["tests/test_kept.py", "--deselect=tests/test_kept.py::test_slow"],
        ["tests/test_gone.py"],
    )
    assert country.main(["select", str(listing), str(repo)]) == 0
    captured = capsys.readouterr()
    assert captured.out == (
        "tests/test_kept.py\n--deselect=tests/test_kept.py::test_slow\n"
    )
    assert "::warning::policyengine-us main has no tests/test_gone.py" in captured.err
    listing.write_text("tests/test_gone.py\ndeselect tests/test_gone.py::test_x\n")
    assert country.main(["select", str(listing), str(repo)]) == 1


def test_the_list_names_distinct_policyengine_us_test_files():
    files, deselected = country.listed_entries(LIST)
    assert files, "the list is empty"
    assert len(files) == len(set(files)), "a file is listed twice"
    for path in files:
        assert path.startswith("policyengine_us/tests/"), path
        assert Path(path).name.startswith("test_") and path.endswith(".py"), path
    for test in deselected:
        assert test.split("::")[0] in files, test


def test_the_job_runs_the_release_then_this_core_and_compares_them():
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["PolicyEngineUSMain"]
    names = [step["name"] for step in job["steps"]]
    assert names == [
        "Checkout repo",
        "Checkout policyengine-us main",
        "Set up Python",
        "Install uv",
        "Install policyengine-us main with the Core release",
        "Select the policyengine-us tests",
        "Run them with the Core release",
        "Install this Core",
        "Run them with this Core",
        "Fail on tests this Core breaks",
    ]
    steps = {step["name"]: step for step in job["steps"]}
    us = steps["Checkout policyengine-us main"]["with"]
    assert (us["repository"], us["ref"]) == ("PolicyEngine/policyengine-us", "main")
    # Both runs go through the script's pytest command and its exit handling.
    run = "python ../core/.github/country_main_tests.py run ../selected.txt"
    released = steps["Run them with the Core release"]["run"]
    assert released.splitlines()[-1] == f"{run} ../released.xml"
    assert steps["Run them with this Core"]["run"] == f"{run} ../candidate.xml"
    assert all("|| true" not in step.get("run", "") for step in job["steps"])
    # The candidate replaces the release even at the same version number, the
    # job checks that it was installed from this checkout, and the dependency
    # set must still resolve.
    install = steps["Install this Core"]["run"]
    assert "--reinstall-package policyengine-core ../core" in install
    assert "assert url.startswith('file://')" in install
    assert "uv pip check --python .venv/bin/python" in install
    assert steps["Fail on tests this Core breaks"]["run"].endswith(
        "compare released.xml candidate.xml"
    )
