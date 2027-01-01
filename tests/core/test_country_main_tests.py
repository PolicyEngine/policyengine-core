"""The policyengine-us and policyengine-uk jobs blame Core only for what it breaks.

They run each package's main-branch tests with the Core under test and compare
them with the results its latest successful release run kept: policyengine-us's
JUnit reports and policyengine-uk's outcome logs (.github/country_main_tests.py).
These tests check the run's exit handling on real pytest runs, the comparison
on synthetic reports and logs, the report on the PR, and the jobs' steps.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "country_main_tests.py"
PACKAGES_SCRIPT = ROOT / ".github" / "country_packages.py"
WORKFLOW = ROOT / ".github" / "workflows" / "pr.yaml"
SETUP = ROOT / ".github" / "actions" / "policyengine-us-main" / "action.yaml"
UK_SETUP = ROOT / ".github" / "actions" / "policyengine-uk-main" / "action.yaml"


def load(name, script):
    """Load a script under .github and register it in sys.modules as ``name``."""
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# country_main_tests.py imports country_packages.py, which Python finds next
# to it when the workflow runs the script.
packages = load("country_packages", PACKAGES_SCRIPT)
country = load("country_main_tests", SCRIPT)


def test_the_script_finds_the_package_settings_from_any_directory(tmp_path):
    # The workflow runs it from the directory above core's checkout.
    ran = subprocess.run(
        [sys.executable, str(SCRIPT), "compare", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert "{uk,us}" in ran.stdout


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
            "module-skipped": '<skipped message="collection skipped"/>',
        }[outcome]
        body += f'<testcase classname="{classname}" name="{name}">{child}</testcase>'
    path.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>")
    return path


CORE_LIMIT = (
    "The package `policyengine-us` requires `policyengine-core>=3.40.0,<3.49.19`, "
    "but `{}` is installed"
)
OTHER_CONFLICT = "The package `a` requires `numpy<2`, but `2.1.0` is installed"
NO_CORE = (
    "The package `policyengine-us` requires `policyengine-core>=3.40.0`, "
    "but it's not installed"
)


@pytest.mark.parametrize(
    ("lines", "status"),
    [
        ([], 0),
        # policyengine-us holds Core below the one under test.
        (["Found 1 incompatibility", CORE_LIMIT.format("3.49.20")], 0),
        # This Core is older than policyengine-us needs.
        (["Found 1 incompatibility", CORE_LIMIT.format("3.39.9")], 1),
        (["Found 1 incompatibility", OTHER_CONFLICT], 1),
        (
            ["Found 2 incompatibilities", CORE_LIMIT.format("3.49.20"), OTHER_CONFLICT],
            1,
        ),
        (["Found 1 incompatibility", NO_CORE], 1),
        # A conflict uv counts but words differently, and a check that did not run.
        (["Found 2 incompatibilities", CORE_LIMIT.format("3.49.20")], 1),
        (["error: No virtual environment found"], 1),
    ],
)
def test_check_install_allows_only_policyengine_uss_upper_core_limit(
    lines, status, capfd
):
    script = (
        "import sys; print(sys.argv[1], file=sys.stderr); sys.exit(sys.argv[1] != '')"
    )
    command = [sys.executable, "-c", script, "\n".join(lines)]
    assert country.check_install(packages.US, command) == status
    warned = "::warning::policyengine-us main does not accept" in capfd.readouterr().out
    assert warned == (bool(lines) and status == 0)


UK_CORE_LIMIT = (
    "The package `policyengine-uk` requires `policyengine-core>=3.49.22,<3.50`, "
    "but `{}` is installed"
)


@pytest.mark.parametrize(
    ("conflict", "status"),
    [
        (UK_CORE_LIMIT.format("3.50.1"), 0),
        (UK_CORE_LIMIT.format("3.49.21"), 1),
        # policyengine-us's limit is no excuse in policyengine-uk's environment.
        (CORE_LIMIT.format("3.50.1"), 1),
    ],
)
def test_check_install_allows_only_policyengine_uks_upper_core_limit(
    conflict, status, capfd
):
    script = (
        "import sys; print(sys.argv[1], file=sys.stderr); sys.exit(sys.argv[1] != '')"
    )
    lines = ["Found 1 incompatibility", conflict]
    command = [sys.executable, "-c", script, "\n".join(lines)]
    assert country.check_install(packages.UK, command) == status
    warned = "::warning::policyengine-uk main does not accept" in capfd.readouterr().out
    assert warned == (status == 0)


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


def outcome_log(path, records):
    """Write policyengine-uk's outcome log of (nodeid, outcome) records.

    Its pytest_outcome_log plugin writes one JSON object a line, with the
    node id pytest collected, the outcome and the skip or xfail reason.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"nodeid": nodeid, "outcome": outcome, "reason": ""})
        for nodeid, outcome in records
    ]
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def test_outcomes_read_policyengine_uks_outcome_log(tmp_path):
    log = outcome_log(
        tmp_path / "outcomes-1.jsonl",
        [
            ("p/test_a.py::test_pass", "passed"),
            ("p/test_a.py::test_fail", "failed"),
            ("p/test_a.py::test_skip", "skipped"),
            ("p/test_a.py::test_xfail", "xfailed"),
            ("p/test_a.py::test_xpass", "xpassed"),
            ("p/test_a.py::test_stopped", "incomplete"),
            ("p/test_b.py", "collect-failed"),
            ("p/test_c.py", "collect-skipped"),
        ],
    )
    assert country.outcomes(log) == {
        "p/test_a.py::test_pass": "passed",
        "p/test_a.py::test_fail": "failed",
        "p/test_a.py::test_skip": "skipped",
        # As a JUnit report counts them: an expected failure is a skip, and an
        # XPASS that xfail_strict doesn't fail is a pass.
        "p/test_a.py::test_xfail": "skipped",
        "p/test_a.py::test_xpass": "passed",
        "p/test_a.py::test_stopped": "unfinished",
        "p/test_b.py": "failed",
        "p/test_c.py": "skipped",
    }
    assert country.collection_entries(log, country.COLLECTION_FAILURE) == {
        "p/test_b.py"
    }
    assert country.collection_entries(log, country.COLLECTION_SKIP) == {"p/test_c.py"}
    assert country.collected_any(log)
    only_collectors = outcome_log(
        tmp_path / "outcomes-2.jsonl", [("p/test_b.py", "collect-failed")]
    )
    assert not country.collected_any(only_collectors)


def test_outcomes_refuse_an_outcome_they_do_not_know(tmp_path):
    log = outcome_log(tmp_path / "outcomes-1.jsonl", [("p/test_a.py::t", "rerun")])
    with pytest.raises(ValueError, match="'rerun'"):
        country.outcomes(log)


def test_a_failed_directory_or_class_covers_the_tests_under_it():
    # policyengine-uk's log names a collector by its node id: a module, a
    # directory whose conftest.py failed, or a class.
    modules = {"p/test_a.py", "p/sub", "p/test_b.py::TestX"}
    assert country.in_modules("p/test_a.py::test_y", modules)
    assert country.in_modules("p/sub/test_c.py::test_y", modules)
    assert country.in_modules("p/test_b.py::TestX::test_y", modules)
    assert not country.in_modules("p/test_b.py::test_y", modules)
    assert not country.in_modules("p/subway/test_c.py::test_y", modules)


def test_compare_sorts_this_cores_failures_and_absences():
    released = {
        "t::a": "passed",
        "t::b": "failed",
        "t::c": "skipped",
        "t::gone": "passed",
        "t::skipped_gone": "skipped",
        "t::f": "passed",
        "::m.test_x": "failed",  # m/test_x.py did not collect
        "n.test_z::test_w": "passed",
        "t::g": "passed",
    }
    candidate = {
        "t::a": "failed",  # this Core breaks it
        "t::b": "failed",  # fails with both Cores
        "t::c": "failed",  # skipped before, fails now
        "t::d": "failed",  # absent before, such as a new collection error
        "t::e": "passed",
        "t::f": "skipped",  # passed before, skipped now
        "m.test_x::test_y": "failed",  # no release result to compare
        "::n.test_z": "failed",  # this Core cannot collect n/test_z.py
        "t::g": "unfinished",  # started, and its run stopped
    }
    assert country.compare(released, candidate, {"m.test_x"}, {"n.test_z"}) == {
        "broken": ["::n.test_z", "t::a", "t::c", "t::d"],
        "uncollected": ["n.test_z::test_w"],
        "missing": ["t::gone"],
        "skipped": ["t::f"],
        "unsure": ["m.test_x::test_y"],
        "both": ["t::b"],
        "unfinished": ["t::g"],
    }


class _CompareCase(NamedTuple):
    """JUnit cases of the two runs, and the exit status and output expected."""

    released_cases: list[tuple[str, str, str]] | None
    candidate_cases: list[tuple[str, str, str]] | None
    status: int
    message: str


@pytest.mark.parametrize(
    "compare_case",
    [
        _CompareCase(
            [("t", "a", "passed")],
            [("t", "a", "failed")],
            0,
            "::warning::This Core breaks t::a",
        ),
        _CompareCase(
            [("t.test_b", "test_y", "passed"), ("t.test_a", "test_x", "passed")],
            [("", "t.test_b", "uncollected"), ("t.test_a", "test_x", "passed")],
            0,
            "::warning::This Core breaks t.test_b::test_y",
        ),
        _CompareCase(
            [("t", "a", "failed")],
            [("t", "a", "failed")],
            0,
            "::warning::Fails in both runs: t::a",
        ),
        _CompareCase(
            [("t", "a", "passed")], [("t", "a", "passed")], 0, "No test fails"
        ),
        _CompareCase(
            [("t", "a", "passed"), ("t", "b", "passed")],
            [("t", "a", "passed"), ("t", "b", "skipped")],
            0,
            "Passed in the release run; skipped with this Core: 1\n- `t::b`",
        ),
        _CompareCase(
            [("t.test_b", "test_y", "passed"), ("t.test_a", "test_x", "passed")],
            [("", "t.test_b", "module-skipped"), ("t.test_a", "test_x", "passed")],
            0,
            "skipped with this Core: 1\n- `t.test_b::test_y`",
        ),
        _CompareCase(
            [("t", "a", "passed"), ("t", "b", "passed")],
            [("t", "a", "passed")],
            1,
            "::error::Passed in the release run but did not run: t::b",
        ),
        _CompareCase(
            [("t", "a", "passed")],
            [],
            1,
            "::error::This Core's runs recorded no tests.",
        ),
        _CompareCase(
            None,
            [("t", "a", "passed")],
            1,
            "::error::There is no JUnit report from the release run.",
        ),
        _CompareCase(
            [("t", "a", "passed")],
            None,
            1,
            "::error::This Core's runs wrote no JUnit report.",
        ),
        _CompareCase(
            [("", "t.test_b", "uncollected"), ("t.test_a", "test_x", "passed")],
            [("t.test_a", "test_x", "passed"), ("t.test_b", "test_y", "failed")],
            0,
            "the release run did not collect its file: t.test_b::test_y",
        ),
        _CompareCase(
            [("", "t.test_b", "uncollected"), ("t.test_a", "test_x", "passed")],
            [("", "t.test_b", "uncollected"), ("t.test_a", "test_x", "passed")],
            0,
            "::warning::Fails in both runs: ::t.test_b",
        ),
        _CompareCase(
            [("", "t.test_b", "uncollected"), ("", "t.test_c", "module-skipped")],
            [("", "t.test_b", "uncollected"), ("", "t.test_c", "module-skipped")],
            1,
            "::error::The release run's reports record no tests",
        ),
    ],
    ids=[
        "broken",
        "this-core-could-not-collect",
        "fails-with-both",
        "passes",
        "newly-skipped",
        "this-core-skipped-the-file",
        "missing",
        "no-tests",
        "no-release-report",
        "no-report",
        "release-could-not-collect",
        "neither-could-collect",
        "release-collected-nothing",
    ],
)
def test_compare_fails_only_when_the_comparison_cannot_be_trusted(
    tmp_path, capsys, compare_case
):
    released = tmp_path / "released.xml"
    candidate = tmp_path / "candidate.xml"
    if compare_case.released_cases is not None:
        junit(released, compare_case.released_cases)
    if compare_case.candidate_cases is not None:
        junit(candidate, compare_case.candidate_cases)
    summary = tmp_path / "summary.md"
    assert (
        country.main(
            [
                "compare",
                "--package",
                "us",
                str(released),
                str(candidate),
                "--summary",
                str(summary),
            ]
        )
        == compare_case.status
    )
    assert compare_case.message in capsys.readouterr().out


def test_compare_reads_every_report_under_each_directory(tmp_path, capsys):
    released, candidate = tmp_path / "released", tmp_path / "candidate"
    (released / "shard-1").mkdir(parents=True)
    (candidate / "spm").mkdir(parents=True)
    (candidate / "rest-1").mkdir(parents=True)
    junit(released / "shard-1" / "rest.xml", [("t", "a", "passed")])
    junit(released / "spm.xml", [("s", "b", "passed")])
    junit(candidate / "rest-1" / "rest.xml", [("t", "a", "passed")])
    junit(candidate / "spm" / "spm.xml", [("s", "b", "failed")])
    # A contrib test the release run kept no report of.
    junit(candidate / "contrib.xml", [("c", "d", "failed"), ("c", "e", "passed")])
    result = tmp_path / "result.json"
    baseline = "policyengine-us release run [1](https://example.com/1)"
    arguments = ["compare", "--package", "us", str(released), str(candidate)]
    arguments += ["--baseline", baseline]
    arguments += ["--summary", str(tmp_path / "summary.md"), "--json", str(result)]
    assert country.main(arguments) == 0
    output = capsys.readouterr().out
    assert "::warning::This Core breaks s::b" in output
    assert "::warning::This Core breaks c::d" in output
    assert f"Compared with {baseline}." in output
    assert "- In the release run: 2 passed, 0 failed, 0 skipped" in output
    assert "- With this Core: 2 passed, 2 failed, 0 skipped" in output
    saved = json.loads(result.read_text())
    assert (saved["broken"], saved["baseline"]) == (["c::d", "s::b"], baseline)


UK_BASELINE = "policyengine-uk release run [8](https://example.com/8)"
LEFT_OUT = (
    "policyengine_uk/tests/code_health/test_core_version_gate.py"
    "::test_the_installed_core_is_qualified"
)


def compare_uk(tmp_path, released_records, candidate_logs):
    """Compare policyengine-uk outcome logs laid out as the jobs download them.

    released_records go in the release run's shard 1; candidate_logs maps each
    candidate artifact's name to its log's records.
    """
    released = tmp_path / "released"
    candidate = tmp_path / "candidate"
    outcome_log(released / "test-outcomes-1" / "outcomes-1.jsonl", released_records)
    for artifact, records in candidate_logs.items():
        outcome_log(candidate / artifact / f"outcomes-{artifact}.jsonl", records)
    result = tmp_path / "result.json"
    arguments = ["compare", "--package", "uk", str(released), str(candidate)]
    arguments += ["--baseline", UK_BASELINE, "--summary", str(tmp_path / "summary.md")]
    arguments += ["--json", str(result)]
    return country.main(arguments), result


def test_compare_reads_policyengine_uks_outcome_logs(tmp_path, capsys):
    status, result = compare_uk(
        tmp_path,
        released_records=[
            ("p/test_a.py::test_kept", "passed"),
            ("p/test_a.py::test_broken", "passed"),
            ("p/test_m.py::test_lost", "passed"),
            # Left out with this Core: it accepts only the Cores
            # policyengine-uk qualified.
            (LEFT_OUT, "passed"),
            # The release run tests the wheel, which skips this module.
            ("p/test_source_only.py", "collect-skipped"),
        ],
        candidate_logs={
            "python-1": [
                ("p/test_a.py::test_kept", "passed"),
                ("p/test_a.py::test_broken", "failed"),
                ("p/test_m.py", "collect-failed"),
                ("p/test_source_only.py::test_new", "passed"),
            ],
            # The release run passed every YAML test and kept no record of them.
            "yaml": [
                ("p/policy/a.yaml::passes", "passed"),
                ("p/policy/b.yaml::fails", "failed"),
            ],
        },
    )
    assert status == 0
    saved = json.loads(result.read_text())
    assert saved["broken"] == [
        "p/policy/b.yaml::fails",
        "p/test_a.py::test_broken",
        "p/test_m.py",
    ]
    assert saved["uncollected"] == ["p/test_m.py::test_lost"]
    assert saved["missing"] == []
    output = capsys.readouterr().out
    assert "::warning::This Core breaks p/policy/b.yaml::fails" in output
    summary = (tmp_path / "summary.md").read_text()
    assert summary.startswith("### policyengine-uk main against this Core\n")
    assert f"Compared with {UK_BASELINE}." in summary
    assert "- `p/policy/b.yaml::fails`" in summary
    assert "kept no record of its YAML policy tests" in summary
    assert f"Left out: `{LEFT_OUT}`" in summary


def test_compare_fails_without_policyengine_uks_yaml_log(tmp_path, capsys):
    # The release run kept no record of its YAML tests, so without this Core's
    # YAML log, as when the YAML run stopped before pytest's session ended,
    # compare could not tell YAML breaks from YAML tests that never ran.
    status, result = compare_uk(
        tmp_path,
        [("p/test_a.py::test_a", "passed")],
        {"python-1": [("p/test_a.py::test_a", "passed")]},
    )
    assert status == 1
    assert (
        "::error::This Core's runs wrote no outcomes-yaml.jsonl, so the YAML "
        "policy tests' results are missing." in capsys.readouterr().out
    )
    assert not result.exists()


@pytest.mark.parametrize(
    "candidate_record",
    [
        ("p/test_source_only.py::test_new", "failed"),
        # This Core can't collect the module at all.
        ("p/test_source_only.py", "collect-failed"),
    ],
    ids=["test-fails", "module-fails-to-collect"],
)
def test_a_failure_where_the_release_run_skipped_the_module_is_unsure(
    tmp_path, candidate_record
):
    # The release run tests the wheel, which skips this module while
    # collecting, so it has no result to compare a failure with.
    status, result = compare_uk(
        tmp_path,
        [
            ("p/test_a.py::test_a", "passed"),
            ("p/test_source_only.py", "collect-skipped"),
        ],
        {
            "python-1": [("p/test_a.py::test_a", "passed"), candidate_record],
            "yaml": [("p/policy/a.yaml::case", "passed")],
        },
    )
    assert status == 0
    saved = json.loads(result.read_text())
    assert saved["broken"] == []
    assert saved["unsure"] == [candidate_record[0]]
    assert (
        "Failing with this Core in files the release run did not collect: 1"
        in saved["summary"]
    )


def test_the_left_out_test_counts_only_for_policyengine_uk(tmp_path):
    released = junit(tmp_path / "released.xml", [("t", "a", "passed")])
    candidate = junit(tmp_path / "candidate.xml", [("t", "a", "passed")])
    summary = tmp_path / "summary.md"
    arguments = ["compare", "--package", "us", str(released), str(candidate)]
    assert country.main([*arguments, "--summary", str(summary)]) == 0
    assert "Left out" not in summary.read_text()
    assert packages.US.left_out == {}
    assert list(packages.UK.left_out) == [LEFT_OUT]


@pytest.mark.parametrize(
    ("candidate_logs", "stopped"),
    [
        (
            {
                "python-1": [("p/test_a.py::test_kept", "incomplete")],
                "yaml": [("p/policy/a.yaml::passes", "passed")],
            },
            "p/test_a.py::test_kept",
        ),
        # The release run has no record of a YAML test to miss it by.
        (
            {
                "python-1": [("p/test_a.py::test_kept", "passed")],
                "yaml": [
                    ("p/policy/a.yaml::passes", "passed"),
                    ("p/policy/b.yaml::stops", "incomplete"),
                ],
            },
            "p/policy/b.yaml::stops",
        ),
    ],
    ids=["python", "yaml"],
)
def test_compare_fails_when_a_test_did_not_finish(
    tmp_path, capsys, candidate_logs, stopped
):
    status, result = compare_uk(
        tmp_path, [("p/test_a.py::test_kept", "passed")], candidate_logs
    )
    assert status == 1
    output = capsys.readouterr().out
    assert f"::error::Did not finish with this Core: {stopped}" in output
    assert json.loads(result.read_text())["unfinished"] == [stopped]


def test_the_summary_lists_at_most_a_set_number_of_tests_per_kind():
    tests = [f"t::{index:04}" for index in range(country.SUMMARY_LISTED + 5)]
    result = {key: [] for key in ("broken", "uncollected", "skipped", "unsure")}
    result.update(missing=tests, both=[], unfinished=[])
    text = country.summary(packages.US, dict.fromkeys(tests, "passed"), {}, result)
    assert f"- `{tests[country.SUMMARY_LISTED - 1]}`" in text
    assert f"- `{tests[country.SUMMARY_LISTED]}`" not in text
    assert "- ...and 5 more in the compare step's log." in text


class FakeGitHub:
    """Records API calls; GET returns the PR's comments."""

    def __init__(self, comments=(), *, refuse=False):
        self.comments = list(comments)
        self.refuse = refuse
        self.calls = []

    def __call__(self, method, path, payload=None):
        self.calls.append((method, path, payload))
        if self.refuse:
            raise urllib.error.HTTPError(path, 403, "Forbidden", None, None)
        return self.comments if method == "GET" else {}

    def writes(self):
        return [
            (method, path, payload)
            for method, path, payload in self.calls
            if method != "GET"
        ]


ENV = {
    "GITHUB_REPOSITORY": "PolicyEngine/policyengine-core",
    "HEAD_SHA": "abcdef1234567890",
    "PR_NUMBER": "635",
    "RUN_URL": "https://github.com/PolicyEngine/policyengine-core/actions/runs/1",
}
BASELINE = "policyengine-us release run [9](https://example.com/9)"
BOT_COMMENT = {
    "id": 7,
    "user": {"login": "github-actions[bot]"},
    "body": f"{packages.US.marker}\nold result",
}


def compared(tmp_path, candidate_outcome):
    junit(tmp_path / "released.xml", [("t", "a", "passed")])
    junit(tmp_path / "candidate.xml", [("t", "a", candidate_outcome)])
    result = tmp_path / "result.json"
    arguments = [
        "compare",
        "--package",
        "us",
        str(tmp_path / "released.xml"),
        str(tmp_path / "candidate.xml"),
    ]
    arguments += ["--summary", str(tmp_path / "summary.md"), "--json", str(result)]
    arguments += ["--baseline", BASELINE]
    assert country.main(arguments) == 0
    return result


@pytest.mark.parametrize(
    ("candidate_outcome", "comments", "conclusion", "comment_call"),
    [
        ("failed", [], "neutral", "POST"),
        ("failed", [BOT_COMMENT], "neutral", "PATCH"),
        ("passed", [], "success", "POST"),
        ("passed", [BOT_COMMENT], "success", "PATCH"),
        (
            "failed",
            [{**BOT_COMMENT, "user": {"login": "someone"}}],
            "neutral",
            "POST",
        ),
    ],
    ids=[
        "break-new-comment",
        "break-updates-comment",
        "no-break-new-comment",
        "fixed-updates-comment",
        "ignores-other-authors",
    ],
)
def test_report_shows_breaks_as_a_neutral_check_and_one_comment(
    tmp_path, candidate_outcome, comments, conclusion, comment_call
):
    github = FakeGitHub(comments)
    result = compared(tmp_path, candidate_outcome)
    assert country.report(packages.US, result, ENV, github) == 0
    (check, *comment) = github.writes()
    assert check[:2] == ("POST", "/repos/PolicyEngine/policyengine-core/check-runs")
    assert check[2]["name"] == "policyengine-us compatibility"
    assert check[2]["head_sha"] == ENV["HEAD_SHA"]
    assert check[2]["conclusion"] == conclusion
    # One comment either way, so whoever waits for it gets an answer.
    ((method, path, payload),) = comment
    assert method == comment_call
    assert path == (
        "/repos/PolicyEngine/policyengine-core/issues/comments/7"
        if method == "PATCH"
        else "/repos/PolicyEngine/policyengine-core/issues/635/comments"
    )
    assert payload["body"].startswith(packages.US.marker)
    if conclusion == "neutral":
        assert (
            f"This Core breaks 1 policyengine-us test that passed in {BASELINE}:"
            in payload["body"]
        )
        assert "- `t::a`" in payload["body"]
    else:
        assert (
            "No policyengine-us test breaks: every policyengine-us Python test that "
            f"passed in {BASELINE} still passes with this Core." in payload["body"]
        )
    assert "`abcdef1`" in payload["body"]


def test_report_warns_without_write_access(tmp_path, capsys):
    github = FakeGitHub(refuse=True)
    assert country.report(packages.US, compared(tmp_path, "failed"), ENV, github) == 0
    assert "::warning::Could not report on the PR" in capsys.readouterr().out


@pytest.mark.parametrize("candidate_outcome", ["failed", "passed"])
def test_each_package_has_its_own_check_and_comment(tmp_path, candidate_outcome):
    # policyengine-us's comment is on the PR already; policyengine-uk's result
    # goes in a comment of its own.
    github = FakeGitHub([BOT_COMMENT])
    status, result = compare_uk(
        tmp_path,
        [("p/test_a.py::test_a", "passed")],
        {
            "python-1": [("p/test_a.py::test_a", candidate_outcome)],
            "yaml": [("p/policy/a.yaml::case", "passed")],
        },
    )
    assert status == 0
    assert country.report(packages.UK, result, ENV, github) == 0
    (check, (method, path, payload)) = github.writes()
    assert check[2]["name"] == "policyengine-uk main against this Core"
    assert check[2]["head_sha"] == ENV["HEAD_SHA"]
    assert (method, path) == (
        "POST",
        "/repos/PolicyEngine/policyengine-core/issues/635/comments",
    )
    assert packages.UK.marker != packages.US.marker
    assert payload["body"].startswith(
        f"{packages.UK.marker}\n### policyengine-uk main against this Core\n"
    )
    # Either way, the comment names the tests it didn't compare.
    assert (
        "Not compared: the tests of shards 21 to 23, which need a licensed dataset; "
        f"`{LEFT_OUT}`, since it passes only with the Core versions "
        "policyengine-uk has qualified." in payload["body"]
    )
    assert packages.US.not_compared == ""
    if candidate_outcome == "failed":
        assert check[2]["conclusion"] == "neutral"
        assert (
            "This Core breaks 1 policyengine-uk test that passed in "
            f"{UK_BASELINE}:" in payload["body"]
        )
        assert "- `p/test_a.py::test_a`" in payload["body"]
        assert (
            "a new install of policyengine-uk takes each new Core release"
            in (payload["body"])
        )
    else:
        assert check[2]["conclusion"] == "success"
        assert (
            "No policyengine-uk test breaks: every policyengine-uk Python and YAML "
            f"test that passed in {UK_BASELINE} still passes with this Core."
            in payload["body"]
        )


def test_policyengine_uks_comment_is_edited_on_each_push(tmp_path):
    earlier = {**BOT_COMMENT, "id": 8, "body": f"{packages.UK.marker}\nold result"}
    github = FakeGitHub([BOT_COMMENT, earlier])
    _, result = compare_uk(
        tmp_path,
        [("p/test_a.py::test_a", "passed")],
        {
            "python-1": [("p/test_a.py::test_a", "passed")],
            "yaml": [("p/policy/a.yaml::case", "passed")],
        },
    )
    assert country.report(packages.UK, result, ENV, github) == 0
    (_, (method, path, _)) = github.writes()
    assert (method, path) == (
        "PATCH",
        "/repos/PolicyEngine/policyengine-core/issues/comments/8",
    )


@pytest.mark.parametrize(
    ("files", "status"),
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
        assert country.collection_entries("report.xml", country.COLLECTION_FAILURE) == {
            "test_broken"
        }
        assert country.outcomes("report.xml")["test_ok::test_ok"] == "passed"


POLICYENGINE_US_JOBS = [
    "PolicyEngineUSPlan",
    "PolicyEngineUSRest",
    "PolicyEngineUSMicrosimulation",
    "PolicyEngineUSSPM",
    "PolicyEngineUSContrib",
    "PolicyEngineUSCompare",
]
TEST_JOBS = POLICYENGINE_US_JOBS[1:-1]


def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def steps_of(job):
    return {step["name"]: step for step in workflow()["jobs"][job]["steps"]}


def called_script_text(step):
    """Return the text of the script under .github that the step's command runs."""
    script = step["run"].split("/.github/", 1)[1]
    return (ROOT / ".github" / script).read_text()


def test_the_policyengine_us_jobs_run_on_prs_marked_ready():
    triggers = workflow()[True]["pull_request"]
    assert "ready_for_review" in triggers["types"]
    assert {"opened", "synchronize", "reopened"} <= set(triggers["types"])
    jobs = workflow()["jobs"]
    # Dependabot's pull requests change only uv.lock, which no policyengine-us
    # job reads, so they skip the jobs too.
    assert jobs["PolicyEngineUSPlan"]["if"] == (
        "${{ !github.event.pull_request.draft "
        "&& github.event.pull_request.user.login != 'dependabot[bot]' }}"
    )
    # Every other job waits for the plan, so a draft skips them all.
    for name in POLICYENGINE_US_JOBS[1:]:
        needs = jobs[name]["needs"]
        assert "PolicyEngineUSPlan" in ([needs] if isinstance(needs, str) else needs)
    assert jobs["PolicyEngineUSCompare"]["needs"] == POLICYENGINE_US_JOBS[:-1]


def test_every_job_installs_this_core_at_the_release_runs_commit():
    for name in POLICYENGINE_US_JOBS[:-1]:
        setup = steps_of(name)["Set up policyengine-us with this Core"]
        assert setup["uses"] == "./core/.github/actions/policyengine-us-main"
        expected = (
            "${{ steps.release.outputs.sha }}"
            if name == "PolicyEngineUSPlan"
            else "${{ needs.PolicyEngineUSPlan.outputs.sha }}"
        )
        assert setup["with"]["ref"] == expected
    action = {
        step["name"]: step
        for step in yaml.safe_load(SETUP.read_text())["runs"]["steps"]
    }
    checkout = action["Checkout policyengine-us"]["with"]
    assert (checkout["repository"], checkout["ref"]) == (
        "PolicyEngine/policyengine-us",
        "${{ inputs.ref }}",
    )
    # The candidate replaces the locked Core even at the same version number,
    # the step checks that it was installed from the checkout, and the
    # dependency set must still resolve.
    install_step = action["Install this Core"]
    assert install_step["run"] == (
        "bash ../core/.github/install-core-into-policyengine-us.sh"
    )
    install = called_script_text(install_step)
    assert "--reinstall-package policyengine-core ../core" in install
    # policyengine-us can keep Core below a release that breaks it. Neither its
    # constraint-dependencies nor its dependencies may stop these jobs.
    assert "uv pip install --no-config " in install
    assert "assert url.startswith('file://')" in install
    assert "python ../core/.github/country_main_tests.py check-install" in install
    assert country.PIP_CHECK == ["uv", "pip", "check", "--python", ".venv/bin/python"]


def test_the_plan_uses_the_release_runs_reports_and_policyengine_uss_planner():
    steps = steps_of("PolicyEngineUSPlan")
    release_step = steps["Download the latest successful release run's reports"]
    assert (
        release_step["run"] == "bash core/.github/download-policyengine-us-reports.sh"
    )
    release = called_script_text(release_step)
    assert "--status success" in release
    assert '.displayTitle == "Update PolicyEngine US" and .attempt == 1' in release
    for pattern in (
        "'rest-python-test-timings-*'",
        "simulation-test-timings",
        "spm-test-timings",
    ):
        assert f"--pattern {pattern}" in release
    plan = steps["Plan the Rest Python shards"]["run"]
    assert plan.startswith(
        "uv run --frozen --no-sync python "
        "policyengine_us/tests/rest_python_shards.py plan "
        "--timings ../released"
    )
    kept = steps["Keep the release run's reports for the comparison"]["with"]
    assert kept == {"name": "policyengine-us-released", "path": "released"}


def test_test_jobs_report_every_test_for_compare_to_judge():
    tests = {
        "PolicyEngineUSRest": "Run the shard's Rest Python tests",
        "PolicyEngineUSMicrosimulation": "Run the microsimulation tests",
        "PolicyEngineUSSPM": "Run the SPM and dataset tests",
    }
    for job, name in tests.items():
        step = steps_of(job)[name]
        # compare decides what a failure means and finds the tests a stopped
        # run left out.
        assert step["continue-on-error"] is True
        assert "--continue-on-collection-errors" in step["env"]["PYTEST_ADDOPTS"]
    rest_step = steps_of("PolicyEngineUSRest")[tests["PolicyEngineUSRest"]]
    assert rest_step["run"] == "bash ../core/.github/run-policyengine-us-rest-shard.sh"
    # The script ends with a newline.
    rest = called_script_text(rest_step)
    assert rest.rstrip().endswith("rest_python_shards.py run --report-dir ../candidate")
    assert (
        steps_of("PolicyEngineUSMicrosimulation")["Run the microsimulation tests"][
            "run"
        ]
        == "uv run --frozen --no-sync make test-microsimulation-compatibility"
    )
    assert (
        steps_of("PolicyEngineUSSPM")["Run the SPM and dataset tests"]["run"]
        == "uv run --frozen --no-sync make test-spm-and-dataset"
    )
    # policyengine-us's own limits, and the reports of every pytest process.
    for job in ("PolicyEngineUSMicrosimulation", "PolicyEngineUSSPM"):
        assert workflow()["jobs"][job]["timeout-minutes"] == 90
        reports = steps_of(job)["Keep the reports"]["with"]["path"]
        assert reports == "policyengine-us/simulation-*.xml"
    # No report lists the contrib tests that ran, so the script's run fails
    # the job if pytest stops early.
    contrib = steps_of("PolicyEngineUSContrib")["Run the contrib Python tests"]
    assert "continue-on-error" not in contrib
    assert contrib["run"] == "bash ../core/.github/run-policyengine-us-contrib-tests.sh"
    assert called_script_text(contrib).rstrip().splitlines()[-1] == (
        "python ../core/.github/country_main_tests.py run ../contrib.txt "
        "../candidate/contrib-python.xml"
    )
    # Each job keeps its reports where compare downloads them from.
    for job in TEST_JOBS:
        kept = [
            step
            for step in workflow()["jobs"][job]["steps"]
            if step["name"].startswith("Keep the report")
        ]
        assert len(kept) == 1
        assert kept[0]["if"] == "always()"
        assert kept[0]["with"]["name"].startswith("policyengine-us-candidate-")
    compare = steps_of("PolicyEngineUSCompare")
    assert compare["Download this Core's reports"]["with"] == {
        "pattern": "policyengine-us-candidate-*",
        "path": "candidate",
    }
    assert compare["Download the release run's reports"]["with"] == {
        "name": "policyengine-us-released",
        "path": "released",
    }


def test_compare_puts_the_result_on_the_pr():
    job = workflow()["jobs"]["PolicyEngineUSCompare"]
    assert job["if"] == (
        "${{ !cancelled() && needs.PolicyEngineUSPlan.result == 'success' }}"
    )
    steps = steps_of("PolicyEngineUSCompare")
    names = list(steps)
    # A job that ran less than compare can see fails the job before the
    # result goes on the PR.
    assert names.index("Check every test job finished") < names.index(
        "Report the result on the PR"
    )
    finished = steps["Check every test job finished"]["env"]
    assert sorted(finished.values()) == sorted(
        f"${{{{ needs.{job}.result }}}}" for job in TEST_JOBS
    )
    # The job summary has the full result, as the PR comment and the warning
    # without write access say.
    compare = steps["Compare this Core's runs with the release run"]
    assert compare["run"] == (
        "python3 core/.github/country_main_tests.py compare --package us released "
        'candidate --baseline "$BASELINE" --summary "$GITHUB_STEP_SUMMARY" '
        "--json result.json"
    )
    assert compare["env"]["BASELINE"] == (
        "${{ needs.PolicyEngineUSPlan.outputs.baseline }}"
    )
    # The result goes on the PR's head commit as a check, and as a comment.
    report = steps["Report the result on the PR"]
    assert report["run"] == (
        "python3 core/.github/country_main_tests.py report --package us result.json"
    )
    assert report["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
    assert report["env"]["PR_NUMBER"] == "${{ github.event.pull_request.number }}"
    # Only compare can write to the PR.
    jobs = workflow()["jobs"]
    assert jobs["PolicyEngineUSCompare"]["permissions"] == {
        "contents": "read",
        "checks": "write",
        "pull-requests": "write",
    }
    for name in POLICYENGINE_US_JOBS[:-1]:
        assert "write" not in jobs[name]["permissions"].values()


POLICYENGINE_UK_JOBS = [
    "PolicyEngineUKPlan",
    "PolicyEngineUKPython",
    "PolicyEngineUKYAML",
    "PolicyEngineUKCompare",
]
UK_TEST_JOBS = POLICYENGINE_UK_JOBS[1:-1]
# Where pytest finds policyengine-uk's pytest_outcome_log plugin.
UK_PLUGIN_PATH = "${{ github.workspace }}/policyengine-uk/.github"
# Where pytest finds core's yaml_case_node_ids and no_hypothesis_shrinking
# plugins.
CORE_PLUGIN_PATH = "${{ github.workspace }}/core/.github"
# The runner policyengine-uk's test-suite.yaml runs its tests on, so floating
# point results match its release run's.
UK_RUNNER = "ubuntu-24.04-arm"


def test_the_policyengine_uk_jobs_skip_drafts_and_dependabot():
    jobs = workflow()["jobs"]
    assert set(POLICYENGINE_UK_JOBS) <= set(jobs)
    # The condition of the policyengine-us jobs: Dependabot's pull requests
    # change only uv.lock, which no policyengine-uk job reads.
    assert jobs["PolicyEngineUKPlan"]["if"] == (
        "${{ !github.event.pull_request.draft "
        "&& github.event.pull_request.user.login != 'dependabot[bot]' }}"
    )
    # Every other job waits for the plan, so a draft skips them all.
    for name in POLICYENGINE_UK_JOBS[1:]:
        needs = jobs[name]["needs"]
        assert "PolicyEngineUKPlan" in ([needs] if isinstance(needs, str) else needs)
    assert jobs["PolicyEngineUKCompare"]["needs"] == POLICYENGINE_UK_JOBS[:-1]


def test_the_policyengine_uk_jobs_install_this_core_at_the_release_runs_commit():
    jobs = workflow()["jobs"]
    assert set(POLICYENGINE_UK_JOBS) <= set(jobs)
    for name in POLICYENGINE_UK_JOBS[:-1]:
        setup = steps_of(name)["Set up policyengine-uk with this Core"]
        assert setup["uses"] == "./core/.github/actions/policyengine-uk-main"
        expected = (
            "${{ steps.release.outputs.sha }}"
            if name == "PolicyEngineUKPlan"
            else "${{ needs.PolicyEngineUKPlan.outputs.sha }}"
        )
        assert setup["with"]["ref"] == expected
    action = {
        step["name"]: step
        for step in yaml.safe_load(UK_SETUP.read_text())["runs"]["steps"]
    }
    checkout = action["Checkout policyengine-uk"]["with"]
    assert (checkout["repository"], checkout["ref"], checkout["path"]) == (
        "PolicyEngine/policyengine-uk",
        "${{ inputs.ref }}",
        "policyengine-uk",
    )
    # The Python policyengine-uk's own test-environment action sets up.
    assert action["Set up Python"]["with"]["python-version"] == "3.13"
    uv = action["Install uv"]["with"]
    assert uv["version-file"] == ".github/uv-version.txt"
    assert (uv["working-directory"], uv["cache-suffix"]) == (
        "core",
        "policyengine-uk-main",
    )
    in_checkout = [step for step in action.values() if step.get("working-directory")]
    assert all(step["working-directory"] == "policyengine-uk" for step in in_checkout)
    assert [step["run"] for step in in_checkout] == [
        "uv sync --frozen --extra dev",
        # This Core replaces the locked one even at the same version number,
        # and must still resolve with the other packages.
        (
            "uv pip install --no-config --python .venv/bin/python "
            "--reinstall-package policyengine-core ../core"
        ),
        (
            'uv run --frozen --no-sync python -c "import json; '
            "from importlib.metadata import distribution; "
            "url = json.loads(distribution('policyengine-core')"
            ".read_text('direct_url.json'))['url']; "
            "print(url); assert url.startswith('file://'), url\""
        ),
        "python ../core/.github/country_main_tests.py check-install --package uk",
    ]


def test_the_policyengine_uk_plan_keeps_the_release_runs_outcomes():
    job = workflow()["jobs"]["PolicyEngineUKPlan"]
    assert job["permissions"] == {"actions": "read", "contents": "read"}
    assert job["outputs"] == {
        "sha": "${{ steps.release.outputs.sha }}",
        "baseline": "${{ steps.release.outputs.baseline }}",
    }
    steps = steps_of("PolicyEngineUKPlan")
    release = steps["Download the latest successful release run's test outcomes"]
    assert release["run"] == "bash core/.github/download-policyengine-uk-outcomes.sh"
    assert release["env"] == {"GH_TOKEN": "${{ github.token }}"}
    kept = steps["Keep the release run's outcomes for the comparison"]["with"]
    assert kept == {"name": "policyengine-uk-released", "path": "released"}


def test_the_policyengine_uk_shards_run_policyengine_uks_own_command():
    job = workflow()["jobs"]["PolicyEngineUKPython"]
    # Shards 21 to 23 run only the tests that need the licensed dataset.
    assert job["strategy"]["matrix"]["shard"] == list(range(1, 21))
    assert job["strategy"]["fail-fast"] is False
    assert (job["runs-on"], job["timeout-minutes"]) == (UK_RUNNER, 90)
    step = steps_of("PolicyEngineUKPython")["Run the shard's Python tests"]
    # compare decides what a failure means.
    assert step["continue-on-error"] is True
    assert step["working-directory"] == "policyengine-uk"
    # pytest finds policyengine-uk's outcome log plugin and core's
    # no_hypothesis_shrinking plugin on PYTHONPATH.
    assert step["env"] == {
        "PYTHONPATH": f"{UK_PLUGIN_PATH}:{CORE_PLUGIN_PATH}",
        "SHARD": "${{ matrix.shard }}",
    }
    assert step["run"] == "bash ../core/.github/run-policyengine-uk-python-shard.sh"
    # The script leaves out exactly the tests compare leaves out.
    script = called_script_text(step)
    assert re.findall(r"--deselect (\S+)", script) == list(packages.UK.left_out)
    kept = steps_of("PolicyEngineUKPython")["Keep the outcomes"]
    assert kept["if"] == "always()"
    assert kept["with"] == {
        "name": "policyengine-uk-candidate-python-${{ matrix.shard }}",
        "path": "candidate/outcomes-${{ matrix.shard }}.jsonl",
    }


def test_the_policyengine_uk_yaml_tests_record_each_outcome():
    job = workflow()["jobs"]["PolicyEngineUKYAML"]
    assert job["runs-on"] == UK_RUNNER
    step = steps_of("PolicyEngineUKYAML")["Run the YAML policy tests"]
    # A failing YAML test doesn't fail the step, but YAML tests that stop
    # before they all ran fail the job: the release run kept no record of
    # them that compare could find the rest missing from.
    assert "continue-on-error" not in step
    assert step["working-directory"] == "policyengine-uk"
    assert step["run"] == "bash ../core/.github/run-policyengine-uk-yaml-tests.sh"
    # policyengine-uk's own YAML command.
    assert (
        "uv run --frozen --no-sync policyengine-core test "
        "policyengine_uk/tests/policy -c policyengine_uk"
    ) in called_script_text(step)
    # pytest reads its options from PYTEST_ADDOPTS: core's plugin names each
    # YAML case, and policyengine-uk's records each outcome.
    assert step["env"] == {
        "PYTHONPATH": f"{UK_PLUGIN_PATH}:{CORE_PLUGIN_PATH}",
        "PYTEST_ADDOPTS": (
            "--continue-on-collection-errors -p yaml_case_node_ids "
            "-p pytest_outcome_log --outcome-log=../candidate/outcomes-yaml.jsonl"
        ),
    }
    kept = steps_of("PolicyEngineUKYAML")["Keep the outcomes"]
    assert kept["if"] == "always()"
    assert kept["with"] == {
        "name": "policyengine-uk-candidate-yaml",
        "path": "candidate/outcomes-yaml.jsonl",
    }


# Records each test report's node ID and outcome, as policyengine-uk's
# pytest_outcome_log plugin keys its records by the report's node ID.
# While collecting, it also marks two cases, as policyengine-uk's conftest
# marks the tests it skips: "Expected to fail by a plugin" as expected to fail,
# and "Pays tax" with a mark the plugin made when it was imported. (A skip
# marker would stop pytest on any YAML case: Core's YamlItem reports no line
# number for pytest to place the skip at.)
REPORT_RECORDER = """
import json
import os

import pytest

# Made when pytest imports the plugin, before it reads --strict-markers.
MADE_AT_IMPORT = pytest.mark.made_by_a_plugin


def pytest_collection_modifyitems(items):
    for item in items:
        if getattr(item, "test", {}).get("name") == "Pays tax":
            item.add_marker(MADE_AT_IMPORT)
        if getattr(item, "test", {}).get("name") == "Expected to fail by a plugin":
            item.add_marker(pytest.mark.xfail(reason="marked by a plugin", strict=True))


def pytest_runtest_logreport(report):
    with open(os.environ["RECORDED_REPORTS"], "a", encoding="utf-8") as file:
        file.write(json.dumps([report.nodeid, report.when, report.outcome]) + "\\n")
"""
# Core's plugin that gives each YAML case its own node ID.
YAML_CASE_NODE_IDS = ROOT / ".github" / "yaml_case_node_ids.py"
# Six cases of one YAML file for the country template: a unique name, a
# failing one, one with no name, two that share a name, and a failing one a
# plugin marks as expected to fail.
YAML_CASES = """
- name: Pays tax
  period: 2017-01
  input:
    salary: 10000
  output:
    income_tax: 1500
- name: Fails
  period: 2017-01
  input:
    salary: 10000
  output:
    income_tax: 1
- period: 2017-01
  input:
    salary: 20000
  output:
    income_tax: 3000
- name: Shared
  period: 2017-01
  input:
    salary: 0
  output:
    income_tax: 0
- name: Shared
  period: 2017-01
  input:
    salary: 10000
  output:
    income_tax: 1500
- name: Expected to fail by a plugin
  period: 2017-01
  input:
    salary: 10000
  output:
    income_tax: 1
"""


def test_each_yaml_case_gets_its_own_node_id(tmp_path):
    # Core's YAML collector names every case "", so without the plugin all
    # six cases share the node ID "cases.yaml::" and an outcome log keeps one
    # record for the file.
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "cases.yaml").write_text(YAML_CASES)
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "record_reports.py").write_text(REPORT_RECORDER)
    recorded = tmp_path / "reports.jsonl"
    environment = {
        **os.environ,
        "PYTHONPATH": f"{YAML_CASE_NODE_IDS.parent}{os.pathsep}{plugins}",
        # The plugin keeps each marker as it is, so --strict-markers doesn't
        # check the marks other plugins made again.
        "PYTEST_ADDOPTS": (
            f"--strict-markers -p {YAML_CASE_NODE_IDS.stem} -p record_reports"
        ),
        "RECORDED_REPORTS": str(recorded),
    }
    command = [
        sys.executable,
        "-m",
        "policyengine_core.scripts.policyengine_command",
        "test",
        "cases.yaml",
        "-c",
        "policyengine_core.country_template",
    ]
    run = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    # pytest exits 1: one case fails.
    assert run.returncode == 1, run.stdout + run.stderr
    reports = [json.loads(entry) for entry in recorded.read_text().splitlines()]
    # Each case's outcome: its call's, or a setup's that didn't pass.
    outcomes = {}
    for nodeid, when, outcome in reports:
        if when == "call" or outcome != "passed":
            outcomes.setdefault(nodeid, outcome)
    assert outcomes == {
        "cases.yaml::Pays tax": "passed",
        "cases.yaml::Fails": "failed",
        # Numbered by its place in the file: it has no name.
        "cases.yaml::[3]": "passed",
        # Numbered too: another case has the same name.
        "cases.yaml::Shared [4]": "passed",
        "cases.yaml::Shared [5]": "passed",
        # The case under its new node ID keeps the plugin's marker: pytest
        # reports a test that fails as expected as skipped.
        "cases.yaml::Expected to fail by a plugin": "skipped",
    }
    # Every phase of a case reports under its node ID, so an outcome log sees
    # each case finish.
    assert {nodeid for nodeid, _, _ in reports} == set(outcomes)


# Core's plugin that turns off Hypothesis's shrinking.
NO_HYPOTHESIS_SHRINKING = ROOT / ".github" / "no_hypothesis_shrinking.py"
# A property test that fails once its list's total reaches 100,000, and
# records each call's result.
PROPERTY_TEST = """
import os

from hypothesis import given, settings, strategies as st


@settings(database=None, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=10**6)))
def test_fails_for_a_large_total(values):
    failing = sum(values) >= 10**5
    with open(os.environ["RECORDED_CALLS"], "a", encoding="utf-8") as file:
        file.write("failed\\n" if failing else "passed\\n")
    assert not failing
"""


@pytest.mark.parametrize("plugin_loaded", [False, True])
def test_a_failing_property_test_is_not_shrunk(tmp_path, plugin_loaded):
    # Shrinking re-runs a failing property test dozens of times to simplify
    # its example. A policyengine-uk shard whose property tests all fail with
    # a Core shrank in four workers at once and ran its runner out of memory
    # (each peaked near 4.7 GiB, against 0.6 without shrinking), so the
    # shards load the plugin. A test that fails still fails: shrinking only
    # starts after the first failure.
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_property.py").write_text(PROPERTY_TEST)
    recorded = tmp_path / "calls.txt"
    plugin = ["-p", NO_HYPOTHESIS_SHRINKING.stem] if plugin_loaded else []
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *plugin],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(NO_HYPOTHESIS_SHRINKING.parent),
            "RECORDED_CALLS": str(recorded),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    calls = recorded.read_text().split()
    calls_after_the_first_failure = len(calls) - calls.index("failed") - 1
    if plugin_loaded:
        # Only the call that reports the failing example.
        assert calls_after_the_first_failure <= 2
    else:
        assert calls_after_the_first_failure > 10


def test_policyengine_uk_compare_puts_the_result_on_the_pr():
    jobs = workflow()["jobs"]
    assert set(POLICYENGINE_UK_JOBS) <= set(jobs)
    assert jobs["PolicyEngineUKCompare"]["if"] == (
        "${{ !cancelled() && needs.PolicyEngineUKPlan.result == 'success' }}"
    )
    steps = steps_of("PolicyEngineUKCompare")
    assert steps["Download the release run's outcomes"]["with"] == {
        "name": "policyengine-uk-released",
        "path": "released",
    }
    assert steps["Download this Core's outcomes"]["with"] == {
        "pattern": "policyengine-uk-candidate-*",
        "path": "candidate",
    }
    compare = steps["Compare this Core's runs with the release run"]
    assert compare["run"] == (
        "python3 core/.github/country_main_tests.py compare --package uk released "
        'candidate --baseline "$BASELINE" --summary "$GITHUB_STEP_SUMMARY" '
        "--json result.json"
    )
    assert compare["env"] == {
        "BASELINE": "${{ needs.PolicyEngineUKPlan.outputs.baseline }}"
    }
    names = list(steps)
    assert names.index("Compare this Core's runs with the release run") < (
        names.index("Check every test job finished")
    )
    assert names.index("Check every test job finished") < names.index(
        "Report the result on the PR"
    )
    finished = steps["Check every test job finished"]
    assert finished["run"] == "bash core/.github/check-policyengine-uk-jobs-finished.sh"
    assert finished["env"] == {
        "PYTHON_TESTS": "${{ needs.PolicyEngineUKPython.result }}",
        "YAML_TESTS": "${{ needs.PolicyEngineUKYAML.result }}",
    }
    report = steps["Report the result on the PR"]
    assert report["run"] == (
        "python3 core/.github/country_main_tests.py report --package uk result.json"
    )
    assert report["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
    assert report["env"]["PR_NUMBER"] == "${{ github.event.pull_request.number }}"
    # Only compare can write to the PR.
    assert jobs["PolicyEngineUKCompare"]["permissions"] == {
        "contents": "read",
        "checks": "write",
        "pull-requests": "write",
    }
    for name in POLICYENGINE_UK_JOBS[:-1]:
        assert "write" not in jobs[name]["permissions"].values()
