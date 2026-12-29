"""The results of ``compare`` and ``run_compare`` in ``.github/country_main_tests.py``.

``compare`` sorts this Core's failures and absences against the release run's
results, and ``run_compare`` reads the JUnit reports, prints the annotations
and summary, and writes the summary and result files. These tests record, for
inputs that reach each branch master's versions of them had, the exact result,
output, files and exit status, with policyengine-us's settings. The branches
this pull request added (tests that did not finish, required reports, tests
left out, collectors an outcome log names) are tested in
test_country_main_tests.py.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

GITHUB = Path(__file__).resolve().parents[2] / ".github"
SCRIPT = GITHUB / "country_main_tests.py"
PACKAGES_SCRIPT = GITHUB / "country_packages.py"


def load(name, script):
    """Load a script under .github and register it in sys.modules as ``name``."""
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# country_main_tests.py imports country_packages.py, which Python finds next
# to it when the workflow runs the script.
packages = load("country_packages", PACKAGES_SCRIPT)
country = load("country_main_tests_results", SCRIPT)


def compare_arguments(released, candidate, summary=None, json_path=None, baseline=None):
    """Return the arguments run_compare reads, as main parses ``compare``'s."""
    return argparse.Namespace(
        released=released,
        candidate=candidate,
        summary=summary,
        json=json_path,
        baseline=baseline,
    )


ENTRIES = {
    "passed": "",
    "failed": '<failure message="assert"/>',
    "skipped": '<skipped message="skip"/>',
    "uncollected": '<error message="collection failure"/>',
    "module-skipped": '<skipped message="collection skipped"/>',
}


def write_junit(path, cases):
    """Write a JUnit report of (classname, name, outcome) cases and return its path."""
    body = "".join(
        f'<testcase classname="{classname}" name="{name}">{ENTRIES[outcome]}</testcase>'
        for classname, name, outcome in cases
    )
    path.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>")
    return path


RELEASED = {
    "a.test::fails_in_both": "failed",
    "a.test::passed_then_failed": "passed",
    "a.test::passed_then_skipped": "passed",
    "a.test::passed_both": "passed",
    "b.lost::passed_then_uncollected": "passed",
    "c.skipped::passed_then_module_skipped": "passed",
    "d.both::lost_and_skipped": "passed",
    "e.gone::passed_then_missing": "passed",
    "a.test::skipped_in_release": "skipped",
    "a.test::failed_in_release_only": "failed",
}
CANDIDATE = {
    "a.test::fails_in_both": "failed",
    "a.test::passed_then_failed": "failed",
    "a.test::passed_then_skipped": "skipped",
    "a.test::passed_both": "passed",
    "f.uncollected.inner::fails_unsure": "failed",
    "f.uncollectedness::fails_broken": "failed",
    "g.new::fails_new": "failed",
    "a.test::skipped_in_release": "passed",
}


def test_compare_sorts_each_kind_of_failure_and_absence_in_test_order():
    result = country.compare(
        RELEASED,
        CANDIDATE,
        uncollected=("f.uncollected",),
        lost=("b.lost", "d.both"),
        skipped_modules=("c.skipped", "d.both"),
    )

    assert list(result) == [
        "broken",
        "uncollected",
        "missing",
        "skipped",
        "unsure",
        "both",
        "unfinished",
    ]
    assert result == {
        "broken": [
            "a.test::passed_then_failed",
            "f.uncollectedness::fails_broken",
            "g.new::fails_new",
        ],
        "uncollected": [
            "b.lost::passed_then_uncollected",
            "d.both::lost_and_skipped",
        ],
        "missing": ["e.gone::passed_then_missing"],
        "skipped": [
            "a.test::passed_then_skipped",
            "c.skipped::passed_then_module_skipped",
        ],
        "unsure": ["f.uncollected.inner::fails_unsure"],
        "both": ["a.test::fails_in_both"],
        "unfinished": [],
    }


def test_compare_with_no_modules_named_finds_no_unsure_uncollected_or_skipped_module():
    result = country.compare(RELEASED, CANDIDATE)

    assert result == {
        "broken": [
            "a.test::passed_then_failed",
            "f.uncollected.inner::fails_unsure",
            "f.uncollectedness::fails_broken",
            "g.new::fails_new",
        ],
        "uncollected": [],
        "missing": [
            "b.lost::passed_then_uncollected",
            "c.skipped::passed_then_module_skipped",
            "d.both::lost_and_skipped",
            "e.gone::passed_then_missing",
        ],
        "skipped": ["a.test::passed_then_skipped"],
        "unsure": [],
        "both": ["a.test::fails_in_both"],
        "unfinished": [],
    }


def test_compare_of_identical_results_finds_nothing():
    results = {"a::one": "passed", "a::two": "skipped", "a::three": "failed"}

    assert country.compare(results, dict(results)) == {
        "broken": [],
        "uncollected": [],
        "missing": [],
        "skipped": [],
        "unsure": [],
        "both": ["a::three"],
        "unfinished": [],
    }


@pytest.fixture
def reports(tmp_path):
    """Write the release run's and this Core's reports for every kind of result."""
    released = tmp_path / "released"
    released.mkdir()
    write_junit(
        released / "rest.xml",
        [
            ("a.test", "fails_in_both", "failed"),
            ("a.test", "passed_then_failed", "passed"),
            ("a.test", "passed_then_skipped", "passed"),
            ("a.test", "passed_both", "passed"),
            ("b.lost", "passed_then_uncollected", "passed"),
            ("c.skipped", "passed_then_module_skipped", "passed"),
            ("e.gone", "passed_then_missing", "passed"),
            ("", "f.uncollected", "uncollected"),
        ],
    )
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    write_junit(
        candidate / "rest.xml",
        [
            ("a.test", "fails_in_both", "failed"),
            ("a.test", "passed_then_failed", "failed"),
            ("a.test", "passed_then_skipped", "skipped"),
            ("a.test", "passed_both", "passed"),
            ("f.uncollected.inner", "fails_unsure", "failed"),
            ("", "b.lost", "uncollected"),
            ("", "c.skipped", "module-skipped"),
        ],
    )
    return released, candidate


EXPECTED_OUTPUT = (
    "::warning::Fails in both runs: a.test::fails_in_both\n"
    "::warning::Fails with this Core; the release run did not collect its "
    "file: f.uncollected.inner::fails_unsure\n"
    "::warning::This Core breaks ::b.lost\n"
    "::warning::This Core breaks a.test::passed_then_failed\n"
    "::warning::This Core breaks b.lost::passed_then_uncollected\n"
    "::warning::Passed in the release run; skipped with this Core: "
    "a.test::passed_then_skipped\n"
    "::warning::Passed in the release run; skipped with this Core: "
    "c.skipped::passed_then_module_skipped\n"
    "::error::Passed in the release run but did not run: "
    "e.gone::passed_then_missing\n"
)
EXPECTED_SUMMARY = (
    "### policyengine-us main against this Core\n"
    "\n"
    "Compared with run [42](link).\n"
    "\n"
    "- In the release run: 6 passed, 2 failed, 0 skipped\n"
    "- With this Core: 1 passed, 4 failed, 2 skipped\n"
    "\n"
    "**This Core breaks 2:**\n"
    "- `::b.lost`\n"
    "- `a.test::passed_then_failed`\n"
    "\n"
    "**Passed in the release run; this Core cannot collect their file: 1**\n"
    "- `b.lost::passed_then_uncollected`\n"
    "\n"
    "**Passed in the release run but did not run with this Core: 1**\n"
    "- `e.gone::passed_then_missing`\n"
    "\n"
    "Passed in the release run; skipped with this Core: 2\n"
    "- `a.test::passed_then_skipped`\n"
    "- `c.skipped::passed_then_module_skipped`\n"
    "\n"
    "Failing with this Core in files the release run did not collect: 1\n"
    "- `f.uncollected.inner::fails_unsure`\n"
    "\n"
    "Failing in both runs: 1\n"
    "- `a.test::fails_in_both`\n"
    "\n"
)
EXPECTED_RESULT = {
    "broken": ["::b.lost", "a.test::passed_then_failed"],
    "uncollected": ["b.lost::passed_then_uncollected"],
    "missing": ["e.gone::passed_then_missing"],
    "skipped": [
        "a.test::passed_then_skipped",
        "c.skipped::passed_then_module_skipped",
    ],
    "unsure": ["f.uncollected.inner::fails_unsure"],
    "both": ["a.test::fails_in_both"],
    "unfinished": [],
}


def test_run_compare_prints_each_annotation_and_writes_the_summary_and_result(
    reports, tmp_path, capsys
):
    released, candidate = reports
    summary_path = tmp_path / "summary.md"
    summary_path.write_text("Earlier steps.\n")
    json_path = tmp_path / "result.json"

    exit_status = country.run_compare(
        packages.US,
        compare_arguments(
            released, candidate, summary_path, json_path, "run [42](link)"
        ),
    )

    assert exit_status == 1
    output = capsys.readouterr()
    assert output.err == ""
    assert output.out == EXPECTED_OUTPUT + EXPECTED_SUMMARY + "\n"
    assert summary_path.read_text() == "Earlier steps.\n" + EXPECTED_SUMMARY
    assert json_path.read_text() == json.dumps(
        {**EXPECTED_RESULT, "summary": EXPECTED_SUMMARY, "baseline": "run [42](link)"},
        indent=2,
    )


def test_run_compare_without_missing_tests_or_output_files_exits_with_0(
    tmp_path, capsys
):
    released = write_junit(tmp_path / "released.xml", [("a.test", "one", "passed")])
    candidate = write_junit(
        tmp_path / "candidate.xml",
        [("a.test", "one", "passed"), ("a.test", "two", "skipped")],
    )

    assert country.run_compare(packages.US, compare_arguments(released, candidate)) == 0

    text = country.summary(
        packages.US,
        {"a.test::one": "passed"},
        {"a.test::one": "passed", "a.test::two": "skipped"},
        country.compare({"a.test::one": "passed"}, {"a.test::one": "passed"}),
    )
    assert capsys.readouterr().out == text + "\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "candidate.xml",
        "released.xml",
    ]


@pytest.mark.parametrize(
    ("released_cases", "candidate_cases", "message"),
    [
        (
            None,
            [("a.test", "one", "passed")],
            "::error::There is no JUnit report from the release run.\n",
        ),
        (
            [("a.test", "one", "passed")],
            None,
            "::error::This Core's runs wrote no JUnit report.\n",
        ),
        (
            [("", "a.test", "uncollected"), ("", "b.test", "module-skipped")],
            [("a.test", "one", "passed")],
            (
                "::error::The release run's reports record no tests, so there is "
                "nothing to compare this Core with.\n"
            ),
        ),
        (
            [("a.test", "one", "passed")],
            [],
            "::error::This Core's runs recorded no tests.\n",
        ),
    ],
)
def test_run_compare_stops_with_1_when_the_reports_cannot_be_compared(
    tmp_path, capsys, released_cases, candidate_cases, message
):
    released = tmp_path / "released.xml"
    candidate = tmp_path / "candidate.xml"
    if released_cases is not None:
        write_junit(released, released_cases)
    if candidate_cases is not None:
        write_junit(candidate, candidate_cases)
    summary_path = tmp_path / "summary.md"
    json_path = tmp_path / "result.json"

    arguments = compare_arguments(released, candidate, summary_path, json_path)
    assert country.run_compare(packages.US, arguments) == 1
    assert capsys.readouterr().out == message
    assert not summary_path.exists()
    assert not json_path.exists()
