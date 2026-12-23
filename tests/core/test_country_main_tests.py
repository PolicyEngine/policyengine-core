"""The policyengine-us jobs blame Core only for the tests Core breaks.

They run policyengine-us main's Python tests with the Core under test and
compare them with the JUnit reports of policyengine-us's latest successful
release run (.github/country_main_tests.py). These tests check the run's exit
handling on real pytest runs, the comparison on synthetic JUnit reports, the
report on the PR, and the jobs' steps.
"""

import importlib.util
import json
import sys
import urllib.error
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "country_main_tests.py"
WORKFLOW = ROOT / ".github" / "workflows" / "pr.yaml"
SETUP = ROOT / ".github" / "actions" / "policyengine-us-main" / "action.yaml"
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
    assert country.check_install(command) == status
    warned = "::warning::policyengine-us main does not accept" in capfd.readouterr().out
    assert warned == (bool(lines) and status == 0)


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
        "t::f": "passed",
        "::m.test_x": "failed",  # m/test_x.py did not collect
        "n.test_z::test_w": "passed",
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
    }
    assert country.compare(released, candidate, {"m.test_x"}, {"n.test_z"}) == {
        "broken": ["::n.test_z", "t::a", "t::c", "t::d"],
        "uncollected": ["n.test_z::test_w"],
        "missing": ["t::gone"],
        "skipped": ["t::f"],
        "unsure": ["m.test_x::test_y"],
        "both": ["t::b"],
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
            "the release run could not collect its file: t.test_b::test_y",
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
            ["compare", str(released), str(candidate), "--summary", str(summary)]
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
    arguments = ["compare", str(released), str(candidate), "--baseline", baseline]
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


def test_the_summary_lists_at_most_a_set_number_of_tests_per_kind():
    tests = [f"t::{index:04}" for index in range(country.SUMMARY_LISTED + 5)]
    result = {key: [] for key in ("broken", "uncollected", "skipped", "unsure")}
    result.update(missing=tests, both=[])
    text = country.summary(dict.fromkeys(tests, "passed"), {}, result)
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
    "body": f"{country.MARKER}\nold result",
}


def compared(tmp_path, candidate_outcome):
    junit(tmp_path / "released.xml", [("t", "a", "passed")])
    junit(tmp_path / "candidate.xml", [("t", "a", candidate_outcome)])
    result = tmp_path / "result.json"
    arguments = [
        "compare",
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
    assert country.report(result, ENV, github) == 0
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
    assert payload["body"].startswith(country.MARKER)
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
    assert country.report(compared(tmp_path, "failed"), ENV, github) == 0
    assert "::warning::Could not report on the PR" in capsys.readouterr().out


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
        "PolicyEngineUSSPM": "Run the SPM tests",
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
        == "uv run --frozen --no-sync make test-microsimulation"
    )
    assert (
        steps_of("PolicyEngineUSSPM")["Run the SPM tests"]["run"]
        == "uv run --frozen --no-sync make test-other-python-spm"
    )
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
        "python3 core/.github/country_main_tests.py compare released candidate "
        '--baseline "$BASELINE" --summary "$GITHUB_STEP_SUMMARY" --json result.json'
    )
    assert compare["env"]["BASELINE"] == (
        "${{ needs.PolicyEngineUSPlan.outputs.baseline }}"
    )
    # The result goes on the PR's head commit as a check, and as a comment.
    report = steps["Report the result on the PR"]
    assert (
        report["run"] == "python3 core/.github/country_main_tests.py report result.json"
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
