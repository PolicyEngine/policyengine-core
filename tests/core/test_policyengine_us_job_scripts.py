"""The shell scripts that pr.yaml's policyengine-us jobs call.

Each test runs a script from ``.github`` as its step does, with stand-ins for
``gh`` or ``git`` first on ``PATH`` that record their arguments and answer from
files. tests/core/test_country_main_tests.py checks the steps themselves.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD_SCRIPT = ROOT / ".github" / "download-policyengine-us-release-reports.sh"
FETCH_SCRIPT = ROOT / ".github" / "fetch-policyengine-us-reference-commits.sh"
JOBS_SCRIPT = ROOT / ".github" / "check-policyengine-us-jobs-finished.sh"

REST_REPORT = "rest-python-test-timings-1/rest-python-1.xml"
MICROSIMULATION_REPORT = "simulation-test-timings/simulation-microsimulation.xml"
SPM_REPORT = "spm-test-timings/simulation-spm.xml"
EVERY_REPORT = (REST_REPORT, MICROSIMULATION_REPORT, SPM_REPORT)

OLDER_COMMIT = "a" * 40
NEWER_COMMIT = "b" * 40

# Answers `gh run list` from runs.txt, `gh run download <run>` from
# reports/<run>, and `gh api` from spm-job-id.txt and then spm-job.log. A
# missing file fails the call, as an error from GitHub does.
GH_STAND_IN = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STAND_IN_FOLDER/calls.txt"
case "$1 $2" in
  "run list") cat "$STAND_IN_FOLDER/runs.txt" ;;
  "run download") cp -R "$STAND_IN_FOLDER/reports/$3" released ;;
  "api "*/logs) cat "$STAND_IN_FOLDER/spm-job.log" ;;
  "api "*) cat "$STAND_IN_FOLDER/spm-job-id.txt" ;;
  *) exit 64 ;;
esac
"""

GIT_STAND_IN = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STAND_IN_FOLDER/calls.txt"
"""


class ScriptRun:
    """Runs a workflow script in a folder of its own, beside its stand-ins."""

    def __init__(self, folder: Path):
        self.stand_ins = folder / "stand-ins"
        self.workspace = folder / "workspace"
        self.github_output = folder / "github-output.txt"
        (self.stand_ins / "bin").mkdir(parents=True)
        self.workspace.mkdir()

    def add_command(self, name: str, script: str) -> None:
        command = self.stand_ins / "bin" / name
        command.write_text(script)
        command.chmod(0o755)

    def add_release_run(self, run: str, reports: tuple[str, ...]) -> None:
        for report in reports:
            path = self.stand_ins / "reports" / run / report
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("<testsuites/>\n")

    def calls(self) -> list[str]:
        recorded = self.stand_ins / "calls.txt"
        return recorded.read_text().splitlines() if recorded.exists() else []

    def outputs(self) -> dict[str, str]:
        lines = self.github_output.read_text().splitlines()
        return dict(line.split("=", 1) for line in lines)

    def run(self, script: Path, **environment: str) -> subprocess.CompletedProcess[str]:
        assert script.is_file(), f"{script.name} does not exist"
        return subprocess.run(
            ["bash", str(script)],
            cwd=self.workspace,
            env={
                **os.environ,
                "PATH": f"{self.stand_ins / 'bin'}{os.pathsep}{os.environ['PATH']}",
                "STAND_IN_FOLDER": str(self.stand_ins),
                "GITHUB_OUTPUT": str(self.github_output),
                **environment,
            },
            check=False,
            capture_output=True,
            text=True,
        )


@pytest.fixture
def script_run(tmp_path: Path) -> ScriptRun:
    if sys.platform == "win32":
        pytest.skip("the policyengine-us jobs run only on Ubuntu")
    if shutil.which("bash") is None:
        pytest.skip("bash is required to run the workflow scripts")
    return ScriptRun(tmp_path)


@pytest.fixture
def release_runs(script_run: ScriptRun) -> ScriptRun:
    """List two release runs, newest first; only the older has reports so far."""
    script_run.add_command("gh", GH_STAND_IN)
    (script_run.stand_ins / "runs.txt").write_text(
        f"102 {NEWER_COMMIT}\n101 {OLDER_COMMIT}\n"
    )
    (script_run.stand_ins / "spm-job-id.txt").write_text("77\n")
    (script_run.stand_ins / "spm-job.log").write_text(
        "Installing dependencies\n + policyengine-core==3.49.1\n"
    )
    script_run.add_release_run("101", EVERY_REPORT)
    return script_run


def test_the_newest_release_run_with_every_report_is_chosen(release_runs: ScriptRun):
    release_runs.add_release_run("102", EVERY_REPORT)

    result = release_runs.run(DOWNLOAD_SCRIPT)

    assert result.returncode == 0, result.stderr
    assert release_runs.outputs()["run"] == "102"
    assert release_runs.outputs()["sha"] == NEWER_COMMIT
    for report in EVERY_REPORT:
        assert (release_runs.workspace / "released" / report).is_file()
    assert "::warning::" not in result.stdout


@pytest.mark.parametrize("missing", EVERY_REPORT)
def test_a_release_run_lacking_a_report_is_passed_over(
    release_runs: ScriptRun, missing: str
):
    release_runs.add_release_run(
        "102", tuple(report for report in EVERY_REPORT if report != missing)
    )

    result = release_runs.run(DOWNLOAD_SCRIPT)

    assert result.returncode == 0, result.stderr
    assert release_runs.outputs()["run"] == "101"
    assert release_runs.outputs()["sha"] == OLDER_COMMIT
    assert result.stdout.splitlines() == [
        "::warning::Release run 102 lacks a Python test report; trying an earlier one."
    ]


def test_the_release_run_list_asks_for_first_attempts_of_successful_releases(
    release_runs: ScriptRun,
):
    release_runs.run(DOWNLOAD_SCRIPT)

    assert release_runs.calls()[0] == (
        "run list --repo PolicyEngine/policyengine-us --workflow push.yaml "
        "--branch main --status success --limit 40 "
        "--json databaseId,displayTitle,attempt,headSha --jq "
        '[.[] | select(.displayTitle == "Update PolicyEngine US" and .attempt == 1)]'
        '[:3][] | "\\(.databaseId) \\(.headSha)"'
    )


def test_the_download_asks_for_the_three_kinds_of_report(release_runs: ScriptRun):
    release_runs.run(DOWNLOAD_SCRIPT)

    downloads = [call for call in release_runs.calls() if "run download" in call]
    assert downloads[-1] == (
        "run download 101 --repo PolicyEngine/policyengine-us --dir released "
        "--pattern rest-python-test-timings-* --pattern simulation-test-timings "
        "--pattern spm-test-timings"
    )


def test_no_release_run_with_every_report_fails(release_runs: ScriptRun):
    shutil.rmtree(release_runs.stand_ins / "reports")

    result = release_runs.run(DOWNLOAD_SCRIPT)

    assert result.returncode == 1
    assert result.stdout.splitlines()[-1] == (
        "::error::No recent successful policyengine-us release run has every "
        "Python test report."
    )
    assert not release_runs.github_output.exists()


def test_the_baseline_names_the_core_version_from_the_spm_log(
    release_runs: ScriptRun,
):
    release_runs.run(DOWNLOAD_SCRIPT)

    find_job, read_log = release_runs.calls()[-2:]
    assert find_job.startswith(
        "api repos/PolicyEngine/policyengine-us/actions/runs/101/jobs?per_page=100 "
    )
    assert 'select(.name == "Full Suite - SPM")' in find_job
    assert read_log == "api repos/PolicyEngine/policyengine-us/actions/jobs/77/logs"
    assert release_runs.outputs()["baseline"] == (
        "policyengine-us release run [101](https://github.com/PolicyEngine/"
        "policyengine-us/actions/runs/101) at `aaaaaaa`, with Core 3.49.1"
    )


def test_the_baseline_leaves_out_the_core_version_when_the_log_lacks_it(
    release_runs: ScriptRun,
):
    (release_runs.stand_ins / "spm-job.log").write_text("Installing dependencies\n")

    result = release_runs.run(DOWNLOAD_SCRIPT)

    assert result.returncode == 0, result.stderr
    assert release_runs.outputs()["baseline"].endswith("at `aaaaaaa`")


@pytest.mark.parametrize(
    "missing", [["spm-job.log"], ["spm-job-id.txt", "spm-job.log"]]
)
def test_a_missing_spm_job_or_log_does_not_stop_the_comparison(
    release_runs: ScriptRun, missing: list[str]
):
    for name in missing:
        (release_runs.stand_ins / name).unlink()

    result = release_runs.run(DOWNLOAD_SCRIPT)

    assert result.returncode == 0, result.stderr
    assert release_runs.outputs()["run"] == "101"
    assert release_runs.outputs()["baseline"].endswith("at `aaaaaaa`")


def write_python_tests_workflow(script_run: ScriptRun, *commands: str) -> None:
    workflows = script_run.workspace / ".github" / "workflows"
    workflows.mkdir(parents=True)
    steps = "".join(f"      - run: {command}\n" for command in commands)
    (workflows / "python-tests.yaml").write_text(f"jobs:\n  tests:\n{steps}")


def test_each_reference_commit_is_fetched_once(script_run: ScriptRun):
    script_run.add_command("git", GIT_STAND_IN)
    fetch = "git fetch --no-tags --depth=1 origin"
    write_python_tests_workflow(
        script_run,
        f"{fetch} {NEWER_COMMIT}",
        f"{fetch} {OLDER_COMMIT}",
        f"{fetch} {NEWER_COMMIT}",
    )

    result = script_run.run(FETCH_SCRIPT)

    assert result.returncode == 0, result.stderr
    assert script_run.calls() == [
        f"fetch --no-tags --depth=1 origin {OLDER_COMMIT}",
        f"fetch --no-tags --depth=1 origin {NEWER_COMMIT}",
    ]


def test_no_reference_commit_fetches_nothing(script_run: ScriptRun):
    script_run.add_command("git", GIT_STAND_IN)
    write_python_tests_workflow(script_run, "make test-microsimulation")

    result = script_run.run(FETCH_SCRIPT)

    assert result.returncode == 0, result.stderr
    assert script_run.calls() == []


def test_a_failed_fetch_fails_the_step(script_run: ScriptRun):
    script_run.add_command("git", "#!/usr/bin/env bash\nexit 128\n")
    write_python_tests_workflow(
        script_run, f"git fetch --no-tags --depth=1 origin {OLDER_COMMIT}"
    )

    assert script_run.run(FETCH_SCRIPT).returncode == 128


FINISHED_JOBS = {
    "REST": "success",
    "MICROSIMULATION": "success",
    "SPM": "success",
    "CONTRIB": "success",
}


def test_finished_jobs_pass(script_run: ScriptRun):
    result = script_run.run(JOBS_SCRIPT, **FINISHED_JOBS)

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("variable", "job"),
    [
        ("REST", "Rest Python"),
        ("MICROSIMULATION", "Microsimulation"),
        ("SPM", "SPM"),
        ("CONTRIB", "Contrib Python"),
    ],
)
def test_an_unfinished_job_is_reported(script_run: ScriptRun, variable: str, job: str):
    result = script_run.run(JOBS_SCRIPT, **{**FINISHED_JOBS, variable: "cancelled"})

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        f"::error::The {job} job did not finish: cancelled."
    ]


def test_every_unfinished_job_is_reported(script_run: ScriptRun):
    results = {**FINISHED_JOBS, "REST": "failure", "CONTRIB": "skipped"}

    result = script_run.run(JOBS_SCRIPT, **results)

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "::error::The Rest Python job did not finish: failure.",
        "::error::The Contrib Python job did not finish: skipped.",
    ]
