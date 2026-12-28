"""The shell scripts the policyengine-us and policyengine-uk jobs run, and others.

get-changelog-diff.sh is the other one tested here.

update-version.sh is tested in test_dependabot.py, and publish-git-tag.sh in
test_release_tagging.py.

Each test runs a script with bash in a temporary GitHub Actions workspace, with
stand-in gh, uv, python, sudo and git commands first on PATH. A stand-in
records the arguments it gets and then does only what its test gives it to
do, so no test reaches the network. The git stand-in hands every call except
``remote add`` and ``fetch`` to the real git, which runs in a temporary
repository.
"""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GITHUB = ROOT / ".github"
POLICYENGINE_US = "PolicyEngine/policyengine-us"
POLICYENGINE_UK = "PolicyEngine/policyengine-uk"
# Two policyengine-us commits, as gh and git name them.
FIRST_COMMIT = "1" * 40
SECOND_COMMIT = "2" * 40
# A stand-in ends each argument it records with NUL, and each call with a line
# break after that.
CALL_END = "\0\n"
# The stand-ins that only record their calls, unless a test gives them more to do.
RECORDING_STAND_INS = ("gh", "uv", "python", "sudo")
# The Python code install-core-into-policyengine-us.sh runs in policyengine-us's
# environment to check that this core was installed from its checkout.
INSTALLED_FROM_CHECKOUT = (
    "import json; from importlib.metadata import distribution; "
    "url = json.loads(distribution('policyengine-core')"
    ".read_text('direct_url.json'))['url']; "
    "print(url); assert url.startswith('file://'), url"
)


@pytest.fixture(autouse=True)
def skip_on_windows():
    if sys.platform == "win32":
        pytest.skip("the Bash release script is not exercised by Windows jobs")


def environment_without_git_variables() -> dict[str, str]:
    """Return this process's environment without the GIT_ variables a git hook sets."""
    return {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }


def real_git() -> str:
    """Return the path of the git that the git stand-in hands calls to."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is required to run the scripts that call it")
    return git


class Workspace:
    """A temporary GitHub Actions workspace with stand-in commands first on PATH.

    It holds an empty policyengine-us checkout. Every stand-in records its
    call; git hands calls other than ``remote add`` and ``fetch`` to the real
    git, and the others succeed without doing anything else.
    """

    def __init__(self, root: Path):
        self.root = root
        self.policyengine_us = root / "policyengine-us"
        self.policyengine_us.mkdir()
        self.bin = root / "stand-in-bin"
        self.bin.mkdir()
        self.calls_file = root / "calls.log"
        self.calls_file.touch()
        self.github_output = root / "github-output.txt"
        self.github_output.touch()
        # An empty git configuration, so the user's own can't change git's output.
        self.git_config = root / "gitconfig"
        self.git_config.touch()
        for name in RECORDING_STAND_INS:
            self.stand_in(name)
        self.stand_in(
            "git",
            'if [ "$1" = fetch ] || { [ "$1" = remote ] && [ "$2" = add ]; }; then\n'
            "  exit 0\n"
            "fi\n"
            f'exec {shlex.quote(real_git())} "$@"',
        )

    def stand_in(self, name: str, body: str = "") -> None:
        """Put a command first on PATH that records its arguments, then runs body."""
        command = self.bin / name
        command.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s\\0" {name} "$@" >> "$STAND_IN_CALLS"\n'
            'printf "\\n" >> "$STAND_IN_CALLS"\n'
            f"{body}\n"
        )
        command.chmod(0o755)

    def run(
        self, script: str, cwd: Path, **variables: str
    ) -> subprocess.CompletedProcess[str]:
        """Run .github/<script> with bash from cwd, as its step does."""
        environment = environment_without_git_variables()
        environment.update(
            PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            STAND_IN_CALLS=str(self.calls_file),
            GITHUB_OUTPUT=str(self.github_output),
            GIT_CONFIG_GLOBAL=str(self.git_config),
            GIT_CONFIG_NOSYSTEM="1",
            **variables,
        )
        return subprocess.run(
            ["bash", str(GITHUB / script)],
            cwd=cwd,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def calls(self) -> list[tuple[str, ...]]:
        """Return each call the stand-ins got, as the command and its arguments."""
        return [
            tuple(call.split("\0"))
            for call in self.calls_file.read_text().split(CALL_END)
            if call
        ]


# --- download-policyengine-us-reports.sh (PolicyEngineUSPlan) -----------------


def release_runs_gh(complete_runs: str, spm_log: str) -> str:
    """Return a gh stand-in for policyengine-us's release runs 101 and 102.

    ``gh run download`` keeps every Python test report only for the runs that
    complete_runs lists, and only the microsimulation report for the others.
    Each download also leaves a file naming its run. The SPM job of run 102 is
    job 555, whose log reads spm_log.
    """
    jobs = f"repos/{POLICYENGINE_US}/actions/runs/102/jobs?per_page=100"
    return f"""
case "$1 $2" in
  "run list")
    printf "%s\\n" "101 {FIRST_COMMIT}" "102 {SECOND_COMMIT}"
    ;;
  "run download")
    mkdir -p released/simulation-test-timings
    touch "released/run-$3" \\
      released/simulation-test-timings/simulation-microsimulation.xml
    case " {complete_runs} " in
      *" $3 "*)
        mkdir -p released/rest-python-test-timings-1 released/spm-test-timings
        touch released/rest-python-test-timings-1/rest-python-1.xml \\
          released/spm-test-timings/simulation-spm.xml
        ;;
    esac
    ;;
  "api {jobs}")
    echo 555
    ;;
  "api repos/{POLICYENGINE_US}/actions/jobs/555/logs")
    printf "%s\\n" {shlex.quote(spm_log)}
    ;;
esac
"""


RUN_LIST = (
    "gh",
    "run",
    "list",
    "--repo",
    POLICYENGINE_US,
    "--workflow",
    "push.yaml",
    "--branch",
    "main",
    "--status",
    "success",
    "--limit",
    "40",
    "--json",
    "databaseId,displayTitle,attempt,headSha",
    "--jq",
    (
        '[.[] | select(.displayTitle == "Update PolicyEngine US" and .attempt == 1)]'
        '[:3][] | "\\(.databaseId) \\(.headSha)"'
    ),
)
NO_COMPLETE_RUN = (
    "::error::No recent successful policyengine-us release run has every "
    "Python test report."
)


def missing_report_warning(run: str) -> str:
    """Return the warning for a release run that lacks a Python test report."""
    return (
        f"::warning::Release run {run} lacks a Python test report; trying an "
        "earlier one."
    )


def run_download(run: str) -> tuple[str, ...]:
    """Return the call that downloads a release run's Python test reports."""
    return (
        "gh",
        "run",
        "download",
        run,
        "--repo",
        POLICYENGINE_US,
        "--dir",
        "released",
        "--pattern",
        "rest-python-test-timings-*",
        "--pattern",
        "simulation-test-timings",
        "--pattern",
        "spm-test-timings",
    )


@pytest.mark.parametrize(
    ("spm_log", "core_in_baseline"),
    [
        ("+ policyengine-core==3.49.12\n+ numpy==2.4.2", ", with Core 3.49.12"),
        ("The log names no Core release.", ""),
    ],
)
def test_download_reports_keeps_the_newest_run_with_every_report(
    tmp_path, spm_log, core_in_baseline
):
    workspace = Workspace(tmp_path)
    workspace.stand_in("gh", release_runs_gh(complete_runs="102", spm_log=spm_log))
    result = workspace.run("download-policyengine-us-reports.sh", workspace.root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [missing_report_warning("101")]
    run_url = f"https://github.com/{POLICYENGINE_US}/actions/runs/102"
    assert workspace.github_output.read_text() == (
        "run=102\n"
        f"sha={SECOND_COMMIT}\n"
        f"baseline=policyengine-us release run [102]({run_url}) at "
        f"`{SECOND_COMMIT[:7]}`{core_in_baseline}\n"
    )
    assert workspace.calls() == [
        RUN_LIST,
        run_download("101"),
        run_download("102"),
        (
            "gh",
            "api",
            f"repos/{POLICYENGINE_US}/actions/runs/102/jobs?per_page=100",
            "--jq",
            '.jobs[] | select(.name == "Full Suite - SPM") | .id',
        ),
        ("gh", "api", f"repos/{POLICYENGINE_US}/actions/jobs/555/logs"),
    ]
    # Run 101's partial download is removed before run 102's.
    released = workspace.root / "released"
    assert not (released / "run-101").exists()
    assert (released / "run-102").exists()


def test_download_reports_fails_when_no_run_has_every_report(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stand_in("gh", release_runs_gh(complete_runs="", spm_log=""))
    result = workspace.run("download-policyengine-us-reports.sh", workspace.root)
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        missing_report_warning("101"),
        missing_report_warning("102"),
        NO_COMPLETE_RUN,
    ]
    assert workspace.github_output.read_text() == ""
    assert workspace.calls() == [RUN_LIST, run_download("101"), run_download("102")]


# The Python test reports a release run must have, as the download script
# checks for them.
REPORT_FILES = {
    "rest": "released/rest-python-test-timings-1/rest-python-1.xml",
    "microsimulation": (
        "released/simulation-test-timings/simulation-microsimulation.xml"
    ),
    "spm": "released/spm-test-timings/simulation-spm.xml",
}


def gh_with_one_report_missing(missing_report: str) -> str:
    """Return a gh stand-in whose run 101 lacks one report, and run 102 has all."""
    every_report = " ".join(REPORT_FILES.values())
    first_run_reports = " ".join(
        report for name, report in REPORT_FILES.items() if name != missing_report
    )
    return f"""
case "$1 $2" in
  "run list")
    printf "%s\\n" "101 {FIRST_COMMIT}" "102 {SECOND_COMMIT}"
    ;;
  "run download")
    reports="{every_report}"
    [ "$3" = 101 ] && reports="{first_run_reports}"
    for report in $reports; do
      mkdir -p "$(dirname "$report")"
      touch "$report"
    done
    ;;
esac
"""


@pytest.mark.parametrize("missing_report", list(REPORT_FILES))
def test_download_reports_skips_a_run_that_lacks_one_report(tmp_path, missing_report):
    workspace = Workspace(tmp_path)
    workspace.stand_in("gh", gh_with_one_report_missing(missing_report))
    result = workspace.run("download-policyengine-us-reports.sh", workspace.root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [missing_report_warning("101")]
    assert workspace.github_output.read_text().startswith("run=102\n")


# --- run-policyengine-us-rest-shard.sh (PolicyEngineUSRest) -------------------


@pytest.mark.parametrize("uv_exit_status", [0, 1])
def test_rest_shard_runs_policyengine_uss_shard_runner(tmp_path, uv_exit_status):
    workspace = Workspace(tmp_path)
    workspace.stand_in(
        "uv", f'echo "processes: $REST_PYTHON_PROCESSES"\nexit {uv_exit_status}'
    )
    result = workspace.run(
        "run-policyengine-us-rest-shard.sh",
        workspace.policyengine_us,
        REST_PYTHON_PROCESSES="3",
    )
    # A failing test fails the step, which the job's continue-on-error keeps
    # from failing the job.
    assert result.returncode == uv_exit_status
    assert result.stdout == "processes: 3\n"
    assert (workspace.root / "candidate").is_dir()
    assert workspace.calls() == [
        (
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "python",
            "policyengine_us/tests/rest_python_shards.py",
            "run",
            "--report-dir",
            "../candidate",
        )
    ]


# --- fetch-policyengine-us-test-commits.sh (PolicyEngineUSMicrosimulation) ----


def write_python_tests_workflow(workspace: Workspace, text: str) -> None:
    """Write policyengine-us's .github/workflows/python-tests.yaml."""
    workflows = workspace.policyengine_us / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "python-tests.yaml").write_text(text)


def test_fetch_test_commits_fetches_each_commit_once(tmp_path):
    workspace = Workspace(tmp_path)
    write_python_tests_workflow(
        workspace,
        f"      - run: git fetch --no-tags --depth=1 origin {SECOND_COMMIT}\n"
        f"      - run: git fetch --no-tags --depth=1 origin {FIRST_COMMIT}\n"
        f"      - run: git fetch --no-tags --depth=1 origin {SECOND_COMMIT}\n"
        "      - run: git fetch --no-tags --depth=1 origin main\n",
    )
    result = workspace.run(
        "fetch-policyengine-us-test-commits.sh", workspace.policyengine_us
    )
    assert result.returncode == 0, result.stderr
    assert workspace.calls() == [
        ("git", "fetch", "--no-tags", "--depth=1", "origin", FIRST_COMMIT),
        ("git", "fetch", "--no-tags", "--depth=1", "origin", SECOND_COMMIT),
    ]


@pytest.mark.parametrize("workflow_text", [None, "jobs: {}\n"])
def test_fetch_test_commits_fetches_nothing_when_the_tests_name_no_commit(
    tmp_path, workflow_text
):
    workspace = Workspace(tmp_path)
    if workflow_text is not None:
        write_python_tests_workflow(workspace, workflow_text)
    result = workspace.run(
        "fetch-policyengine-us-test-commits.sh", workspace.policyengine_us
    )
    assert result.returncode == 0, result.stderr
    assert workspace.calls() == []


def test_fetch_test_commits_fails_when_a_fetch_fails(tmp_path):
    workspace = Workspace(tmp_path)
    write_python_tests_workflow(
        workspace,
        f"      - run: git fetch --no-tags --depth=1 origin {FIRST_COMMIT}\n"
        f"      - run: git fetch --no-tags --depth=1 origin {SECOND_COMMIT}\n",
    )
    workspace.stand_in("git", "exit 128")
    result = workspace.run(
        "fetch-policyengine-us-test-commits.sh", workspace.policyengine_us
    )
    assert result.returncode == 128
    assert workspace.calls() == [
        ("git", "fetch", "--no-tags", "--depth=1", "origin", FIRST_COMMIT)
    ]


# --- run-policyengine-us-contrib-tests.sh (PolicyEngineUSContrib) -------------


@pytest.mark.parametrize("python_exit_status", [0, 1])
def test_contrib_tests_run_every_contrib_test_file(tmp_path, python_exit_status):
    workspace = Workspace(tmp_path)
    contrib = workspace.policyengine_us / "policyengine_us/tests/policy/contrib"
    for name in (
        "snap/test_snap.py",
        "ctc/test_ctc.py",
        "ctc/conftest.py",
        "ctc/helpers.py",
    ):
        (contrib / name).parent.mkdir(parents=True, exist_ok=True)
        (contrib / name).write_text("")
    workspace.stand_in("python", f"exit {python_exit_status}")
    result = workspace.run(
        "run-policyengine-us-contrib-tests.sh", workspace.policyengine_us
    )
    assert result.returncode == python_exit_status
    assert (workspace.root / "contrib.txt").read_text() == (
        "policyengine_us/tests/policy/contrib/ctc/test_ctc.py\n"
        "policyengine_us/tests/policy/contrib/snap/test_snap.py\n"
    )
    assert workspace.calls() == [
        (
            "python",
            "../core/.github/country_main_tests.py",
            "run",
            "../contrib.txt",
            "../candidate/contrib-python.xml",
        )
    ]


# --- check-policyengine-us-jobs-finished.sh (PolicyEngineUSCompare) -----------


@pytest.mark.parametrize(
    ("job_results", "expected_errors"),
    [
        (
            {
                "REST": "success",
                "MICROSIMULATION": "success",
                "SPM": "success",
                "CONTRIB": "success",
            },
            [],
        ),
        (
            {
                "REST": "failure",
                "MICROSIMULATION": "success",
                "SPM": "cancelled",
                "CONTRIB": "skipped",
            },
            [
                "::error::The Rest Python job did not finish: failure.",
                "::error::The SPM job did not finish: cancelled.",
                "::error::The Contrib Python job did not finish: skipped.",
            ],
        ),
        (
            {
                "REST": "success",
                "MICROSIMULATION": "failure",
                "SPM": "success",
                "CONTRIB": "success",
            },
            ["::error::The Microsimulation job did not finish: failure."],
        ),
    ],
)
def test_jobs_finished_check_fails_on_each_test_job_that_did_not_succeed(
    tmp_path, job_results, expected_errors
):
    workspace = Workspace(tmp_path)
    result = workspace.run(
        "check-policyengine-us-jobs-finished.sh", workspace.root, **job_results
    )
    assert result.stdout.splitlines() == expected_errors
    assert result.returncode == (1 if expected_errors else 0)
    assert workspace.calls() == []


# --- download-policyengine-uk-outcomes.sh (PolicyEngineUKPlan) ---------------

# The commits two policyengine-uk release runs tested: each run's version
# commit, which its release-manifest artifact names.
UK_RELEASE_COMMITS = {"202": "a" * 40, "203": "b" * 40}
UK_RUN_LIST = (
    "gh",
    "run",
    "list",
    "--repo",
    POLICYENGINE_UK,
    "--workflow",
    "versioning.yaml",
    "--branch",
    "main",
    "--status",
    "success",
    "--limit",
    "40",
    "--json",
    "databaseId,attempt,event",
    "--jq",
    '.[] | select(.attempt == 1 and .event != "pull_request") | .databaseId',
)
UK_LOCK = """[[package]]
name = "policyengine-core"
version = "3.49.22"

[[package]]
name = "policyengine-uk"
version = "3.11.1"
"""


def outcome_artifacts(shards: int, *, expired: bool = False) -> str:
    """Return the lines gh gives for a run's test-outcomes artifacts."""
    return "\n".join(
        f"test-outcomes-{shard} {str(expired).lower()}"
        for shard in range(1, shards + 1)
    )


def uk_release_runs_gh(artifacts: dict[str, str], missing: str = "") -> str:
    """Return a gh stand-in for policyengine-uk's release runs 201, 202 and 203.

    ``artifacts`` gives the "name expired" lines of each run's test-outcomes
    artifacts; a run it leaves out has none. ``gh run download`` writes the
    release manifest and the outcome logs of shards 1 to 20, except the files
    ``missing`` names, given as "<run>:<path>".
    """
    cases = "\n".join(
        f'  "api repos/{POLICYENGINE_UK}/actions/runs/{run}/artifacts?per_page=100")\n'
        f"    printf '%s\\n' {shlex.quote(lines)}\n"
        "    ;;"
        for run, lines in artifacts.items()
    )
    commits = " ".join(f"{run}:{sha}" for run, sha in UK_RELEASE_COMMITS.items())
    return f"""
case "$1 $2" in
  "run list")
    printf "%s\\n" 201 202 203
    ;;
{cases}
  "run download")
    if [ "$8" = --name ]; then
      for entry in {commits}; do
        if [ "${{entry%%:*}}" = "$3" ]; then
          mkdir -p release
          printf '{{"package": "policyengine-uk", "sha": "%s"}}\\n' "${{entry#*:}}" \\
            > release/manifest.json
        fi
      done
    else
      for shard in $(seq 1 20); do
        file="released/test-outcomes-$shard/outcomes-$shard.jsonl"
        [ "$3:$file" = {shlex.quote(missing)} ] && continue
        mkdir -p "$(dirname "$file")"
        touch "$file"
      done
    fi
    ;;
  "api repos/{POLICYENGINE_UK}/contents/uv.lock?ref="*)
    printf "%s" {shlex.quote(UK_LOCK)}
    ;;
esac
"""


def uk_artifacts_call(run: str) -> tuple[str, ...]:
    """Return the call that lists a release run's test-outcomes artifacts."""
    return (
        "gh",
        "api",
        f"repos/{POLICYENGINE_UK}/actions/runs/{run}/artifacts?per_page=100",
        "--jq",
        (
            '.artifacts[] | select(.name | startswith("test-outcomes-")) '
            '| "\\(.name) \\(.expired)"'
        ),
    )


def uk_downloads(run: str) -> list[tuple[str, ...]]:
    """Return the calls that download a release run's manifest and outcomes."""
    patterns = []
    for shard in range(1, 21):
        patterns += ["--pattern", f"test-outcomes-{shard}"]
    return [
        (
            "gh",
            "run",
            "download",
            run,
            "--repo",
            POLICYENGINE_UK,
            "--dir",
            "release",
            "--name",
            "release-manifest",
        ),
        (
            "gh",
            "run",
            "download",
            run,
            "--repo",
            POLICYENGINE_UK,
            "--dir",
            "released",
            *patterns,
        ),
    ]


def uk_lock_call(sha: str) -> tuple[str, ...]:
    """Return the call that reads policyengine-uk's uv.lock at a commit."""
    return (
        "gh",
        "api",
        f"repos/{POLICYENGINE_UK}/contents/uv.lock?ref={sha}",
        "-H",
        "Accept: application/vnd.github.raw",
    )


def uk_baseline(run: str) -> str:
    sha = UK_RELEASE_COMMITS[run]
    run_url = f"https://github.com/{POLICYENGINE_UK}/actions/runs/{run}"
    return (
        f"baseline=policyengine-uk release run [{run}]({run_url}) at "
        f"`{sha[:7]}`, with Core 3.49.22\n"
    )


def test_download_outcomes_keeps_the_newest_run_that_tested_a_release(tmp_path):
    workspace = Workspace(tmp_path)
    # Run 201 released nothing, so it kept no test outcomes.
    workspace.stand_in("gh", uk_release_runs_gh({"202": outcome_artifacts(23)}))
    result = workspace.run("download-policyengine-uk-outcomes.sh", workspace.root)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    sha = UK_RELEASE_COMMITS["202"]
    assert workspace.github_output.read_text() == f"sha={sha}\n" + uk_baseline("202")
    assert workspace.calls() == [
        UK_RUN_LIST,
        uk_artifacts_call("201"),
        uk_artifacts_call("202"),
        *uk_downloads("202"),
        uk_lock_call(sha),
    ]
    released = workspace.root / "released"
    assert sorted(path.name for path in released.iterdir()) == sorted(
        f"test-outcomes-{shard}" for shard in range(1, 21)
    )


def test_download_outcomes_skips_a_run_that_lacks_an_outcome_log(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stand_in(
        "gh",
        uk_release_runs_gh(
            {"202": outcome_artifacts(23), "203": outcome_artifacts(23)},
            missing="202:released/test-outcomes-5/outcomes-5.jsonl",
        ),
    )
    result = workspace.run("download-policyengine-uk-outcomes.sh", workspace.root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        (
            "::warning::Release run 202 lacks a test outcome log or its manifest; "
            "trying an earlier one."
        )
    ]
    sha = UK_RELEASE_COMMITS["203"]
    assert workspace.github_output.read_text() == f"sha={sha}\n" + uk_baseline("203")
    # Run 202's partial download is removed before run 203's.
    assert workspace.calls()[-1] == uk_lock_call(sha)


@pytest.mark.parametrize(
    ("artifacts", "expected_error"),
    [
        (
            {"202": outcome_artifacts(10)},
            (
                "::error::policyengine-uk's release run 202 kept 10 test outcome "
                "artifacts, not test-outcomes-1 to test-outcomes-23: its tests are "
                "split differently now, so PolicyEngineUKPython's shards need to "
                "change with them."
            ),
        ),
        (
            {"202": outcome_artifacts(23, expired=True)},
            (
                "::error::No successful policyengine-uk release run from the last 7 "
                "days has the test outcomes of shards 1 to 20."
            ),
        ),
        (
            {},
            (
                "::error::No successful policyengine-uk release run from the last 7 "
                "days has the test outcomes of shards 1 to 20."
            ),
        ),
    ],
    ids=["shards-changed", "outcomes-expired", "nothing-released"],
)
def test_download_outcomes_fails_without_a_comparable_run(
    tmp_path, artifacts, expected_error
):
    workspace = Workspace(tmp_path)
    workspace.stand_in("gh", uk_release_runs_gh(artifacts))
    result = workspace.run("download-policyengine-uk-outcomes.sh", workspace.root)
    assert result.returncode == 1
    assert result.stdout.splitlines()[-1] == expected_error
    assert workspace.github_output.read_text() == ""
    assert not any(call[:3] == ("gh", "run", "download") for call in workspace.calls())


# --- run-policyengine-uk-python-shard.sh (PolicyEngineUKPython) ---------------

UK_LEFT_OUT = (
    "policyengine_uk/tests/code_health/test_core_version_gate.py"
    "::test_the_installed_core_is_qualified"
)


@pytest.mark.parametrize("uv_exit_status", [0, 1])
def test_python_shard_runs_policyengine_uks_shard_command(tmp_path, uv_exit_status):
    workspace = Workspace(tmp_path)
    checkout = workspace.root / "policyengine-uk"
    checkout.mkdir()
    workspace.stand_in("uv", f"exit {uv_exit_status}")
    result = workspace.run("run-policyengine-uk-python-shard.sh", checkout, SHARD="3")
    # A failing test fails the step, which the job's continue-on-error keeps
    # from failing the job.
    assert result.returncode == uv_exit_status
    assert workspace.calls() == [
        (
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "pytest",
            "policyengine_uk/tests",
            "-c",
            "pyproject.toml",
            "-p",
            "no:cacheprovider",
            # Core's plugin: a failing property test isn't shrunk, which
            # could exhaust the runner's memory.
            "-p",
            "no_hypothesis_shrinking",
            "-p",
            "pytest_outcome_log",
            "--outcome-log=../candidate/outcomes-3.jsonl",
            "-o",
            "xfail_strict=true",
            "--maxfail=0",
            "-n",
            "4",
            "--dist",
            "worksteal",
            "--shard",
            "3/23",
            "--dataset-shards",
            "3",
            "--continue-on-collection-errors",
            "--deselect",
            UK_LEFT_OUT,
        )
    ]


def test_python_shard_needs_its_shard_number(tmp_path):
    workspace = Workspace(tmp_path)
    checkout = workspace.root / "policyengine-uk"
    checkout.mkdir()
    result = workspace.run("run-policyengine-uk-python-shard.sh", checkout)
    assert result.returncode != 0
    assert "SHARD: Set SHARD to the shard number, 1 to 20" in result.stderr
    assert workspace.calls() == []


# --- run-policyengine-uk-yaml-tests.sh (PolicyEngineUKYAML) -------------------


@pytest.mark.parametrize(
    ("uv_exit_status", "expected_status"),
    # pytest exits 1 when a test fails, which compare sorts out; any other
    # failing status means the tests stopped before they all ran, and the
    # release run kept no record of them to show which did not.
    [(0, 0), (1, 0), (2, 2), (4, 4)],
)
def test_yaml_tests_fail_only_when_they_stop_early(
    tmp_path, uv_exit_status, expected_status
):
    workspace = Workspace(tmp_path)
    checkout = workspace.root / "policyengine-uk"
    checkout.mkdir()
    workspace.stand_in("uv", f"exit {uv_exit_status}")
    result = workspace.run("run-policyengine-uk-yaml-tests.sh", checkout)
    assert result.returncode == expected_status
    expected_errors = (
        [
            (
                "::error::The YAML policy tests stopped before they all ran: "
                f"policyengine-core test exited {uv_exit_status}."
            )
        ]
        if expected_status
        else []
    )
    assert result.stdout.splitlines() == expected_errors
    assert workspace.calls() == [
        (
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "policyengine-core",
            "test",
            "policyengine_uk/tests/policy",
            "-c",
            "policyengine_uk",
        )
    ]


# --- check-policyengine-uk-jobs-finished.sh (PolicyEngineUKCompare) -----------


@pytest.mark.parametrize(
    ("job_results", "expected_errors"),
    [
        ({"PYTHON_TESTS": "success", "YAML_TESTS": "success"}, []),
        (
            {"PYTHON_TESTS": "failure", "YAML_TESTS": "success"},
            ["::error::The policyengine-uk Python job did not finish: failure."],
        ),
        (
            {"PYTHON_TESTS": "cancelled", "YAML_TESTS": "skipped"},
            [
                "::error::The policyengine-uk Python job did not finish: cancelled.",
                "::error::The policyengine-uk YAML job did not finish: skipped.",
            ],
        ),
    ],
)
def test_policyengine_uk_jobs_finished_check_fails_on_each_job_that_did_not_succeed(
    tmp_path, job_results, expected_errors
):
    workspace = Workspace(tmp_path)
    result = workspace.run(
        "check-policyengine-uk-jobs-finished.sh", workspace.root, **job_results
    )
    assert result.stdout.splitlines() == expected_errors
    assert result.returncode == (1 if expected_errors else 0)
    assert workspace.calls() == []


# --- update-certificate-authorities.sh (the policyengine-us-main action) ------


def test_certificate_authorities_are_upgraded_with_apt(tmp_path):
    workspace = Workspace(tmp_path)
    result = workspace.run("update-certificate-authorities.sh", workspace.root)
    assert result.returncode == 0, result.stderr
    assert workspace.calls() == [
        ("sudo", "apt-get", "update"),
        ("sudo", "apt-get", "install", "--only-upgrade", "--yes", "ca-certificates"),
    ]


def test_certificate_authorities_upgrade_stops_at_a_failed_command(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stand_in("sudo", "exit 100")
    result = workspace.run("update-certificate-authorities.sh", workspace.root)
    assert result.returncode == 100
    assert workspace.calls() == [("sudo", "apt-get", "update")]


# --- install-policyengine-us.sh (the policyengine-us-main action) -------------


def write_update_itemization(workspace: Workspace) -> Path:
    """Write policyengine-us's update_itemization.sh; return the file it creates."""
    (workspace.policyengine_us / "update_itemization.sh").write_text(
        "touch update_itemization.ran\n"
    )
    return workspace.policyengine_us / "update_itemization.ran"


def test_policyengine_us_installs_from_its_lock_without_default_branching(
    tmp_path,
):
    workspace = Workspace(tmp_path)
    update_itemization_ran = write_update_itemization(workspace)
    result = workspace.run("install-policyengine-us.sh", workspace.policyengine_us)
    assert result.returncode == 0, result.stderr
    assert workspace.calls() == [("uv", "sync", "--frozen", "--extra", "dev")]
    assert update_itemization_ran.exists()


def test_policyengine_us_install_stops_when_its_lock_does_not_install(tmp_path):
    workspace = Workspace(tmp_path)
    update_itemization_ran = write_update_itemization(workspace)
    workspace.stand_in("uv", "exit 2")
    result = workspace.run("install-policyengine-us.sh", workspace.policyengine_us)
    assert result.returncode == 2
    assert not update_itemization_ran.exists()


# --- install-core-into-policyengine-us.sh (the policyengine-us-main action) ---

INSTALL_THIS_CORE = (
    "uv",
    "pip",
    "install",
    "--no-config",
    "--python",
    ".venv/bin/python",
    "--reinstall-package",
    "policyengine-core",
    "../core",
)
CHECK_THIS_CORE = (
    "uv",
    "run",
    "--frozen",
    "--no-sync",
    "python",
    "-c",
    INSTALLED_FROM_CHECKOUT,
)
CHECK_DEPENDENCIES = (
    "python",
    "../core/.github/country_main_tests.py",
    "check-install",
    "--package",
    "us",
)


def test_this_core_replaces_policyengine_uss_locked_core(tmp_path):
    workspace = Workspace(tmp_path)
    result = workspace.run(
        "install-core-into-policyengine-us.sh", workspace.policyengine_us
    )
    assert result.returncode == 0, result.stderr
    assert workspace.calls() == [
        INSTALL_THIS_CORE,
        CHECK_THIS_CORE,
        CHECK_DEPENDENCIES,
    ]


def test_core_install_fails_when_core_did_not_come_from_the_checkout(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stand_in("uv", 'if [ "$1" = run ]; then exit 1; fi')
    result = workspace.run(
        "install-core-into-policyengine-us.sh", workspace.policyengine_us
    )
    assert result.returncode == 1
    assert workspace.calls() == [INSTALL_THIS_CORE, CHECK_THIS_CORE]


def test_core_install_fails_on_a_dependency_conflict(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stand_in("python", "exit 1")
    result = workspace.run(
        "install-core-into-policyengine-us.sh", workspace.policyengine_us
    )
    assert result.returncode == 1
    assert workspace.calls() == [
        INSTALL_THIS_CORE,
        CHECK_THIS_CORE,
        CHECK_DEPENDENCIES,
    ]


# --- get-changelog-diff.sh (push.yaml's versioning job) -----------------------


def git(repository: Path, *arguments: str) -> None:
    """Run the real git in repository, apart from the user's configuration."""
    subprocess.run(
        [
            real_git(),
            "-c",
            "user.name=Changelog Test",
            "-c",
            "user.email=changelog-test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "tag.gpgsign=false",
            *arguments,
        ],
        cwd=repository,
        env={
            **environment_without_git_variables(),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        check=True,
        capture_output=True,
        text=True,
    )


def core_repository(workspace: Workspace) -> Path:
    """Return a repository whose CHANGELOG.md changed since its one commit."""
    repository = workspace.root / "core"
    repository.mkdir()
    git(repository, "init", "--quiet")
    changelog = repository / "CHANGELOG.md"
    changelog.write_text("## [1.0.0]\n\n- First release.\n")
    (repository / "README.md").write_text("Core.\n")
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "--message", "Release 1.0.0")
    changelog.write_text(
        "## [1.1.0]\n\n- Second release.\n\n## [1.0.0]\n\n- First release.\n"
    )
    (repository / "README.md").write_text("Core, changed.\n")
    git(repository, "commit", "--quiet", "--all", "--message", "Release 1.1.0")
    return repository


def test_changelog_diff_prints_the_changelog_since_the_last_tag(tmp_path):
    workspace = Workspace(tmp_path)
    repository = core_repository(workspace)
    git(repository, "tag", "1.0.0", "HEAD~1")
    result = workspace.run("get-changelog-diff.sh", repository)
    assert result.returncode == 0, result.stderr
    added = [line for line in result.stdout.splitlines() if line.startswith("+")]
    assert added == [
        "+++ b/CHANGELOG.md",
        "+## [1.1.0]",
        "+",
        "+- Second release.",
        "+",
    ]
    assert workspace.calls() == [
        (
            "git",
            "remote",
            "add",
            "upstream",
            "https://github.com/policyengine/policyengine-core",
        ),
        ("git", "fetch", "--tags", "upstream"),
        ("git", "describe", "--tags", "--abbrev=0", "--first-parent"),
        ("git", "--no-pager", "diff", "1.0.0", "--", "CHANGELOG.md"),
    ]


def test_changelog_repositories_ignore_the_callers_git_variables(tmp_path, monkeypatch):
    # A git hook that runs the tests sets GIT_INDEX_FILE to its own index.
    callers_index = tmp_path / "callers-index"
    monkeypatch.setenv("GIT_INDEX_FILE", str(callers_index))
    core_repository(Workspace(tmp_path))
    assert not callers_index.exists()


def test_changelog_diff_fails_without_a_tag(tmp_path):
    workspace = Workspace(tmp_path)
    repository = core_repository(workspace)
    result = workspace.run("get-changelog-diff.sh", repository)
    assert result.returncode != 0
    assert workspace.calls()[-1] == (
        "git",
        "describe",
        "--tags",
        "--abbrev=0",
        "--first-parent",
    )
