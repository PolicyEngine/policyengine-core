"""Pull requests run most of the lines they change (core.quality.diff-coverage).

pr.yaml's Test job keeps the coverage.xml of each of its four Ubuntu runs.
Its Changed-line coverage job (diff-coverage) runs make changed-line-coverage
on them, which runs diff-cover against the first parent of the merge commit CI
checks out: the base branch the pull request merges into. diff-cover fails
when fewer than the minimum of the changed lines in files under
policyengine_core (its --include) that the reports list ran, counting a line
as run if any report says so. pyproject.toml's [tool.coverage.run] settings
make coverage.py list every module in a package directory under
policyengine_core, whether or not a test imports it, and nothing else.
Required checks waits for the job, so a failure stops a merge.

These tests run the Makefile's command in temporary git repositories, with the
locked diff-cover in place of uv run's, and with no git settings from the
machine. They are skipped on Windows, where the job doesn't run.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
RULE_ID = "core.quality.diff-coverage"
REGISTRY = REPO / "rules" / "registry.toml"
MAKEFILE = REPO / "Makefile"
PYPROJECT = REPO / "pyproject.toml"
PR_WORKFLOW = REPO / ".github" / "workflows" / "pr.yaml"
PACKAGE = "policyengine_core"
TARGET = "changed-line-coverage"
JOB = "diff-coverage"
TEST_JOB = "Test"
KEEP_STEP = "Keep the coverage report"
DOWNLOAD_STEP = "Download the Ubuntu runs' coverage reports"
CHECK_STEP = "Check the coverage of the changed lines"
LOCKED_DIFF_COVER = "uv run --frozen --all-extras diff-cover"
DIFF_COVER = Path(sys.executable).parent / "diff-cover"
FAIL_UNDER = re.compile(r"--fail-under=(\S+)")
# The module the job tests' pull request adds, relative to policyengine_core.
PULL_REQUEST_MODULE = "tools/nested/pull_request.py"
# make's own settings, which a make that runs these tests passes on.
MAKE_SETTINGS = frozenset(
    {"MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEFILES", "MAKELEVEL"}
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="pr.yaml's Changed-line coverage job runs only on Ubuntu",
)


def _environment(**variables: str) -> dict[str, str]:
    """Return this process's environment without git's or make's own settings.

    No global or system git setting, such as diff.noprefix, changes what
    diff-cover reads from git, and no setting of a make that runs these tests
    changes what make plans. ``variables`` are added.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_") and name not in MAKE_SETTINGS
    }
    environment.update(
        {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", **variables}
    )
    return environment


def _git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *arguments,
        ],
        cwd=repository,
        env=_environment(),
        check=True,
        capture_output=True,
        text=True,
    )


def _write_lines(module: Path, first_line: str, count: int) -> None:
    """Write ``first_line``, then ``count`` lines that each assign a value."""
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(
        first_line + "".join(f"value_{index} = {index}\n" for index in range(count)),
        encoding="utf-8",
    )


def _coverage_report(modules: dict[str, list[int]]) -> str:
    """Return a coverage.xml as coverage.py writes it with pyproject.toml's settings.

    ``modules`` maps each module's path under policyengine_core to how many
    times each of its lines ran, from its first line. With relative_files, the
    report names policyengine_core as its source, relative to the checkout.
    """
    classes = "".join(
        f'<class name="{name}" filename="{name}"><lines>'
        + "".join(
            f'<line number="{number}" hits="{hits}"/>'
            for number, hits in enumerate(line_hits, start=1)
        )
        + "</lines></class>"
        for name, line_hits in modules.items()
    )
    return (
        '<?xml version="1.0" ?><coverage version="7.0">'
        f"<sources><source>{PACKAGE}</source></sources><packages>"
        f'<package name="."><classes>{classes}</classes></package></packages>'
        "</coverage>"
    )


def _run_changed_line_coverage(
    repository: Path, command: str, **variables: str
) -> tuple[str, subprocess.CompletedProcess[str]]:
    """Run ``command``, a call of make changed-line-coverage, in ``repository``.

    sh runs ``command`` with the Makefile and --dry-run added, so make prints
    the recipe's command instead of running it; sh then runs that command, as
    make would, with the locked diff-cover in place of uv run's. ``variables``
    are added to the environment of both. Returns the command make planned
    and the result of running it.
    """
    assert command.startswith(f"make {TARGET}"), command
    dry_run = command.replace(
        "make",
        f"make -f {shlex.quote(str(MAKEFILE))} --dry-run --no-print-directory",
        1,
    )
    plan = subprocess.run(
        ["sh", "-c", dry_run],
        cwd=repository,
        env=_environment(**variables),
        check=False,
        capture_output=True,
        text=True,
    )
    assert plan.returncode == 0, plan.stderr
    planned = plan.stdout.strip()
    assert "\n" not in planned, f"the recipe runs more than one command: {planned}"
    assert planned.startswith(f"{LOCKED_DIFF_COVER} "), planned
    result = subprocess.run(
        [
            "sh",
            "-c",
            shlex.quote(str(DIFF_COVER)) + planned.removeprefix(LOCKED_DIFF_COVER),
        ],
        cwd=repository,
        env=_environment(**variables),
        check=False,
        capture_output=True,
        text=True,
    )
    return planned, result


def _registered_rule() -> dict[str, Any]:
    registry = tomllib.loads(REGISTRY.read_text(encoding="utf-8"))
    rules = [rule for rule in registry["rule"] if rule["id"] == RULE_ID]
    assert len(rules) == 1, f"rules/registry.toml has {len(rules)} rules {RULE_ID}"
    return rules[0]


def _commit_where_the_branch_starts(repository: Path) -> None:
    """Commit the files in ``repository``, and name that commit origin/master.

    origin/master is the Makefile's default to compare with: the commit a
    contributor's branch starts from, after git fetch origin master.
    """
    _git(repository, "init", "--quiet")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "where the branch starts")
    _git(repository, "update-ref", "refs/remotes/origin/master", "HEAD")


def _run_proof(
    repository: Path, fixture: Path
) -> tuple[str, subprocess.CompletedProcess[str]]:
    """Change a module as ``fixture`` says, and run make changed-line-coverage.

    The Makefile's defaults are a contributor's: origin/master names the
    commit the branch starts from, as after git fetch origin master, and
    coverage.xml, which make test writes, says which changed lines ran.
    """
    described = tomllib.loads(fixture.read_text(encoding="utf-8"))
    changed, covered = described["changed_lines"], described["covered_lines"]
    module = repository / PACKAGE / "module.py"
    _write_lines(module, "VALUE = 0\n", 0)
    _commit_where_the_branch_starts(repository)
    _write_lines(module, "VALUE = 0\n", changed)
    _git(repository, "commit", "--quiet", "-am", "the branch's change")
    hits = [1] + [1] * covered + [0] * (changed - covered)
    (repository / "coverage.xml").write_text(
        _coverage_report({"module.py": hits}), encoding="utf-8"
    )
    return _run_changed_line_coverage(repository, f"make {TARGET}")


def _merged_pull_request(repository: Path) -> None:
    """Build the merge commit CI checks out for a pull request.

    The pull request adds 10 lines in a module two folders down,
    policyengine_core/tools/nested/pull_request.py, beside
    policyengine_core/tools/helper.py one folder down, so that an --include
    pattern that sh expanded, or that matched only one folder's modules, would
    leave it out. After the pull request left master, master gained 100 lines
    in policyengine_core/master_change.py. HEAD merges the pull request into
    master as it is now, as GitHub's merge ref does, so HEAD^1 is master.
    """
    package = repository / PACKAGE
    _write_lines(package / "module.py", "VALUE = 0\n", 0)
    _write_lines(package / "tools" / "helper.py", "VALUE = 0\n", 0)
    _git(repository, "init", "--quiet", "--initial-branch=master")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "where the pull request starts")
    _git(repository, "checkout", "--quiet", "-b", "pull-request")
    _write_lines(package / PULL_REQUEST_MODULE, "", 10)
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "the pull request's change")
    _git(repository, "checkout", "--quiet", "master")
    _write_lines(package / "master_change.py", "", 100)
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "master moves on")
    _git(repository, "merge", "--quiet", "--no-ff", "--no-edit", "pull-request")


def _workflow() -> dict[Any, Any]:
    return yaml.safe_load(PR_WORKFLOW.read_text(encoding="utf-8"))


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    steps = [step for step in job["steps"] if step.get("name") == name]
    assert len(steps) == 1, f"{len(steps)} steps are named {name!r}"
    return steps[0]


def _run_job(
    repository: Path, reports: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run the job's make command in ``repository``, as CI does.

    ``reports`` maps each artifact's name to the coverage.xml it holds, which
    the job's download step puts in $RUNNER_TEMP/coverage/<name>/.
    """
    runner_temp = repository.parent / "runner-temp"
    for name, report in reports.items():
        path = runner_temp / "coverage" / name / "coverage.xml"
        path.parent.mkdir(parents=True)
        path.write_text(report, encoding="utf-8")
    command = _step(_workflow()["jobs"].get(JOB, {"steps": []}), CHECK_STEP)["run"]
    return _run_changed_line_coverage(
        repository, command, RUNNER_TEMP=str(runner_temp)
    )[1]


def _run_coverage(directory: Path, *arguments: str) -> None:
    """Run coverage.py in ``directory`` with pyproject.toml's settings."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            arguments[0],
            f"--rcfile={PYPROJECT}",
            *arguments[1:],
        ],
        cwd=directory,
        env={**os.environ, "COVERAGE_FILE": str(directory / ".coverage")},
        check=True,
        capture_output=True,
    )


def _measured_files(directory: Path, script: str) -> dict[str, Any]:
    """Run ``script`` in ``directory`` under coverage.py; return each file's figures."""
    (directory / "run.py").write_text(script, encoding="utf-8")
    report = directory / "coverage.json"
    _run_coverage(directory, "run", "--branch", "run.py")
    _run_coverage(directory, "json", "-q", "-o", str(report))
    return json.loads(report.read_text(encoding="utf-8"))["files"]


def test_rule_proof_diff_coverage(tmp_path: Path):
    rule = _registered_rule()
    proof = rule["proof"]
    below_planned, below = _run_proof(tmp_path / "below", REPO / proof["below_fixture"])
    at_planned, at_minimum = _run_proof(tmp_path / "at", REPO / proof["above_fixture"])

    # make changed-line-coverage holds a pull request to the proof's minimum,
    # which the rule states.
    assert f"at least {proof['threshold']}%" in rule["statement"]
    assert FAIL_UNDER.findall(below_planned) == [str(proof["threshold"])]
    assert FAIL_UNDER.findall(at_planned) == [str(proof["threshold"])]
    assert below.returncode != 0, below.stdout
    assert "Coverage: 79%" in below.stdout
    assert at_minimum.returncode == 0, at_minimum.stdout
    assert "Coverage: 80%" in at_minimum.stdout


def test_coverage_measures_the_whole_package():
    # source: coverage.py lists every module in a package directory under
    # policyengine_core, whether or not a test imports it, and nothing outside
    # it, so tests/ drops out. relative_files: a report written in the Test
    # job's checkout names the same files in the Changed-line coverage job's.
    coverage = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"].get(
        "coverage", {}
    )
    run = coverage.get("run", {})

    assert run.get("source") == [PACKAGE]
    assert run.get("relative_files") is True


def test_a_module_no_test_imports_counts_as_not_run(tmp_path: Path):
    # diff-cover counts only the files a report lists, so a module the report
    # left out would pass whatever its changes. A directory without an
    # __init__.py isn't a package, and coverage.py doesn't look in it.
    package = tmp_path / PACKAGE
    _write_lines(package / "__init__.py", "", 0)
    _write_lines(package / "imported.py", "VALUE = 0\n", 0)
    _write_lines(package / "subpackage" / "__init__.py", "", 0)
    _write_lines(package / "subpackage" / "not_imported.py", "VALUE = 0\n", 2)
    _write_lines(package / "not_a_package" / "loose.py", "VALUE = 0\n", 0)
    _write_lines(tmp_path / "outside.py", "VALUE = 0\n", 0)

    measured = _measured_files(tmp_path, f"import outside\nimport {PACKAGE}.imported\n")

    assert sorted(measured) == [
        f"{PACKAGE}/__init__.py",
        f"{PACKAGE}/imported.py",
        f"{PACKAGE}/subpackage/__init__.py",
        f"{PACKAGE}/subpackage/not_imported.py",
    ]
    not_imported = measured[f"{PACKAGE}/subpackage/not_imported.py"]
    assert not_imported["missing_lines"] == [1, 2, 3]


def test_files_outside_the_package_are_not_counted(tmp_path: Path):
    # coverage.py names each module relative to policyengine_core, and
    # diff-cover also looks a changed file up by that name, so a changed
    # scripts/run_test.py at the root would otherwise be counted with
    # policyengine_core/scripts/run_test.py's figures: here, its ten new
    # lines as not run.
    repository = tmp_path / "repository"
    outside = repository / "scripts" / "run_test.py"
    _write_lines(repository / PACKAGE / "scripts" / "run_test.py", "VALUE = 0\n", 0)
    _write_lines(outside, "VALUE = 0\n", 0)
    _commit_where_the_branch_starts(repository)
    _write_lines(outside, "VALUE = 0\n", 10)
    _git(repository, "commit", "--quiet", "-am", "a change outside the package")
    (repository / "coverage.xml").write_text(
        _coverage_report({"scripts/run_test.py": [1] + [0] * 10}), encoding="utf-8"
    )

    result = _run_changed_line_coverage(repository, f"make {TARGET}")[1]

    assert result.returncode == 0, result.stdout
    assert "No lines with coverage information in this diff." in result.stdout


def test_the_job_measures_only_the_lines_the_pull_request_changes(tmp_path: Path):
    # Master's own changes since the pull request left it, 95% run here, must
    # not lift the pull request's 50%.
    repository = tmp_path / "repository"
    _merged_pull_request(repository)
    report = _coverage_report(
        {
            "module.py": [1],
            PULL_REQUEST_MODULE: [1] * 5 + [0] * 5,
            "master_change.py": [1] * 95 + [0] * 5,
        }
    )

    result = _run_job(repository, {"coverage-ubuntu-3.11": report})

    assert result.returncode != 0, result.stdout
    assert "Coverage: 50%" in result.stdout
    assert "master_change.py" not in result.stdout


def test_a_line_counts_as_run_if_any_report_says_so(tmp_path: Path):
    # One Python version's run covers the first five changed lines and
    # another's lines four to eight: 50% each, 80% together.
    repository = tmp_path / "repository"
    _merged_pull_request(repository)

    result = _run_job(
        repository,
        {
            "coverage-ubuntu-3.11": _coverage_report(
                {PULL_REQUEST_MODULE: [1] * 5 + [0] * 5}
            ),
            "coverage-ubuntu-3.14": _coverage_report(
                {PULL_REQUEST_MODULE: [0] * 3 + [1] * 5 + [0] * 2}
            ),
        },
    )

    assert result.returncode == 0, result.stdout
    assert "Coverage: 80%" in result.stdout


def test_pull_requests_check_the_coverage_of_their_changed_lines():
    workflow = _workflow()
    jobs = workflow["jobs"]
    test_job = jobs[TEST_JOB]
    step_names = [step.get("name") for step in test_job["steps"]]
    assert JOB in jobs, f"pr.yaml has no {JOB} job"
    job = jobs[JOB]
    keep = _step(test_job, KEEP_STEP)
    download = _step(job, DOWNLOAD_STEP)

    # HEAD^1 is the base branch only in a pull_request event's merge
    # checkout. (PyYAML reads the `on` key as True.)
    assert list(workflow[True]) == ["pull_request"]
    # Each Ubuntu run keeps the report make test wrote, replacing the report
    # of a failed attempt when it is run again; the job downloads them all.
    assert step_names.index(KEEP_STEP) == step_names.index("Run tests") + 1
    assert keep["if"] == "runner.os == 'Linux'"
    assert keep["uses"] == "actions/upload-artifact@v4"
    assert keep["with"] == {
        "name": "coverage-ubuntu-${{ matrix.python-version }}",
        "path": "coverage.xml",
        "overwrite": True,
        "if-no-files-found": "error",
    }
    assert job["name"] == "Changed-line coverage"
    assert job["needs"] == TEST_JOB
    assert "if" not in job
    assert job["runs-on"] == "ubuntu-latest"
    assert job["permissions"] == {"contents": "read"}
    assert 0 < job["timeout-minutes"] <= 15
    # diff-cover compares with the merge commit's first parent, which a
    # depth-1 clone lacks.
    assert _step(job, "Checkout repo")["with"]["fetch-depth"] == 0
    assert _step(job, "Install uv")["with"] == {
        "version-file": ".github/uv-version.txt"
    }
    assert download["uses"] == "actions/download-artifact@v4"
    assert download["with"] == {
        "pattern": "coverage-ubuntu-*",
        "path": "${{ runner.temp }}/coverage",
    }
    assert _step(job, CHECK_STEP)["run"] == (
        f"make {TARGET} "
        'COVERAGE_REPORTS="$RUNNER_TEMP/coverage/*/coverage.xml" '
        "COMPARE_WITH=HEAD^1"
    )
