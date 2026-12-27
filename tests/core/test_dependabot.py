"""Dependabot proposes uv.lock updates, and a lock-only merge releases nothing.

Dependabot opens one grouped pull request a week that changes only uv.lock
(.github/dependabot.yml). Such a pull request needs no changelog fragment,
since it changes no requirement a release of core declares, and merging a
commit without a fragment releases nothing: .github/update-version.sh then
changes no file, so push.yaml's versioning job commits nothing, and the
release jobs, which run only on the version commit, never start.

The script tests run .github/check_changelog.py and .github/update-version.sh
in a temporary git repository that holds a copy of core's .github scripts.
update-version.sh runs with a stand-in for uv first on PATH, which records
each call and runs `uv run ... python` commands with this test's Python.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
GITHUB_DIRECTORY = ROOT / ".github"
PR_WORKFLOW = GITHUB_DIRECTORY / "workflows" / "pr.yaml"
PUSH_WORKFLOW = GITHUB_DIRECTORY / "workflows" / "push.yaml"
PUBLIC_NAMES = Path("policyengine_core") / "_public_names"
DEPENDABOT = "dependabot[bot]"
BASE_BRANCH = "master"
VERSION = "1.2.3"
# The types of pyproject.toml's [[tool.towncrier.type]] tables, in their order.
FRAGMENT_TYPES = ["breaking", "added", "changed", "fixed", "removed"]
# How the changelog job says what a fragment's name is.
FRAGMENT_NAME = (
    "changelog.d/<slug>.<type>.md, where <slug> is lowercase letters, digits and "
    "hyphens, starting with a letter or digit, and <type> is breaking, added, "
    "changed, fixed or removed "
    "(see docs/engineering/skills/github-prs.md#changelog-fragment)."
)
# The two lines the changelog job prints when a fragment is missing.
MISSING_FRAGMENT = [
    "::error::No changelog fragment found in changelog.d/",
    f"Add one with: echo 'Description.' > {FRAGMENT_NAME}",
]
# Records each call, one per text line, and runs `uv run <options> python ...`
# with the test's Python, so bump_version.py really runs.
FAKE_UV = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$UV_CALLS"
if [[ "$1" == "run" ]]; then
  shift
  while [[ "$1" == --* ]]; do shift; done
  if [[ "$1" == "python" ]]; then
    shift
    exec "$TEST_PYTHON" "$@"
  fi
fi
"""
BUMP = "run --frozen --all-extras python .github/bump_version.py"


def run_git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def commit_all(repository: Path, message: str) -> None:
    run_git(repository, "add", "--all")
    run_git(repository, "commit", "--quiet", "-m", message)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Make a repository like core's, committed on master and fetched as origin/master.

    It holds a pyproject.toml at version 1.2.3 with core's changelog fragment
    types, a uv.lock, an empty changelog.d and copies of core's .github scripts,
    of the record of deprecated names and its reader, which bump_version.py
    loads, and of .gitignore, which leaves out the __pycache__ that running
    them creates.
    """
    path = tmp_path / "repository"
    (path / ".github").mkdir(parents=True)
    for script in [*GITHUB_DIRECTORY.glob("*.py"), *GITHUB_DIRECTORY.glob("*.sh")]:
        shutil.copy(script, path / ".github" / script.name)
    (path / PUBLIC_NAMES).mkdir(parents=True)
    for record_file in ("deprecated_names.py", "deprecated_names.toml"):
        shutil.copy(
            ROOT / PUBLIC_NAMES / record_file, path / PUBLIC_NAMES / record_file
        )
    shutil.copy(ROOT / ".gitignore", path / ".gitignore")
    (path / "changelog.d").mkdir()
    (path / "changelog.d" / ".gitkeep").touch()
    (path / "pyproject.toml").write_text(
        f'[project]\nname = "example"\nversion = "{VERSION}"\n'
        'dependencies = ["numpy>=2"]\n'
        + "".join(
            f'\n[[tool.towncrier.type]]\ndirectory = "{fragment_type}"\n'
            for fragment_type in FRAGMENT_TYPES
        )
    )
    (path / "uv.lock").write_text('version = 1\n\n[[package]]\nname = "numpy"\n')
    run_git(tmp_path, "init", "--quiet", "--initial-branch", BASE_BRANCH, str(path))
    run_git(path, "config", "user.name", "Changelog Test")
    run_git(path, "config", "user.email", "changelog-test@example.com")
    commit_all(path, "Base")
    run_git(path, "update-ref", f"refs/remotes/origin/{BASE_BRANCH}", "HEAD")
    return path


def open_pull_request(repository: Path, changed: list[str]) -> None:
    """Commit a change to each of ``changed`` on a branch off master."""
    run_git(repository, "checkout", "--quiet", "-b", "update")
    for name in changed:
        with (repository / name).open("a") as file:
            file.write("# changed\n")
    commit_all(repository, "Update")


def check_changelog(
    repository: Path, author: str, base_ref: str = BASE_BRANCH
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, ".github/check_changelog.py"],
        cwd=repository,
        env={**os.environ, "PR_AUTHOR": author, "BASE_REF": base_ref},
        capture_output=True,
        text=True,
        check=False,
    )


def pr_workflow_jobs() -> dict:
    return yaml.safe_load(PR_WORKFLOW.read_text())["jobs"]


def test_dependabot_proposes_uv_lock_updates_weekly():
    settings = GITHUB_DIRECTORY / "dependabot.yml"
    assert settings.is_file(), "no .github/dependabot.yml"
    config = yaml.safe_load(settings.read_text())

    assert config["version"] == 2
    (update,) = config["updates"]
    assert update["package-ecosystem"] == "uv"
    assert update["directory"] == "/"
    assert update["schedule"] == {"interval": "weekly"}
    # One pull request that changes only uv.lock, never pyproject.toml's ranges.
    assert update["versioning-strategy"] == "lockfile-only"
    assert update["groups"] == {"locked-dependencies": {"patterns": ["*"]}}
    # No private registry, so Dependabot needs no secret to resolve.
    assert "registries" not in config
    assert "registries" not in update


# --- .github/check_changelog.py ----------------------------------------------


def test_a_dependabot_lock_update_needs_no_fragment(repository):
    open_pull_request(repository, ["uv.lock"])

    result = check_changelog(repository, DEPENDABOT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        (
            "Dependabot's pull request changes only uv.lock, which releases "
            "nothing; it needs no fragment."
        )
    ]


def test_the_check_finds_dependabots_changes_after_master_moves(repository):
    """Compare from where the pull request left master, not from master's tip.

    GitHub checks out a merge of the pull request into master; master can move
    again before the job fetches it.
    """
    open_pull_request(repository, ["uv.lock"])
    run_git(repository, "checkout", "--quiet", BASE_BRANCH)
    (repository / "README.md").write_text("Merged before the run.\n")
    commit_all(repository, "A change merged before the run")
    run_git(repository, "checkout", "--quiet", "--detach", "update")
    run_git(repository, "merge", "--quiet", "--no-edit", BASE_BRANCH)
    merge_commit = run_git(repository, "rev-parse", "HEAD").strip()
    run_git(repository, "checkout", "--quiet", BASE_BRANCH)
    (repository / "CHANGELOG.md").write_text("Merged during the run.\n")
    commit_all(repository, "A change merged during the run")
    run_git(repository, "update-ref", f"refs/remotes/origin/{BASE_BRANCH}", "HEAD")
    run_git(repository, "checkout", "--quiet", merge_commit)

    result = check_changelog(repository, DEPENDABOT)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("author", "changed", "fragments"),
    [
        ("someone", ["pyproject.toml"], ["update.fixed.md", "claude/update.fixed.md"]),
        ("someone", ["pyproject.toml"], ["claude/update.fixed.md"]),
        (DEPENDABOT, ["uv.lock"], ["claude/update.fixed.md"]),
    ],
    ids=["beside-a-fragment", "alone", "dependabot-lock-update"],
)
def test_a_fragment_in_a_subdirectory_fails_the_check(
    repository, author, changed, fragments
):
    """The release stops on a file in a folder in changelog.d, so refuse it."""
    open_pull_request(repository, changed)
    for name in fragments:
        fragment = repository / "changelog.d" / name
        fragment.parent.mkdir(exist_ok=True)
        fragment.write_text("A fix.\n")

    result = check_changelog(repository, author)

    assert result.returncode == 1
    assert (
        "::error::changelog.d/claude/update.fixed.md is in a folder inside "
        "changelog.d/, and the release reads only files directly in "
        f"changelog.d/. Move it to {FRAGMENT_NAME}"
    ) in result.stdout.splitlines()


def test_a_dependabot_pull_request_needs_the_base_branch(repository):
    """Without BASE_REF the script can't list Dependabot's changes, so it fails."""
    open_pull_request(repository, ["uv.lock"])

    result = check_changelog(repository, DEPENDABOT, base_ref="")

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "::error::BASE_REF, the branch the pull request merges into, is unset"
    ]


@pytest.mark.parametrize(
    ("author", "changed"),
    [
        (DEPENDABOT, ["pyproject.toml", "uv.lock"]),
        ("someone", ["uv.lock"]),
    ],
    ids=["dependabot-changing-a-range", "a-person"],
)
def test_other_pull_requests_need_a_fragment(repository, author, changed):
    open_pull_request(repository, changed)

    without_fragment = check_changelog(repository, author)
    (repository / "changelog.d" / "update.fixed.md").write_text("A fix.\n")
    with_fragment = check_changelog(repository, author)

    assert without_fragment.returncode == 1
    assert without_fragment.stdout.splitlines() == MISSING_FRAGMENT
    assert with_fragment.returncode == 0, with_fragment.stdout + with_fragment.stderr


def test_the_changelog_job_tells_the_script_who_opened_the_pull_request():
    steps = pr_workflow_jobs()["check-changelog"]["steps"]
    checkout = steps[0]
    check = next(
        step for step in steps if step.get("name") == "Check for changelog fragment"
    )

    assert checkout["uses"].startswith("actions/checkout@")
    # The script compares the pull request with its base branch's history.
    assert str(checkout.get("with", {}).get("fetch-depth")) == "0"
    assert check["run"].strip() == "python3 .github/check_changelog.py"
    assert check["env"] == {
        "PR_AUTHOR": "${{ github.event.pull_request.user.login }}",
        "BASE_REF": "${{ github.base_ref }}",
    }


# --- .github/update-version.sh -----------------------------------------------


def update_version(repository: Path) -> tuple[subprocess.CompletedProcess, list]:
    """Run update-version.sh with the stand-in uv; return its result and uv calls."""
    if sys.platform == "win32":
        pytest.skip("the Bash release script is not exercised by Windows jobs")
    if shutil.which("bash") is None:
        pytest.skip("bash is required to exercise the release script")
    fake_bin = repository.parent / "bin"
    fake_bin.mkdir()
    (fake_bin / "uv").write_text(FAKE_UV)
    (fake_bin / "uv").chmod(0o755)
    calls = repository.parent / "uv-calls.txt"
    calls.touch()
    result = subprocess.run(
        ["bash", ".github/update-version.sh"],
        cwd=repository,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "TEST_PYTHON": sys.executable,
            "UV_CALLS": str(calls),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, calls.read_text().splitlines()


def test_a_merge_without_a_fragment_releases_nothing(repository):
    result, uv_calls = update_version(repository)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "No changelog fragments: this merge releases nothing." in result.stdout
    # No file changed, so push.yaml's versioning job makes no version commit.
    assert run_git(repository, "status", "--porcelain") == ""
    assert uv_calls == [BUMP]


def test_a_merge_with_a_file_that_is_not_a_fragment_stops_the_release(repository):
    """The release fails, naming the file, instead of releasing nothing or a patch."""
    nested = repository / "changelog.d" / "claude" / "update.fixed.md"
    nested.parent.mkdir()
    nested.write_text("A fix.\n")
    commit_all(repository, "Merge a fix with its fragment in a folder")

    result, uv_calls = update_version(repository)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "changelog.d/claude/update.fixed.md is in a folder" in result.stderr
    assert run_git(repository, "status", "--porcelain") == ""
    assert uv_calls == [BUMP]


def test_the_release_job_runs_the_release_script():
    """push.yaml's versioning job commits what update-version.sh changed.

    add-and-commit commits nothing when no file changed. It adds every file
    git doesn't ignore, so the .venv that uv run creates must be ignored.
    """
    steps = yaml.safe_load(PUSH_WORKFLOW.read_text())["jobs"]["versioning"]["steps"]
    names = [step.get("name") for step in steps]
    build = steps[names.index("Build changelog")]
    commit = steps[names.index("Update changelog")]

    assert build["run"].strip() == "bash .github/update-version.sh"
    assert names.index("Build changelog") < names.index("Update changelog")
    assert commit["uses"].startswith("EndBug/add-and-commit@")
    ignored = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", ".venv/"],
        cwd=ROOT,
        check=False,
    )
    assert ignored.returncode == 0, ".venv is not ignored"


def test_a_merge_with_a_fragment_is_released(repository):
    (repository / "changelog.d" / "update.fixed.md").write_text("A fix.\n")
    commit_all(repository, "Merge a fix")

    result, uv_calls = update_version(repository)

    assert result.returncode == 0, result.stdout + result.stderr
    assert 'version = "1.2.4"' in (repository / "pyproject.toml").read_text()
    # towncrier collects the fragments, then uv lock records the new version.
    assert uv_calls == [
        BUMP,
        "run --frozen --all-extras towncrier build --yes --version 1.2.4",
        "lock",
    ]


# --- pr.yaml ------------------------------------------------------------------


def test_dependabot_pull_requests_skip_the_policyengine_us_jobs():
    jobs = pr_workflow_jobs()
    plan = "PolicyEngineUSPlan"

    assert jobs[plan]["if"] == (
        "${{ !github.event.pull_request.draft "
        "&& github.event.pull_request.user.login != 'dependabot[bot]' }}"
    )
    # Every other policyengine-us job needs the plan. A job without an if: runs
    # only when the jobs it needs succeeded, and compare checks that itself, so
    # each is skipped with the plan.
    dependents = [name for name in jobs if name.startswith("PolicyEngineUS")]
    dependents.remove(plan)
    assert len(dependents) == 5
    for name in dependents:
        needs = jobs[name]["needs"]
        assert plan in ([needs] if isinstance(needs, str) else needs)
        condition = jobs[name].get("if")
        assert condition is None or f"needs.{plan}.result == 'success'" in condition
