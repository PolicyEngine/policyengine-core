"""Dependabot relocks uv.lock each week, and a release relocks it too.

Dependabot opens one pull request a week that changes only uv.lock. It changes
no requirement of the published package, so it needs no changelog fragment and
its merge releases nothing. The script tests run .github/check-changelog.sh and
.github/update-version.sh in a temporary folder, with stand-ins for git and uv
that record how the script calls them.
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
DEPENDABOT_CONFIG = GITHUB_DIRECTORY / "dependabot.yml"
PULL_REQUEST_WORKFLOW = GITHUB_DIRECTORY / "workflows" / "pr.yaml"
PUSH_WORKFLOW = GITHUB_DIRECTORY / "workflows" / "push.yaml"
DEPENDABOT = "dependabot[bot]"
MISSING_FRAGMENT = "::error::No changelog fragment found in changelog.d/"

GIT_STAND_IN = """#!/usr/bin/env bash
echo "git $*" >> "$COMMAND_LOG"
if [[ "$1" == diff ]]; then echo "$CHANGED_FILES"; fi
"""
UV_STAND_IN = """#!/usr/bin/env bash
echo "uv $*" >> "$COMMAND_LOG"
exit "${UV_EXIT_STATUS:-0}"
"""
PYTHON_STAND_IN = f"""#!/usr/bin/env bash
exec "{sys.executable}" "$@"
"""


def load_jobs(workflow):
    return yaml.safe_load(workflow.read_text())["jobs"]


class Checkout:
    """A temporary repository folder to run one .github script in."""

    def __init__(self, directory):
        self.root = directory / "checkout"
        self.commands = directory / "commands"
        self.command_log = directory / "command-log"
        self.github_output = directory / "github-output"
        self.pyproject = self.root / "pyproject.toml"
        (self.root / "changelog.d").mkdir(parents=True)
        (self.root / "changelog.d" / ".gitkeep").touch()
        (self.root / ".github").mkdir()
        shutil.copy(GITHUB_DIRECTORY / "bump_version.py", self.root / ".github")
        self.pyproject.write_text(
            '[project]\nname = "release-test"\nversion = "1.2.3"\n\n'
            '[tool.uv]\nrequired-version = ">=0.13"\n'
        )
        self.commands.mkdir()
        for name, script in (
            ("git", GIT_STAND_IN),
            ("uv", UV_STAND_IN),
            ("python", PYTHON_STAND_IN),
        ):
            command = self.commands / name
            command.write_text(script)
            command.chmod(0o755)

    def add_fragment(self, name):
        fragment = self.root / "changelog.d" / name
        fragment.parent.mkdir(exist_ok=True)
        fragment.write_text("A change.\n")

    def run(self, script_name, **environment):
        script = GITHUB_DIRECTORY / script_name
        assert script.is_file(), f"{script} does not exist"
        return subprocess.run(
            ["bash", str(script)],
            cwd=self.root,
            env={
                **os.environ,
                "PATH": f"{self.commands}{os.pathsep}{os.environ['PATH']}",
                "COMMAND_LOG": str(self.command_log),
                "GITHUB_OUTPUT": str(self.github_output),
                **environment,
            },
            check=False,
            capture_output=True,
            text=True,
        )

    def recorded_commands(self):
        if not self.command_log.exists():
            return []
        return self.command_log.read_text().splitlines()

    def contents(self):
        return {
            path.relative_to(self.root): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file()
        }


@pytest.fixture
def checkout(tmp_path):
    if sys.platform == "win32":
        pytest.skip("the Bash scripts are not run by Windows jobs")
    if shutil.which("bash") is None:
        pytest.skip("bash is required to run the scripts")
    return Checkout(tmp_path)


def test_dependabot_proposes_weekly_lock_only_updates():
    assert DEPENDABOT_CONFIG.is_file(), f"{DEPENDABOT_CONFIG} does not exist"
    config = yaml.safe_load(DEPENDABOT_CONFIG.read_text())

    assert config["version"] == 2
    # The whole entry, since another setting, such as ignore or
    # open-pull-requests-limit: 0, can switch the updates off.
    assert config["updates"] == [
        {
            "package-ecosystem": "uv",
            "directory": "/",
            "schedule": {"interval": "weekly"},
            # Changes only uv.lock, never pyproject.toml's ranges.
            "versioning-strategy": "lockfile-only",
            # Without this, only the packages pyproject.toml names are updated.
            "allow": [{"dependency-type": "all"}],
            # One pull request for every update.
            "groups": {"locked-dependencies": {"patterns": ["*"]}},
        }
    ]


def test_a_dependabot_lock_update_needs_no_fragment(checkout):
    result = checkout.run(
        "check-changelog.sh",
        PR_AUTHOR=DEPENDABOT,
        BASE_REF="master",
        CHANGED_FILES="uv.lock",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "changes only uv.lock" in result.stdout
    assert checkout.recorded_commands() == [
        "git diff --name-only origin/master...HEAD",
    ]


@pytest.mark.parametrize(
    ("author", "changed_files"),
    [
        ("a-contributor", "uv.lock"),
        (DEPENDABOT, "pyproject.toml\nuv.lock"),
    ],
    ids=["a-person-changing-the-lock", "dependabot-changing-a-range"],
)
def test_other_pull_requests_need_a_fragment(checkout, author, changed_files):
    result = checkout.run(
        "check-changelog.sh",
        PR_AUTHOR=author,
        BASE_REF="master",
        CHANGED_FILES=changed_files,
    )

    assert result.returncode == 1
    assert MISSING_FRAGMENT in result.stdout


def test_a_pull_request_with_a_fragment_passes(checkout):
    checkout.add_fragment("a-change.fixed.md")

    result = checkout.run(
        "check-changelog.sh",
        PR_AUTHOR="a-contributor",
        BASE_REF="master",
        CHANGED_FILES="policyengine_core/a_module.py",
    )

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "fragment",
    ["a-folder/a-change.fixed.md", "a-change.feature.md", "a-change.md"],
    ids=["in-a-subdirectory", "mistyped-type", "no-type"],
)
def test_a_fragment_the_release_cannot_read_counts_for_neither_script(
    checkout, fragment
):
    # towncrier puts none of these in the changelog and leaves the file behind,
    # where it would also count for every later merge.
    checkout.add_fragment(fragment)

    check = checkout.run(
        "check-changelog.sh",
        PR_AUTHOR="a-contributor",
        BASE_REF="master",
        CHANGED_FILES=f"changelog.d/{fragment}",
    )
    release = checkout.run("update-version.sh")

    assert check.returncode == 1
    assert MISSING_FRAGMENT in check.stdout
    assert release.returncode == 0, release.stdout + release.stderr
    assert checkout.github_output.read_text() == "released=false\n"


def test_the_changelog_job_passes_the_author_and_base_branch():
    checkout_step, check_step = load_jobs(PULL_REQUEST_WORKFLOW)["check-changelog"][
        "steps"
    ]

    # The script compares the pull request with its base branch's history.
    assert checkout_step.get("with", {}).get("fetch-depth") == 0
    assert check_step["run"] == "bash .github/check-changelog.sh"
    assert check_step["env"] == {
        "PR_AUTHOR": "${{ github.event.pull_request.user.login }}",
        "BASE_REF": "${{ github.base_ref }}",
    }


def test_a_merge_without_a_fragment_releases_nothing(checkout):
    contents_before = checkout.contents()

    result = checkout.run("update-version.sh")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "releases nothing" in result.stdout
    assert checkout.github_output.read_text() == "released=false\n"
    assert checkout.contents() == contents_before
    assert checkout.recorded_commands() == []


def test_a_merge_with_a_fragment_bumps_the_version_and_relocks(checkout):
    checkout.add_fragment("a-change.fixed.md")

    result = checkout.run("update-version.sh")

    assert result.returncode == 0, result.stdout + result.stderr
    assert '\nversion = "1.2.4"\n' in checkout.pyproject.read_text()
    # The lock records core's own version, so it is out of date until uv lock
    # runs, and uv run --locked refuses a lock that is out of date.
    assert checkout.recorded_commands() == [
        "uv lock",
        "uv run --locked --extra dev towncrier build --yes --version 1.2.4",
    ]
    assert checkout.github_output.read_text() == "released=true\n"


def test_a_failed_relock_releases_nothing(checkout):
    checkout.add_fragment("a-change.fixed.md")

    result = checkout.run("update-version.sh", UV_EXIT_STATUS="2")

    assert result.returncode == 2
    assert checkout.recorded_commands() == ["uv lock"]
    assert not checkout.github_output.exists()


def test_versioning_commits_only_a_release():
    steps = {
        step["name"]: step for step in load_jobs(PUSH_WORKFLOW)["versioning"]["steps"]
    }

    build = steps["Build changelog"]
    assert build["run"] == "bash .github/update-version.sh"
    assert build["id"] == "version"
    # The jobs that test, tag and publish run only on the commit this makes.
    commit = steps["Update changelog"]
    assert commit["uses"].startswith("EndBug/add-and-commit@")
    for step in (steps["Preview changelog update"], commit):
        assert step["if"] == "steps.version.outputs.released == 'true'"


def test_each_test_job_uses_its_matrix_python():
    test_job = load_jobs(PULL_REQUEST_WORKFLOW)["Test"]

    # uv sync and uv run otherwise use .python-version's Python in every job.
    assert test_job.get("env", {}).get("UV_PYTHON") == "${{ matrix.python-version }}"


def test_dependabot_pull_requests_skip_the_policyengine_us_jobs():
    jobs = load_jobs(PULL_REQUEST_WORKFLOW)

    # Those jobs use policyengine-us's own locked packages with this core, so a
    # change to core's uv.lock alone can't change their result.
    assert (
        f"github.event.pull_request.user.login != '{DEPENDABOT}'"
        in jobs["PolicyEngineUSPlan"]["if"]
    )
    for name in (
        "PolicyEngineUSRest",
        "PolicyEngineUSMicrosimulation",
        "PolicyEngineUSSPM",
        "PolicyEngineUSContrib",
    ):
        assert jobs[name]["needs"] == "PolicyEngineUSPlan"
    compare_condition = jobs["PolicyEngineUSCompare"]["if"]
    assert "needs.PolicyEngineUSPlan.result == 'success'" in compare_condition
