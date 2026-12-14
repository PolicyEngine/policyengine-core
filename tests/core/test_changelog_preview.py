"""The release job's changelog preview, .github/get-changelog-diff.sh."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PREVIEW_SCRIPT = ROOT / ".github" / "get-changelog-diff.sh"

# A developer's own Git settings, such as signed commits, must not change a
# result, and Git refuses any transport but files, so no test reaches the
# network.
GIT_ENVIRONMENT = {
    **os.environ,
    "GIT_ALLOW_PROTOCOL": "file",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def run_git(*arguments: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=cwd,
        env=GIT_ENVIRONMENT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def run_preview(repository: Path) -> subprocess.CompletedProcess[str]:
    assert PREVIEW_SCRIPT.is_file(), f"{PREVIEW_SCRIPT.name} does not exist"
    return subprocess.run(
        ["bash", str(PREVIEW_SCRIPT)],
        cwd=repository,
        env=GIT_ENVIRONMENT,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Create a repository whose one commit holds a changelog, without a tag."""
    if sys.platform == "win32":
        pytest.skip("the release job runs only on Ubuntu")
    if shutil.which("bash") is None:
        pytest.skip("bash is required to run the changelog preview")
    run_git("init", cwd=tmp_path)
    run_git("config", "user.name", "Release Test", cwd=tmp_path)
    run_git("config", "user.email", "release-test@example.com", cwd=tmp_path)
    (tmp_path / "CHANGELOG.md").write_text("## 1.2.3\n")
    (tmp_path / "pyproject.toml").write_text('version = "1.2.3"\n')
    run_git("add", ".", cwd=tmp_path)
    run_git("commit", "-m", "Release 1.2.3", cwd=tmp_path)
    return tmp_path


def test_the_preview_shows_changelog_changes_since_the_last_tag(repository: Path):
    run_git("tag", "1.2.3", cwd=repository)
    (repository / "CHANGELOG.md").write_text("Committed since\n\n## 1.2.3\n")
    run_git("commit", "--all", "-m", "Edit the changelog", cwd=repository)
    # As in the release job, the new version isn't committed yet.
    (repository / "CHANGELOG.md").write_text(
        "## 1.2.4\n\nCommitted since\n\n## 1.2.3\n"
    )
    (repository / "pyproject.toml").write_text('version = "1.2.4"\n')

    result = run_preview(repository)

    assert result.returncode == 0, result.stderr
    added = [row for row in result.stdout.splitlines() if row.startswith("+")]
    assert "+## 1.2.4" in added
    assert "+Committed since" in added
    assert "pyproject.toml" not in result.stdout
    # The job's checkout has every tag already, so the script adds no remote.
    assert run_git("remote", cwd=repository) == ""


def test_the_preview_fails_without_a_tag(repository: Path):
    assert run_preview(repository).returncode != 0
