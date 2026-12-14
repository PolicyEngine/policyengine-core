"""The release job's version step, .github/bump_version.py.

A merge to master releases the version this script sets from the changelog
fragments, so each test runs a copy of it in a repository of its own.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUMP_SCRIPT = ROOT / ".github" / "bump_version.py"


def bump(folder: Path, *fragments: str) -> subprocess.CompletedProcess[str]:
    """Run the script at version 1.2.3 with these changelog fragments."""
    (folder / ".github").mkdir()
    shutil.copy(BUMP_SCRIPT, folder / ".github")
    (folder / "pyproject.toml").write_text(
        '[project]\nname = "release-test"\nversion = "1.2.3"\n'
        'dependencies = ["other==1.2.3"]\n'
    )
    (folder / "changelog.d").mkdir()
    for name in (".gitkeep", *fragments):
        (folder / "changelog.d" / name).write_text("A change.\n")
    return subprocess.run(
        [sys.executable, str(folder / ".github" / "bump_version.py")],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("fragments", "version"),
    [
        (["one.breaking.md", "two.added.md", "three.fixed.md"], "2.0.0"),
        (["one.added.md", "two.fixed.md"], "1.3.0"),
        (["one.removed.md"], "1.3.0"),
        (["one.changed.md"], "1.2.4"),
        (["one.fixed.md"], "1.2.4"),
        # The type is the last part of the name before .md.
        (["support-python-3.14.added.md"], "1.3.0"),
    ],
)
def test_the_fragments_decide_the_next_version(
    tmp_path: Path, fragments: list[str], version: str
):
    result = bump(tmp_path, *fragments)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "pyproject.toml").read_text() == (
        f'[project]\nname = "release-test"\nversion = "{version}"\n'
        'dependencies = ["other==1.2.3"]\n'
    )


def test_no_fragment_fails_and_keeps_the_version(tmp_path: Path):
    result = bump(tmp_path)

    assert result.returncode == 1
    assert "No changelog fragments found" in result.stderr
    assert 'version = "1.2.3"' in (tmp_path / "pyproject.toml").read_text()
