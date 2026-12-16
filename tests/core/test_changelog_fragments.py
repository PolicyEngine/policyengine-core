"""One definition of a changelog fragment: .github/changelog_fragments.py.

The pull-request check (.github/check_changelog.py) and the release's version
bump (.github/bump_version.py) read changelog.d/ through it, so the check
accepts exactly what the release reads. Each test runs both on the same
changelog.d/ folder: the check as CI runs it, in a copy of core's .github
scripts and pyproject.toml, and the release's release_bump on that folder.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GITHUB_DIRECTORY = ROOT / ".github"
SCRIPTS = ["changelog_fragments.py", "check_changelog.py"]


def load_fragments_module():
    """Load .github/changelog_fragments.py, a script rather than a package module."""
    spec = importlib.util.spec_from_file_location(
        "changelog_fragments", GITHUB_DIRECTORY / "changelog_fragments.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def changelog(tmp_path: Path, fragments: dict[str, str]) -> Path:
    """Return a changelog.d/ folder holding .gitkeep and ``fragments``.

    It sits in a folder like core's checkout: a copy of the two scripts in
    .github/ and of core's pyproject.toml, whose [[tool.towncrier.type]]
    tables list the types.
    """
    repository = tmp_path / "repository"
    (repository / ".github").mkdir(parents=True)
    for script in SCRIPTS:
        shutil.copy(GITHUB_DIRECTORY / script, repository / ".github" / script)
    shutil.copy(ROOT / "pyproject.toml", repository / "pyproject.toml")
    directory = repository / "changelog.d"
    directory.mkdir()
    (directory / ".gitkeep").touch()
    for name, text in fragments.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return directory


def check(directory: Path) -> subprocess.CompletedProcess:
    """Run the pull-request check from the repository folder, as CI runs it."""
    return subprocess.run(
        [sys.executable, ".github/check_changelog.py"],
        cwd=directory.parent,
        env={**os.environ, "PR_AUTHOR": "someone", "BASE_REF": "master"},
        capture_output=True,
        text=True,
        check=False,
    )


def release(directory: Path, capsys) -> tuple[str | None, list[str]]:
    """Return the release's bump for ``directory``, and the problems it stops on.

    The release must stop with status 1, naming each problem, exactly when
    there are problems.
    """
    fragments = load_fragments_module()
    problems = fragments.fragment_problems(directory)
    if not problems:
        bump = fragments.release_bump(directory)
        assert capsys.readouterr().err == ""
        return bump, []
    with pytest.raises(SystemExit) as stop:
        fragments.release_bump(directory)
    assert stop.value.code == 1
    printed = capsys.readouterr().err.splitlines()
    for problem in problems:
        assert problem in printed
    return None, problems


@pytest.mark.parametrize(
    ("names", "expected_bump"),
    [
        pytest.param(["typo.changed.md"], "patch", id="changed"),
        pytest.param(
            ["typo.changed.md", "enum-utf8-bytes.fixed.md"], "patch", id="fixed"
        ),
        pytest.param(
            ["enum-utf8-bytes.fixed.md", "new-helper.added.md"], "minor", id="added"
        ),
        pytest.param(
            ["typo.changed.md", "old-helper.removed.md"], "minor", id="removed"
        ),
        pytest.param(
            ["new-helper.added.md", "drop-python-3-10.breaking.md"],
            "major",
            id="breaking",
        ),
        pytest.param(["4083.fixed.md"], "patch", id="issue-number"),
    ],
)
def test_fragment_types_choose_the_bump(tmp_path, capsys, names, expected_bump):
    directory = changelog(tmp_path, dict.fromkeys(names, "A change.\n"))

    result = check(directory)

    assert release(directory, capsys) == (expected_bump, [])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "nested",
    [
        # A branch name holding / puts a fragment named after it in a folder.
        pytest.param("claude/check-distributions.changed.md", id="branch-folder"),
        # Towncrier's folder-per-type layout, which core's settings don't use.
        pytest.param("added/4083.md", id="type-folder"),
    ],
)
def test_a_fragment_in_a_subdirectory_is_refused(tmp_path, capsys, nested):
    directory = changelog(
        tmp_path, {"typo.changed.md": "A change.\n", nested: "A change.\n"}
    )

    result = check(directory)
    bump, problems = release(directory, capsys)

    assert bump is None
    assert len(problems) == 1
    assert f"changelog.d/{nested}" in problems[0]
    assert result.returncode == 1
    assert f"::error::{problems[0]}" in result.stdout.splitlines()


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("new-helper.feature.md", id="feature"),
        pytest.param("new-helper.Added.md", id="capital-letter"),
        pytest.param("new-helper.bugfix.md", id="bugfix"),
        pytest.param("new-helper.md", id="no-type"),
    ],
)
def test_an_unknown_type_is_refused(tmp_path, capsys, name):
    directory = changelog(
        tmp_path, {"typo.changed.md": "A change.\n", name: "A change.\n"}
    )

    result = check(directory)
    bump, problems = release(directory, capsys)

    assert bump is None
    assert len(problems) == 1
    assert f"changelog.d/{name}" in problems[0]
    assert result.returncode == 1
    assert f"::error::{problems[0]}" in result.stdout.splitlines()


@pytest.mark.parametrize(
    "fragments",
    [
        pytest.param({"typo.changed.md": "A change.\n"}, id="one-fragment"),
        pytest.param({"Typo.changed.md": "A change.\n"}, id="capital-letter"),
        pytest.param({"typo_fix.changed.md": "A change.\n"}, id="underscore"),
        pytest.param({"typo.fix.changed.md": "A change.\n"}, id="dot-in-slug"),
        pytest.param({"-typo.changed.md": "A change.\n"}, id="leading-hyphen"),
        pytest.param({".changed.md": "A change.\n"}, id="no-slug"),
        pytest.param({"typo.changed.txt": "A change.\n"}, id="not-markdown"),
        pytest.param({"typo.changed.md": ""}, id="empty"),
        pytest.param({"typo.changed.md": " \n\t\n"}, id="only-white-space"),
        pytest.param(
            {"typo.changed.md": "A change.\n", "notes.txt": "Draft.\n"},
            id="fragment-beside-another-file",
        ),
    ],
)
def test_the_check_and_the_release_agree(tmp_path, capsys, fragments):
    directory = changelog(tmp_path, fragments)

    result = check(directory)
    bump, problems = release(directory, capsys)

    # The release stops exactly where the check fails, on the same files.
    assert (result.returncode == 0) == (bump is not None)
    assert (result.returncode == 1) == bool(problems)
    for problem in problems:
        assert f"::error::{problem}" in result.stdout.splitlines()

    # The one difference by design: with no fragment, the check fails, since
    # every pull request adds one, and the release releases nothing.
    shutil.rmtree(directory)
    empty = changelog(tmp_path / "empty", {})
    assert check(empty).returncode == 1
    assert release(empty, capsys) == (None, [])
