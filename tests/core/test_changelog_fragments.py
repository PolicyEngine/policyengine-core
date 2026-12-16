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


def load_script(name: str):
    """Load a script in .github/ by its path: they aren't package modules."""
    spec = importlib.util.spec_from_file_location(
        Path(name).stem, GITHUB_DIRECTORY / name
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_fragments_module():
    """Load .github/changelog_fragments.py."""
    return load_script("changelog_fragments.py")


def changelog(tmp_path: Path, fragments: dict[str, str | bytes]) -> Path:
    """Return a changelog.d/ folder holding .gitkeep and ``fragments``.

    Each value is a file's text, or its bytes; a name ending in / is an empty
    folder. The folder sits in a folder like core's checkout: a copy of the
    two scripts in .github/ and of core's pyproject.toml, whose
    [[tool.towncrier.type]] tables list the types.
    """
    repository = tmp_path / "repository"
    (repository / ".github").mkdir(parents=True)
    for script in SCRIPTS:
        shutil.copy(GITHUB_DIRECTORY / script, repository / ".github" / script)
    shutil.copy(ROOT / "pyproject.toml", repository / "pyproject.toml")
    directory = repository / "changelog.d"
    directory.mkdir()
    (directory / ".gitkeep").touch()
    for name, contents in fragments.items():
        path = directory / name
        if name.endswith("/"):
            path.mkdir(parents=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(contents, bytes):
            path.write_bytes(contents)
        else:
            path.write_text(contents, encoding="utf-8")
    return directory


# Git settings for the temporary repositories: none of the user's or the
# system's, so a signing or hook setting can't change the commits.
GIT_ENVIRONMENT = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def check(directory: Path, author: str = "someone") -> subprocess.CompletedProcess:
    """Run the pull-request check from the repository folder, as CI runs it."""
    return subprocess.run(
        [sys.executable, ".github/check_changelog.py"],
        cwd=directory.parent,
        env={
            **os.environ,
            **GIT_ENVIRONMENT,
            "PR_AUTHOR": author,
            "BASE_REF": "master",
        },
        capture_output=True,
        text=True,
        check=False,
    )


def git(repository: Path, *arguments: str) -> None:
    """Run git in ``repository``, failing the test if git fails."""
    subprocess.run(
        ["git", *arguments],
        cwd=repository,
        env={**os.environ, **GIT_ENVIRONMENT},
        capture_output=True,
        check=True,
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
        pytest.param({"typo.changed.md": b"A change \xff.\n"}, id="not-utf-8"),
        pytest.param(
            {"typo.changed.md": "A change.\n", "drafts/": ""}, id="empty-folder"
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


def test_a_dependabot_lock_update_still_fails_on_a_file_that_is_not_a_fragment(
    tmp_path,
):
    """Dependabot's exemption from adding a fragment doesn't hide a bad file.

    The release stops on any file in changelog.d/ that isn't a fragment,
    whichever pull request merges, so the check fails on it for every pull
    request, as master's check-changelog step did for folders (#807).
    """
    directory = changelog(tmp_path, {"claude/old-fix.fixed.md": "A fix.\n"})
    repository = directory.parent
    (repository / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    git(repository, "init", "--initial-branch=master")
    git(repository, "add", "--all")
    git(repository, "commit", "--message=Master")
    git(repository, "update-ref", "refs/remotes/origin/master", "HEAD")
    git(repository, "checkout", "-b", "dependabot/uv/lock-update")
    (repository / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    git(repository, "commit", "--all", "--message=Update uv.lock")
    problems = load_fragments_module().fragment_problems(directory)

    result = check(directory, author="dependabot[bot]")

    assert len(problems) == 1
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"::error::{problems[0]}" in result.stdout.splitlines()
    # Without the bad file, the same pull request needs no fragment.
    shutil.rmtree(directory / "claude")
    assert check(directory, author="dependabot[bot]").returncode == 0


def test_a_fragment_that_cannot_be_read_is_named(tmp_path, capsys):
    """A fragment's name on a broken symbolic link is a problem, not a crash."""
    directory = changelog(tmp_path, {"typo.changed.md": "A change.\n"})
    try:
        (directory / "moved.changed.md").symlink_to(directory / "missing.md")
    except (OSError, NotImplementedError):
        pytest.skip("This system can't create symbolic links.")

    result = check(directory)
    bump, problems = release(directory, capsys)

    assert bump is None
    assert len(problems) == 1
    assert "changelog.d/moved.changed.md" in problems[0]
    assert result.returncode == 1
    assert f"::error::{problems[0]}" in result.stdout.splitlines()


def test_settings_without_fragment_types_are_refused(tmp_path):
    """With no [[tool.towncrier.type]] table, no file could be a fragment."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "example"\n', encoding="utf-8")
    fragments = load_fragments_module()

    with pytest.raises(ValueError, match=r"\[\[tool\.towncrier\.type\]\]"):
        fragments.read_fragment_types(pyproject)


def test_the_release_script_stops_on_a_file_that_is_not_a_fragment(tmp_path, capsys):
    """.github/bump_version.py, which the release runs, reads the one definition."""
    directory = changelog(
        tmp_path,
        {"typo.changed.md": "A change.\n", "new-helper.feature.md": "A change.\n"},
    )
    bump_version = load_script("bump_version.py")

    with pytest.raises(SystemExit) as stop:
        bump_version.infer_bump(directory)

    assert stop.value.code == 1
    assert "changelog.d/new-helper.feature.md" in capsys.readouterr().err
