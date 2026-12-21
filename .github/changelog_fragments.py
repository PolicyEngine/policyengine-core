"""What a changelog fragment is, for the pull-request check and the release.

Every pull request adds a fragment to changelog.d/ (rule
core.process.changelog-fragment). After a merge to master, the release raises
the version from the fragments' types and builds them into CHANGELOG.md with
towncrier (rule core.distributions.version-from-fragments). The pull-request
check (.github/check_changelog.py) and the release's version bump
(.github/bump_version.py) both read changelog.d/ through this module, so the
check accepts exactly what the release reads.

A fragment is a file directly in changelog.d/, other than .gitkeep, that:

- is named <slug>.<type>.md, where <slug> is lowercase letters, digits and
  hyphens, starting with a letter or digit (SLUG_PATTERN);
- has a <type> that is the directory of one of pyproject.toml's
  [[tool.towncrier.type]] tables: breaking, added, changed, fixed or removed;
- holds text other than white space, read as UTF-8.

Anything else in changelog.d/, such as a file in a folder there, which the
release doesn't read, is a problem: the check fails on it, and the release
stops on it rather than releasing without it.

The two scripts load this file by its path, from their own folder, so it works
both when CI runs them as scripts and when a test loads them by path.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

# The pyproject.toml in the folder above .github/, as bump_version.py reads it.
PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
# Keeps changelog.d/ in git once a release has removed every fragment.
KEEP_FILE = ".gitkeep"
SLUG_PATTERN = r"[a-z0-9][a-z0-9-]*"
FRAGMENT_NAME = re.compile(rf"(?P<slug>{SLUG_PATTERN})\.(?P<type>[^./]+)\.md")
DOCUMENTATION = "docs/engineering/skills/github-prs.md#changelog-fragment"


def read_fragment_types(pyproject: Path) -> tuple[str, ...]:
    """Return the directory of each [[tool.towncrier.type]] table in ``pyproject``.

    Raise ValueError when there is none: no file could then be a fragment.
    """
    settings = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    tables = settings.get("tool", {}).get("towncrier", {}).get("type", [])
    if not tables:
        message = (
            f"{pyproject} has no [[tool.towncrier.type]] tables, which name the "
            "changelog fragment types."
        )
        raise ValueError(message)
    return tuple(table["directory"] for table in tables)


FRAGMENT_TYPES = read_fragment_types(PYPROJECT)


def _listed(names: tuple[str, ...]) -> str:
    """Return ``names`` as "a, b or c"."""
    *first, last = names or ("",)
    return f"{', '.join(first)} or {last}" if first else last


# What <slug> and <type> stand for, in the words each problem repeats.
TERMS = (
    "<slug> is lowercase letters, digits and hyphens, starting with a letter or "
    f"digit, and <type> is {_listed(FRAGMENT_TYPES)} (see {DOCUMENTATION})"
)


def _fragment_type(name: str) -> str | None:
    """Return the type of a fragment named ``name``, or None if it isn't one."""
    match = FRAGMENT_NAME.fullmatch(name)
    if match is None or match.group("type") not in FRAGMENT_TYPES:
        return None
    return match.group("type")


def _file_problem(directory: Path, entry: Path) -> str | None:
    """Return why the file ``entry``, directly in ``directory``, isn't a fragment."""
    shown = f"{directory.name}/{entry.name}"
    match = FRAGMENT_NAME.fullmatch(entry.name)
    if match is None:
        return (
            f"{shown} is not named <slug>.<type>.md. Rename it to "
            f"{directory.name}/<slug>.<type>.md, where {TERMS}."
        )
    if match.group("type") not in FRAGMENT_TYPES:
        return (
            f"{shown} has the type {match.group('type')!r}, which is not "
            f"{_listed(FRAGMENT_TYPES)}. Rename it to "
            f"{directory.name}/{match.group('slug')}.<type>.md with one of those "
            "types."
        )
    try:
        text = entry.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"{shown} is not UTF-8 text. Save it as UTF-8."
    except OSError as error:
        # For example a symbolic link to a file that doesn't exist.
        return f"{shown} can't be read ({error.strerror}). Replace it with a file."
    if not text.strip():
        return f"{shown} holds no text. Write a sentence in it saying what changed."
    return None


def _entry_problems(directory: Path, entry: Path) -> list[str]:
    """Return why ``entry``, directly in ``directory``, is not a fragment."""
    if entry.is_dir():
        nested = sorted(path for path in entry.rglob("*") if not path.is_dir())
        if not nested:
            return [
                (
                    f"{directory.name}/{entry.name}/ is an empty folder inside "
                    f"{directory.name}/. Delete it."
                )
            ]
        return [
            (
                f"{directory.name}/{path.relative_to(directory).as_posix()} is in "
                f"a folder inside {directory.name}/, and the release reads only "
                f"files directly in {directory.name}/. Move it to "
                f"{directory.name}/<slug>.<type>.md, where {TERMS}."
            )
            for path in nested
        ]
    if entry.name == KEEP_FILE:
        return []
    problem = _file_problem(directory, entry)
    return [problem] if problem else []


def fragment_problems(directory: Path) -> list[str]:
    """Name each file in ``directory`` that the release can't read as a fragment.

    That is each file in a folder inside it, and each file directly in it,
    other than .gitkeep, with another name or type, or with no text.
    """
    if not directory.is_dir():
        return []
    return [
        problem
        for entry in sorted(directory.iterdir())
        for problem in _entry_problems(directory, entry)
    ]


def fragment_files(directory: Path) -> list[Path]:
    """Return the fragments directly in ``directory``, by file name."""
    if not directory.is_dir():
        return []
    return [
        entry
        for entry in sorted(directory.iterdir())
        if not entry.is_dir()
        and entry.name != KEEP_FILE
        and _file_problem(directory, entry) is None
    ]


def release_bump(directory: Path) -> str | None:
    """Return the part of the version the fragments in ``directory`` raise.

    "major" for any breaking fragment, "minor" for any added or removed one,
    else "patch"; None when there is no fragment, so the merge releases
    nothing. When ``directory`` holds anything that isn't a fragment, name
    each such file and exit with status 1: the release must not go ahead
    without it.
    """
    problems = fragment_problems(directory)
    if problems:
        print(
            f"The release stops: {directory.name}/ holds files that are not "
            "changelog fragments.",
            file=sys.stderr,
        )
        for problem in problems:
            print(problem, file=sys.stderr)
        raise SystemExit(1)
    types = {_fragment_type(path.name) for path in fragment_files(directory)}
    if not types:
        return None
    if "breaking" in types:
        return "major"
    if types & {"added", "removed"}:
        return "minor"
    return "patch"
