"""Fail a pull request that adds no changelog fragment, or anything else there.

A merge to master releases core from the fragments in changelog.d, so every
pull request adds one. A Dependabot pull request that changes only uv.lock
needs none: it changes no requirement a release declares, and a merge without
fragments releases nothing (.github/update-version.sh). The check reads
changelog.d through .github/changelog_fragments.py, as the release does, so it
also fails on any file there that the release can't read as a fragment, for
every pull request.

Environment:
    PR_AUTHOR: the login of the pull request's author.
    BASE_REF: the branch it merges into, fetched as origin/<BASE_REF>.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG_DIRECTORY = ROOT / "changelog.d"
DEPENDABOT = "dependabot[bot]"
LOCK_FILE = "uv.lock"


def changed_files(base_ref: str) -> list[str]:
    """Return the files the pull request changes.

    The three-dot diff starts at the merge base with the base branch, so it
    lists only the pull request's own changes, even when the base has moved.
    """
    listed = subprocess.run(
        ["git", "diff", "--name-only", f"origin/{base_ref}...HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return listed.splitlines()


def is_lock_only_dependabot_update(author: str, files: list[str]) -> bool:
    """Say whether Dependabot opened the pull request and it changes only uv.lock."""
    return author == DEPENDABOT and files == [LOCK_FILE]


def load_changelog_fragments() -> ModuleType:
    """Load .github/changelog_fragments.py from this script's folder, by its path.

    This works when CI runs the script and when a test loads it by path; a
    plain import would find the module only in the first case.
    """
    location = Path(__file__).with_name("changelog_fragments.py")
    spec = importlib.util.spec_from_file_location("changelog_fragments", location)
    if spec is None or spec.loader is None:
        message = f"Could not load {location}"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


changelog_fragments = load_changelog_fragments()


def main() -> int:
    """Return 0 when changelog.d holds fragments only, and has one if it must.

    Every pull request fails on a file in changelog.d that isn't a fragment,
    Dependabot's included, since the release stops on it whichever pull
    request merges; print an error for each. Then a Dependabot pull request
    that changes only uv.lock passes, and any other needs a fragment.
    """
    problems = changelog_fragments.fragment_problems(CHANGELOG_DIRECTORY)
    for problem in problems:
        print(f"::error::{problem}")
    author = os.environ.get("PR_AUTHOR", "")
    if author == DEPENDABOT:
        if problems:
            return 1
        base_ref = os.environ.get("BASE_REF", "")
        if not base_ref:
            print(
                "::error::BASE_REF, the branch the pull request merges into, is unset"
            )
            return 1
        if is_lock_only_dependabot_update(author, changed_files(base_ref)):
            print(
                "Dependabot's pull request changes only uv.lock, which releases "
                "nothing; it needs no fragment."
            )
            return 0
    if not changelog_fragments.fragment_files(CHANGELOG_DIRECTORY):
        print("::error::No changelog fragment found in changelog.d/")
        print(
            "Add one with: echo 'Description.' > changelog.d/<slug>.<type>.md, "
            f"where {changelog_fragments.TERMS}."
        )
        return 1
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
