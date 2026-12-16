"""Fail a pull request that adds no changelog fragment.

A merge to master releases core from the fragments in changelog.d, so every
pull request adds one. A Dependabot pull request that changes only uv.lock
needs none: it changes no requirement a release declares, and a merge without
fragments releases nothing (.github/update-version.sh).

Environment:
    PR_AUTHOR: the login of the pull request's author.
    BASE_REF: the branch it merges into, fetched as origin/<BASE_REF>.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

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


def has_fragment(changelog_dir: Path) -> bool:
    """Say whether ``changelog_dir`` holds a file other than ``.gitkeep``."""
    return any(
        path.is_file() and path.name != ".gitkeep" for path in changelog_dir.rglob("*")
    )


def main() -> int:
    """Return 0 when the pull request has a fragment or needs none, else 1."""
    author = os.environ.get("PR_AUTHOR", "")
    if author == DEPENDABOT:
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
    if has_fragment(CHANGELOG_DIRECTORY):
        return 0
    print("::error::No changelog fragment found in changelog.d/")
    print(
        "Add one with: echo 'Description.' > "
        "changelog.d/$(git branch --show-current).<type>.md"
    )
    print("Types: added, changed, fixed, removed, breaking")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
