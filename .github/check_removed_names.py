"""Fail a pull request that removes a public name too soon.

A deprecated public name keeps working, with a warning, for at least 90 days
after the first release that warns, and its removal is a breaking change
(rule core.compatibility.removed-names-waited). This check compares the
snapshot of public names, policyengine_core/_public_names/public_names.json,
at the merge base with the pull request's; a rename counts as a removal and
an addition. Each name the pull request removes needs:

- an entry in the record of deprecated names at the merge base,
  policyengine_core/_public_names/deprecated_names.toml, whose first_release
  has been released. An entry still saying next, or without first_release,
  refuses the removal, since nothing has warned yet;
- that release's date in CHANGELOG.md at least 90 days before today;
- a breaking changelog fragment in the pull request.

The check-changelog job runs it with the runner's python3, without installing
core, so it loads policyengine_core/_public_names/deprecated_names.py, the one
definition of the record, by its path, as it loads changelog_fragments.py.

Environment:
    BASE_REF: the branch the pull request merges into, fetched as origin/<BASE_REF>.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from policyengine_core._public_names.deprecated_names import DeprecatedName

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_NAMES = "policyengine_core/_public_names"
SNAPSHOT = f"{PUBLIC_NAMES}/public_names.json"
RECORD = f"{PUBLIC_NAMES}/deprecated_names.toml"
CHANGELOG = "CHANGELOG.md"
CHANGELOG_DIRECTORY = "changelog.d"
GUIDE = "docs/engineering/skills/deprecations.md"
WAITING_PERIOD = timedelta(days=90)
# A release's heading, such as "## [3.50.0] - 2026-12-20"; older ones add a
# time after the date.
RELEASE_HEADING = re.compile(
    r"^## \[(?P<version>\d+\.\d+\.\d+)\] - (?P<date>\d{4}-\d{2}-\d{2})", re.MULTILINE
)


def load_by_path(name: str, location: Path) -> ModuleType:
    """Load the module at ``location`` by its path.

    This works when CI runs the script and when a test loads it by path; a
    plain import would find neither module.
    """
    spec = importlib.util.spec_from_file_location(name, location)
    if spec is None or spec.loader is None:
        message = f"Could not load {location}"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deprecated_names = load_by_path(
    "deprecated_names", ROOT / PUBLIC_NAMES / "deprecated_names.py"
)
changelog_fragments = load_by_path(
    "changelog_fragments", Path(__file__).with_name("changelog_fragments.py")
)


def public_names(snapshot: Mapping) -> set[str]:
    """Return the snapshot's names: <module>.<name>, and <Class>.<member>."""
    names = {
        f"{module}.{name}"
        for module, module_names in snapshot.get("modules", {}).items()
        for name in module_names
    }
    names |= {
        f"{class_name}.{member}"
        for class_name, members in snapshot.get("classes", {}).items()
        for member in members
    }
    return names


def removed_names(base: Mapping, head: Mapping) -> list[str]:
    """Return the public names ``base`` has and ``head`` doesn't, sorted.

    The members of a class that ``head`` no longer lists are left out: the
    class's own name in its module is the removed name.
    """
    head_classes = head.get("classes", {})
    kept_classes = {
        class_name: members
        for class_name, members in base.get("classes", {}).items()
        if class_name in head_classes
    }
    compared = {"modules": base.get("modules", {}), "classes": kept_classes}
    return sorted(public_names(compared) - public_names(head))


def release_dates(changelog: str) -> dict[str, date]:
    """Return each release's date, by version, from CHANGELOG.md's headings."""
    return {
        heading["version"]: date.fromisoformat(heading["date"])
        for heading in RELEASE_HEADING.finditer(changelog)
    }


def removal_problem(
    name: str, entry: object | None, dates: Mapping[str, date], today: date
) -> str | None:
    """Return why ``name`` may not be removed on ``today``, or None if it may."""
    if entry is None:
        return (
            f"{name} was removed, but the record of deprecated names ({RECORD}) "
            "at the merge base has no entry for it. Deprecate it first, and remove "
            f"it 90 days after the release that first warns ({GUIDE})."
        )
    release = getattr(entry, "first_release", None)
    if release is None or release == deprecated_names.UNRELEASED:
        shown = "left out" if release is None else f'"{release}"'
        return (
            f"{name} was removed, but the first_release of its entry "
            f"{getattr(entry, 'name', name)} is {shown}: nothing has warned yet. "
            "Remove it 90 days after the release that first warns."
        )
    released_on = dates.get(release)
    if released_on is None:
        return (
            f"{name} was removed, but release {release}, its entry's "
            f"first_release, has no heading in {CHANGELOG}, so the 90 days "
            "can't be counted."
        )
    may_go_from = released_on + WAITING_PERIOD
    if today < may_go_from:
        return (
            f"{name} was removed {(today - released_on).days} days after release "
            f"{release} ({released_on.isoformat()}) first warned. It may go from "
            f"{may_go_from.isoformat()}, 90 days after."
        )
    return None


def problems(
    removed: list[str],
    entries: Mapping,
    dates: Mapping[str, date],
    today: date,
    *,
    breaking: bool,
) -> list[str]:
    """Return why the removal of ``removed`` is refused on ``today``.

    ``entries`` are the merge base's public record entries, by the snapshot's
    form of each name (deprecated_names.public_entries); ``breaking`` says
    whether the pull request adds a breaking changelog fragment.
    """
    found = [
        problem
        for name in removed
        if (problem := removal_problem(name, entries.get(name), dates, today))
    ]
    if removed and not breaking:
        found.append(
            "Removing a public name is a breaking change: add a changelog "
            f"fragment {CHANGELOG_DIRECTORY}/<slug>.breaking.md."
        )
    return found


def first_release_problems(
    base: Mapping[str, DeprecatedName], head: Mapping[str, DeprecatedName]
) -> list[str]:
    """Return why the pull request's new or changed entries are refused.

    Interface stub: the next commit writes it.
    """
    del base, head
    return []


def adds_breaking_fragment(directory: Path) -> bool:
    """Say whether ``directory`` holds a breaking changelog fragment."""
    return any(
        changelog_fragments.FRAGMENT_NAME.fullmatch(path.name)["type"] == "breaking"
        for path in changelog_fragments.fragment_files(directory)
    )


def merge_base(root: Path, base_ref: str) -> str:
    """Return the commit where the pull request left origin/<base_ref>."""
    return subprocess.run(
        ["git", "merge-base", f"origin/{base_ref}", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def read_at(root: Path, revision: str, path: str) -> str | None:
    """Return the text of ``path`` at ``revision``, or None if it has no such file."""
    shown = subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    return shown.stdout.decode("utf-8") if shown.returncode == 0 else None


def main(root: Path = ROOT, today: date | None = None) -> int:
    """Return 0 unless the pull request removes a public name too soon."""
    base_ref = os.environ.get("BASE_REF", "")
    if not base_ref:
        print("::error::BASE_REF, the branch the pull request merges into, is unset")
        return 1
    base = merge_base(root, base_ref)
    base_text = read_at(root, base, SNAPSHOT)
    if base_text is None:
        print(f"The merge base has no {SNAPSHOT}: no public names to compare.")
        return 0
    head_file = root / SNAPSHOT
    if not head_file.is_file():
        print(
            f"::error::The pull request deletes {SNAPSHOT}, the snapshot of "
            "core's public names. Write it again with make public-names."
        )
        return 1
    base_snapshot = json.loads(base_text)
    removed = removed_names(
        base_snapshot, json.loads(head_file.read_text(encoding="utf-8"))
    )
    if not removed:
        print("The pull request removes no public name.")
        return 0
    print(f"The pull request removes these public names: {', '.join(removed)}")
    record = deprecated_names.read_record(read_at(root, base, RECORD) or "")
    found = problems(
        removed,
        deprecated_names.public_entries(record, base_snapshot),
        release_dates((root / CHANGELOG).read_text(encoding="utf-8")),
        today or datetime.now(tz=UTC).date(),
        breaking=adds_breaking_fragment(root / CHANGELOG_DIRECTORY),
    )
    for problem in found:
        print(f"::error::{problem}")
    if found:
        return 1
    print(
        "Each was deprecated at least 90 days ago, and the pull request adds a "
        "breaking changelog fragment."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
