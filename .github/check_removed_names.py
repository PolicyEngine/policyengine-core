"""Fail a pull request that removes a public name or a module too soon.

A deprecated public name keeps working, with a warning, for at least 90 days
after the first release that warns, and its removal is a breaking change
(rule core.compatibility.removed-names-waited). This check compares the
snapshot of public names, policyengine_core/_public_names/public_names.json,
at the merge base with the pull request's; a rename counts as a removal and
an addition. It compares core's files too, since other packages import from
modules that aren't public: a module that is gone needs what a public name does,
unless a part of its path starts with an underscore or is a tests folder. A
package that is gone counts once, without the modules that it held.

A class's member that the pull request marks @internal, for core's own use, isn't
removed: it moves to the snapshot's core_internal, and still works. The names
there aren't public, so they may be removed at any time.

Each name or module the pull request removes needs:

- an entry in the record of deprecated names at the merge base,
  policyengine_core/_public_names/deprecated_names.toml, whose first_release
  has been released. An entry still saying next, or without first_release,
  refuses the removal, since nothing has warned yet. For a module, the entry has
  the kind module: the record's [import_paths] table says that every internal
  module is deprecated, but nothing warns about them, so it allows no removal;
- that release's date in CHANGELOG.md at least 90 days before today;
- a breaking changelog fragment that the pull request adds.

Only the release writes a version into first_release. Once the merge base has
a record, a pull request that adds an entry, or changes an entry's
first_release, fails too unless the new first_release is next or left out.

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
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from types import ModuleType

    from policyengine_core._public_names.deprecated_names import DeprecatedName

ROOT = Path(__file__).resolve().parent.parent
CORE_FOLDER = "policyengine_core"
PUBLIC_NAMES = f"{CORE_FOLDER}/_public_names"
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
    class's own name in its module is the removed name. So is a member that
    ``head`` lists as core-internal, since it still works.
    """
    head_classes = head.get("classes", {})
    kept_classes = {
        class_name: members
        for class_name, members in base.get("classes", {}).items()
        if class_name in head_classes
    }
    compared = {"modules": base.get("modules", {}), "classes": kept_classes}
    core_internal = public_names({"classes": head.get("core_internal", {})})
    return sorted(public_names(compared) - public_names(head) - core_internal)


def importable_modules(files: Iterable[str]) -> set[str]:
    """Return the modules among core's files that other packages can rely on.

    A path with a part that starts with an underscore is private, and a tests
    folder holds nothing that a package imports.
    """
    modules = set()
    for file in map(PurePosixPath, files):
        parts = file.with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if file.suffix == ".py" and not any(
            part.startswith("_") or part == "tests" for part in parts
        ):
            modules.add(".".join(parts))
    return modules


def removed_modules(base_files: Iterable[str], head_files: Iterable[str]) -> list[str]:
    """Return the modules ``base_files`` has and ``head_files`` doesn't, sorted.

    The modules of a package that is gone whole are left out: the package is the
    removed module. A module that becomes a package of the same name isn't gone.
    """
    head_modules = importable_modules(head_files)
    gone = importable_modules(base_files) - head_modules
    gone_whole = [
        package
        for package in gone
        if not any(module.startswith(f"{package}.") for module in head_modules)
    ]
    return sorted(
        module
        for module in gone
        if not any(module.startswith(f"{package}.") for package in gone_whole)
    )


def release_dates(changelog: str) -> dict[str, date]:
    """Return each release's date, by version, from CHANGELOG.md's headings."""
    return {
        heading["version"]: date.fromisoformat(heading["date"])
        for heading in RELEASE_HEADING.finditer(changelog)
    }


def removal_problem(
    name: str, entry: DeprecatedName | None, dates: Mapping[str, date], today: date
) -> str | None:
    """Return why ``name`` may not be removed on ``today``, or None if it may."""
    if entry is None:
        return (
            f"{name} was removed, but the record of deprecated names ({RECORD}) "
            "at the merge base has no entry for it. Deprecate it first, and remove "
            f"it 90 days after the release that first warns ({GUIDE})."
        )
    release = entry.first_release
    if release is None or release == deprecated_names.UNRELEASED:
        shown = "left out" if release is None else f'"{release}"'
        return (
            f"{name} was removed, but the first_release of its entry "
            f"{entry.name} is {shown}: nothing has warned yet. "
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
    entries: Mapping[str, DeprecatedName],
    dates: Mapping[str, date],
    today: date,
    *,
    breaking: bool,
) -> list[str]:
    """Return why the removal of ``removed`` is refused on ``today``.

    ``entries`` are the merge base's record entries: the public ones, by the
    snapshot's form of each name (deprecated_names.public_entries), and those of
    modules, by the module's name; ``breaking`` says whether the pull request
    adds a breaking changelog fragment.
    """
    found = [
        problem
        for name in removed
        if (problem := removal_problem(name, entries.get(name), dates, today))
    ]
    if removed and not breaking:
        found.append(
            "Removing a public name or a module is a breaking change: add a "
            f"changelog fragment {CHANGELOG_DIRECTORY}/<slug>.breaking.md."
        )
    return found


def added_fragments(root: Path, base: str) -> list[str]:
    """Return the names of the changelog fragments the pull request adds.

    A fragment that the base branch already holds, waiting for its release,
    isn't the pull request's. A renamed fragment counts as added.
    """
    listed = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--no-renames",
            "--diff-filter=A",
            base,
            "HEAD",
            "--",
            CHANGELOG_DIRECTORY,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [Path(line).name for line in listed.splitlines()]


def adds_breaking_fragment(root: Path, base: str) -> bool:
    """Say whether the pull request adds a breaking changelog fragment."""
    return any(
        found is not None and found["type"] == "breaking"
        for found in map(
            changelog_fragments.FRAGMENT_NAME.fullmatch, added_fragments(root, base)
        )
    )


def merge_base(root: Path, base_ref: str) -> str:
    """Return the merge base of origin/<base_ref> and HEAD.

    On GitHub's checkout of a pull request, HEAD merges the pull request into
    the base branch's tip, so this is that tip. On the pull request's own
    branch, it is the commit where the branch left the base branch.
    """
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


def core_files(root: Path, revision: str) -> list[str]:
    """Return the paths of the files in core's package at ``revision``."""
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--name-only", revision, "--", CORE_FOLDER],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    return listed.decode("utf-8").split("\0")[:-1]


def first_release_problems(
    base: Mapping[str, DeprecatedName], head: Mapping[str, DeprecatedName]
) -> list[str]:
    """Return why the pull request's new or changed record entries are refused.

    Only the release writes a version into first_release. An entry that the
    pull request adds, or whose first_release it changes, says "next", or
    leaves first_release out while nothing warns: a release written there
    would let the next pull request remove the name without 90 days of
    warnings.
    """
    found = []
    for name, entry in head.items():
        release = entry.first_release
        if release is None or release == deprecated_names.UNRELEASED:
            continue
        before = base.get(name)
        if before is not None and before.first_release == release:
            continue
        found.append(
            f'{name}: the pull request sets its first_release to "{release}". A '
            f'new or changed entry says "{deprecated_names.UNRELEASED}", and the '
            f"release writes its version in ({GUIDE})."
        )
    return found


def record_problems(
    root: Path, base_record: Mapping[str, DeprecatedName] | None
) -> list[str]:
    """Return why the pull request's changes to the record are refused.

    ``base_record`` is the merge base's record, or None while it has none:
    then the pull request adds the record, with the releases of warnings that
    shipped before it, and nothing is compared.
    """
    if base_record is None:
        return []
    head_file = root / RECORD
    if not head_file.is_file():
        deleted = (
            f"The pull request deletes {RECORD}, the record of deprecated names, "
            "from which warnings take their messages."
        )
        return [deleted]
    try:
        head = deprecated_names.read_record(head_file.read_text(encoding="utf-8"))
    except ValueError as error:
        return [f"{RECORD} can't be read: {error}"]
    return first_release_problems(base_record, head)


def removal_problems(
    root: Path, base: str, base_record: Mapping[str, DeprecatedName], today: date
) -> list[str]:
    """Return why the pull request may not yet remove what it removes.

    That is the public names and the modules that the merge base has and the
    pull request doesn't.
    """
    names: list[str] = []
    entries: dict[str, DeprecatedName] = {}
    base_text = read_at(root, base, SNAPSHOT)
    head_file = root / SNAPSHOT
    if base_text is None:
        print(f"The merge base has no {SNAPSHOT}: no public names to compare.")
    elif not head_file.is_file():
        deleted = (
            f"The pull request deletes {SNAPSHOT}, the snapshot of core's public "
            "names. Write it again with make public-names."
        )
        return [deleted]
    else:
        base_snapshot = json.loads(base_text)
        names = removed_names(
            base_snapshot, json.loads(head_file.read_text(encoding="utf-8"))
        )
        entries = deprecated_names.public_entries(base_record, base_snapshot)
        print(f"Public names the pull request removes: {', '.join(names) or 'none'}")
    modules = removed_modules(core_files(root, base), core_files(root, "HEAD"))
    entries |= {
        entry.name: entry
        for entry in base_record.values()
        if entry.kind == "module" and entry.name in modules
    }
    print(f"Modules the pull request removes: {', '.join(modules) or 'none'}")
    removed = [*names, *modules]
    if not removed:
        return []
    found = problems(
        removed,
        entries,
        release_dates((root / CHANGELOG).read_text(encoding="utf-8")),
        today,
        breaking=adds_breaking_fragment(root, base),
    )
    if not found:
        print(
            "Each was deprecated at least 90 days ago, and the pull request adds "
            "a breaking changelog fragment."
        )
    return found


def main(root: Path = ROOT, today: date | None = None) -> int:
    """Return 0 unless the pull request breaks the removal rule."""
    base_ref = os.environ.get("BASE_REF", "")
    if not base_ref:
        print("::error::BASE_REF, the branch the pull request merges into, is unset")
        return 1
    base = merge_base(root, base_ref)
    # The merge base's record passed its own tests when it merged, so it is
    # read as written: a pull request may make the reader stricter.
    base_text = read_at(root, base, RECORD)
    base_record = (
        None if base_text is None else deprecated_names.read_record_unchecked(base_text)
    )
    found = [
        *record_problems(root, base_record),
        *removal_problems(
            root, base, base_record or {}, today or datetime.now(tz=UTC).date()
        ),
    ]
    for problem in found:
        print(f"::error::{problem}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
