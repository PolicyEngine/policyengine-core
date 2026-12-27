"""The record of deprecated names: deprecated_names.toml, beside this file.

Every deprecated name of policyengine-core has an entry there (rule
core.compatibility.deprecated-names-recorded). This module is the one
definition of the record, which four readers share:

- deprecation.py, whose warnings take their messages from it;
- .github/bump_version.py, the release's version script, which writes the
  release's version into each first_release that says next
  (with_first_release);
- .github/check_removed_names.py, which refuses a public name's removal until
  90 days after the release that first warned, and an entry that a pull
  request adds with a release in first_release (rule
  core.compatibility.removed-names-waited);
- the snapshot of public names, whose ``deprecated`` key lists the recorded
  names that are still public.

A record name of a public name is its path in a public module:
``policyengine_core.model_api.where`` for a module's name, or
``policyengine_core.Simulation.derivative`` for a member of a public class,
which the snapshot writes as ``Simulation.derivative``.

The two scripts load this file by its path, since neither the check-changelog
job nor the release installs core, so this module uses only the standard
library.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

RECORD_FILE = Path(__file__).resolve().parent / "deprecated_names.toml"
# Each entry is one [[deprecated_name]] table.
TABLE = "deprecated_name"
KINDS = (
    "function",
    "class",
    "method",
    "property",
    "attribute",
    "constant",
    "module",
    "call",
    "parameter key",
)
# The first_release of an entry whose first warning isn't released yet. The
# release's version script writes its version in.
UNRELEASED = "next"
# A first_release that says next, in either kind of TOML quotes, after its key
# and the key's spacing, on a text line of its own.
UNRELEASED_FIRST_RELEASE = re.compile(
    r"""^(?P<key>[ \t]*first_release[ \t]*=[ \t]*)(?P<quote>["'])next(?P=quote)""",
    re.MULTILINE,
)
RELEASE = re.compile(r"\d+\.\d+\.\d+")
REQUIRED_KEYS = ("name", "kind", "replacement")
OPTIONAL_KEYS = ("first_release", "covered_by")


class ImportPaths(NamedTuple):
    """The record's rule on import paths: core's other modules are deprecated.

    A path in a module of core that isn't one of the three public ones is
    deprecated, in ``import`` statements of other packages, without an entry
    of its own.
    """

    # Modules that stay importable beside the three public ones, with the
    # modules below them.
    kept: tuple[str, ...]
    # For each name or module that other packages import and no public module
    # exports, by the path of its definition, what to do instead.
    no_public_path: dict[str, str]


class DeprecatedName(NamedTuple):
    """One entry of the record: a deprecated name, and what replaces it."""

    name: str
    kind: str
    replacement: str
    # The first release that warns: UNRELEASED until it is released, or None
    # for a name whose use core can't detect, which nothing warns about.
    first_release: str | None
    # The entry whose warning reaches this name's users, if this name has no
    # warning of its own. That entry has no covered_by.
    covered_by: str | None


def _table_problems(number: int, table: Mapping[str, object]) -> list[str]:
    """Return what is wrong with the ``number``-th table of the record."""
    name = table.get("name")
    shown = name if isinstance(name, str) else f"[[{TABLE}]] number {number}"
    problems = []
    unknown = sorted(set(table) - {*REQUIRED_KEYS, *OPTIONAL_KEYS})
    if unknown:
        problems.append(
            f"{shown} has keys the record doesn't use: {', '.join(unknown)}"
        )
    problems.extend(
        f"{shown} has no {key}, a string that isn't empty"
        for key in REQUIRED_KEYS
        if not (isinstance(table.get(key), str) and str(table[key]).strip())
    )
    kind = table.get("kind")
    if isinstance(kind, str) and kind not in KINDS:
        problems.append(
            f"{shown} has the kind {kind!r}, which is not one of {', '.join(KINDS)}"
        )
    first_release = table.get("first_release")
    if first_release is not None and not (
        isinstance(first_release, str)
        and (first_release == UNRELEASED or RELEASE.fullmatch(first_release))
    ):
        problems.append(
            f"{shown} has the first_release {first_release!r}, which is neither "
            f'a release such as "3.50.0" nor "{UNRELEASED}"'
        )
    covered_by = table.get("covered_by")
    if covered_by is not None and not isinstance(covered_by, str):
        problems.append(f"{shown} has a covered_by that isn't a name")
    return problems


def _covered_by_problems(entries: Mapping[str, DeprecatedName]) -> list[str]:
    """Return each covered_by that names no entry that warns itself.

    A covered_by of its own would let entries name each other, and none of
    them warn; an entry without first_release doesn't warn. An entry with a
    covered_by needs its own first_release, since the removal check refuses
    the removal of a name whose entry has none.
    """
    problems = []
    for entry in entries.values():
        if entry.covered_by is None:
            continue
        covering = entries.get(entry.covered_by)
        if covering is None or covering is entry:
            problems.append(
                f"{entry.name} has the covered_by {entry.covered_by}, which is no "
                "other entry"
            )
        elif covering.covered_by is not None:
            problems.append(
                f"{entry.name} has the covered_by {entry.covered_by}, which has a "
                "covered_by of its own: name the entry whose own warning reaches "
                "the users"
            )
        elif entry.first_release is None:
            problems.append(
                f"{entry.name} has a covered_by but no first_release: write "
                f'first_release = "{UNRELEASED}"'
            )
        elif covering.first_release is None:
            problems.append(
                f"{entry.name} has the covered_by {entry.covered_by}, which has no "
                "first_release, so nothing warns about it"
            )
    return problems


def read_record(text: str) -> dict[str, DeprecatedName]:
    """Return the record's entries by name, in the order it lists them.

    Raise ValueError naming every problem: a key other than an array of
    [[deprecated_name]] tables, an entry without a name, kind or replacement,
    an unknown key, kind or first_release, a name listed twice, or a
    covered_by on an entry without first_release, or that names no other
    entry, one with a covered_by of its own or one without first_release.
    """
    document = tomllib.loads(text)
    problems = [
        f"The record has {key!r}, but holds only [[{TABLE}]] tables"
        for key in sorted(set(document) - {TABLE})
    ]
    tables = document.get(TABLE, [])
    if not (
        isinstance(tables, list) and all(isinstance(table, dict) for table in tables)
    ):
        problems.append(f"{TABLE} isn't an array of tables, one [[{TABLE}]] per name")
        tables = []
    entries: dict[str, DeprecatedName] = {}
    for number, table in enumerate(tables, start=1):
        found = _table_problems(number, table)
        if found:
            problems.extend(found)
            continue
        name = table["name"]
        if name in entries:
            problems.append(f"{name} is in the record more than once")
            continue
        entries[name] = DeprecatedName(
            name=name,
            kind=table["kind"],
            replacement=table["replacement"],
            first_release=table.get("first_release"),
            covered_by=table.get("covered_by"),
        )
    problems.extend(_covered_by_problems(entries))
    if problems:
        raise ValueError("\n".join(problems))
    return entries


def read_import_paths(text: str) -> ImportPaths:
    """Return the record's rule on import paths, its [import_paths] table."""
    raise NotImplementedError(text)


def _text_or_none(value: object) -> str | None:
    """Return ``value`` if it is a string, or None."""
    return value if isinstance(value, str) else None


def read_record_unchecked(text: str) -> dict[str, DeprecatedName]:
    """Return the record's entries as written, without read_record's checks.

    The removal check reads the merge base's record with this: that record
    passed its own tests when it merged, and a pull request that makes
    read_record stricter is still compared with it. A table without a
    string name is left out, and the first table of a name counts.
    """
    tables = tomllib.loads(text).get(TABLE, [])
    entries: dict[str, DeprecatedName] = {}
    for table in tables if isinstance(tables, list) else []:
        if not (isinstance(table, dict) and isinstance(table.get("name"), str)):
            continue
        entries.setdefault(
            table["name"],
            DeprecatedName(
                name=table["name"],
                kind=str(table.get("kind", "")),
                replacement=str(table.get("replacement", "")),
                first_release=_text_or_none(table.get("first_release")),
                covered_by=_text_or_none(table.get("covered_by")),
            ),
        )
    return entries


def with_first_release(text: str, version: str) -> str:
    """Return the record's text with ``version`` for each first_release "next".

    The release's version script writes the result. Raise ValueError naming
    each entry that still says next afterwards, because its first_release is
    written in a form this doesn't rewrite, such as an inline table or
    triple quotes; the record's tests call this, so such an entry fails its
    pull request rather than the release.
    """
    filled = UNRELEASED_FIRST_RELEASE.sub(
        lambda found: f'{found["key"]}"{version}"', text
    )
    left = [
        entry.name
        for entry in read_record(filled).values()
        if entry.first_release == UNRELEASED
    ]
    if left:
        message = (
            f'{", ".join(left)} still say first_release "{UNRELEASED}" after '
            f"the release wrote {version}. Write each as "
            f'first_release = "{UNRELEASED}" on a text line of its own.'
        )
        raise ValueError(message)
    return filled


def public_form(name: str, snapshot: Mapping) -> str | None:
    """Return how the snapshot of public names writes a record name, or None.

    A public module's name is written as itself, and a public class's member
    as ``<Class>.<member>``. Return None when ``name`` isn't a public path in
    the snapshot.
    """
    modules = snapshot.get("modules", {})
    classes = snapshot.get("classes", {})
    module, _, attribute = name.rpartition(".")
    if attribute in modules.get(module, ()):
        return name
    owner_module, _, class_name = module.rpartition(".")
    if class_name in modules.get(owner_module, ()) and attribute in classes.get(
        class_name, ()
    ):
        return f"{class_name}.{attribute}"
    return None


def public_entries(
    record: Mapping[str, DeprecatedName], snapshot: Mapping
) -> dict[str, DeprecatedName]:
    """Return the record's entries that are public, by how the snapshot writes each."""
    entries: dict[str, DeprecatedName] = {}
    for name, entry in record.items():
        form = public_form(name, snapshot)
        if form is not None:
            entries.setdefault(form, entry)
    return entries


def still_public(names: Iterable[str], snapshot: Mapping) -> list[str]:
    """Return the record names that are public in the snapshot, sorted."""
    return sorted(name for name in names if public_form(name, snapshot) is not None)
