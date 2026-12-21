"""The record of deprecated names: deprecated_names.toml, beside this file.

Every deprecated name of policyengine-core has an entry there (rule
core.compatibility.deprecated-names-recorded). This module is the one
definition of the record, which three readers share:

- deprecation.py, whose warnings take their messages from it;
- .github/check_removed_names.py, which refuses a public name's removal until
  90 days after the release that first warned (rule
  core.compatibility.removed-names-waited). It loads this file by its path,
  since the check-changelog job doesn't install core, so this module uses
  only the standard library;
- the snapshot of public names, whose ``deprecated`` key lists the recorded
  names that are still public.

A record name of a public name is its path in a public module:
``policyengine_core.model_api.where`` for a module's name, or
``policyengine_core.Simulation.derivative`` for a member of a public class,
which the snapshot writes as ``Simulation.derivative``.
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
RELEASE = re.compile(r"\d+\.\d+\.\d+")
REQUIRED_KEYS = ("name", "kind", "replacement")
OPTIONAL_KEYS = ("first_release", "covered_by")


class DeprecatedName(NamedTuple):
    """One entry of the record: a deprecated name, and what replaces it."""

    name: str
    kind: str
    replacement: str
    # The first release that warns: UNRELEASED until it is released, or None
    # while nothing warns.
    first_release: str | None
    # The entry whose warning reaches this name's users, if this name has no
    # warning of its own.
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


def read_record(text: str) -> dict[str, DeprecatedName]:
    """Return the record's entries by name, in the order it lists them.

    Raise ValueError naming every problem: a table that isn't an entry, an
    entry without a name, kind or replacement, an unknown key, kind or
    first_release, a name listed twice, or a covered_by that names no entry.
    """
    document = tomllib.loads(text)
    problems = [
        f"The record has {key!r}, but holds only [[{TABLE}]] tables"
        for key in sorted(set(document) - {TABLE})
    ]
    tables = document.get(TABLE, [])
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
    problems.extend(
        f"{entry.name} has the covered_by {entry.covered_by}, which is no other entry"
        for entry in entries.values()
        if entry.covered_by is not None
        and (entry.covered_by not in entries or entry.covered_by == entry.name)
    )
    if problems:
        raise ValueError("\n".join(problems))
    return entries


def with_first_release(text: str, version: str) -> str:
    """Return the record's text with ``version`` for each first_release "next".

    Interface stub: the next commit writes it.
    """
    del version
    return text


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
