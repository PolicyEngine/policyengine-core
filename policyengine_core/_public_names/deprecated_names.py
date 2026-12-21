"""The record of deprecated names: deprecated_names.toml, beside this file.

The interface only: the next commit reads the record.
"""

from __future__ import annotations

from typing import NamedTuple


class DeprecatedName(NamedTuple):
    """One entry of the record."""

    name: str
    kind: str
    replacement: str
    first_release: str | None
    covered_by: str | None


def read_record(text: str) -> dict[str, DeprecatedName]:
    """Return the record's entries by name."""
    del text
    return {}


def public_form(name: str, snapshot: dict) -> str | None:
    """Return how the snapshot of public names writes a record name, or None."""
    del name, snapshot
    return None


def public_entries(
    record: dict[str, DeprecatedName], snapshot: dict
) -> dict[str, DeprecatedName]:
    """Return the record's public entries, by how the snapshot writes each name."""
    del record, snapshot
    return {}


def still_public(names: object, snapshot: dict) -> list[str]:
    """Return the record names that the snapshot holds, sorted."""
    del names, snapshot
    return []
