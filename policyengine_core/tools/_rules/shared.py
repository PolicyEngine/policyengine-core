"""The rules core declares for other repositories' registries.

They are in ``shared_rules.toml``, beside this module: each check with the
command that runs it, and each rule with the check that enforces it. A
registry includes them by name (``[[include]]``) instead of copying their text.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from functools import cache
from importlib import resources
from typing import Any, TypeVar

from policyengine_core.tools._rules.model import Tier

SHARED_RULES_FILE = "shared_rules.toml"
# A rule's rationale is a file of core's repository, under this folder.
RATIONALE_FOLDER = "docs/"
RATIONALE_URL = "https://github.com/PolicyEngine/policyengine-core/blob/master/"

_Entry = TypeVar("_Entry", "SharedCheck", "SharedRule")


class SharedRulesError(ValueError):
    """The shared rules are not well formed."""


@dataclass(frozen=True)
class SharedCheck:
    """A ``[[check]]``: a check that other repositories run, and its command."""

    id: str
    command: str


@dataclass(frozen=True)
class SharedRule:
    """A ``[[rule]]`` that ``check`` enforces in a repository that includes it."""

    id: str
    check: str
    category: str
    tier: Tier
    statement: str
    rationale: str

    @property
    def guide(self) -> str:
        """The address of the rule's explanation in core's repository."""
        return RATIONALE_URL + self.rationale


@dataclass(frozen=True)
class SharedRules:
    """Every check and rule in the file, in its order."""

    checks: tuple[SharedCheck, ...]
    rules: tuple[SharedRule, ...]

    def check(self, check_id: str) -> SharedCheck | None:
        """Return the check with ``check_id``, or None if core has none."""
        return next((check for check in self.checks if check.id == check_id), None)

    def rules_of(self, check_id: str) -> dict[str, SharedRule]:
        """Return the rules that a check enforces, by id."""
        return {rule.id: rule for rule in self.rules if rule.check == check_id}


@cache
def load_shared_rules() -> SharedRules:
    """Return the rules that the installed core declares."""
    package = resources.files("policyengine_core.tools._rules")
    return parse_shared_rules((package / SHARED_RULES_FILE).read_text(encoding="utf-8"))


def parse_shared_rules(text: str) -> SharedRules:
    """Read the file's text, and raise SharedRulesError if it is not well formed."""
    raw = tomllib.loads(text)
    unknown = sorted(set(raw) - {"check", "rule"})
    if unknown:
        message = f"unknown tables {unknown}"
        raise SharedRulesError(message)
    checks = _entries(raw, "check", SharedCheck)
    rules = _entries(raw, "rule", SharedRule)
    check_ids = {check.id for check in checks}
    for rule in rules:
        if rule.check not in check_ids:
            message = f"rule {rule.id} names an unknown check '{rule.check}'"
            raise SharedRulesError(message)
        if not rule.rationale.startswith(RATIONALE_FOLDER):
            message = (
                f"rule {rule.id}'s rationale {rule.rationale} isn't under "
                f"{RATIONALE_FOLDER}"
            )
            raise SharedRulesError(message)
    return SharedRules(checks, rules)


def _entries(
    raw: dict[str, Any], table: str, entry_type: type[_Entry]
) -> tuple[_Entry, ...]:
    """Read each ``[[table]]``, whose keys are exactly the fields of ``entry_type``."""
    names = [field.name for field in fields(entry_type)]
    entries: dict[str, _Entry] = {}
    for number, values in enumerate(raw.get(table, []), 1):
        label = f"{table} {values.get('id', f'#{number}')}"
        for name in names:
            if not isinstance(values.get(name), str) or not values[name].strip():
                message = f"{label} has no {name}"
                raise SharedRulesError(message)
        unknown = sorted(set(values) - set(names))
        if unknown:
            message = f"{label} has unknown keys {unknown}"
            raise SharedRulesError(message)
        if values["id"] in entries:
            message = f"duplicate {label}"
            raise SharedRulesError(message)
        if "tier" in values:
            values["tier"] = _tier(label, values["tier"])
        entries[values["id"]] = entry_type(**values)
    return tuple(entries.values())


def _tier(label: str, value: str) -> Tier:
    try:
        tier = Tier(value)
    except ValueError:
        message = f"{label}'s tier is '{value}', not one of {[str(t) for t in Tier]}"
        raise SharedRulesError(message) from None
    if tier is Tier.JUDGMENT:
        # Such a rule never blocks, but a repository's check fails on a shared one.
        message = f"{label}'s tier is '{value}', but a check enforces it"
        raise SharedRulesError(message)
    return tier
