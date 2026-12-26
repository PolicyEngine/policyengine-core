"""Load ``rules/registry.toml`` into the typed model.

Parsing reports structural problems (wrong types, unknown keys, bad enum values)
as violations instead of raising, so one run shows every problem at once.
"""

from __future__ import annotations

import re
import tomllib
from datetime import date
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

from policyengine_core.tools._rules.model import (
    Agents,
    Baseline,
    Category,
    CiRef,
    CiScripts,
    Discovery,
    Downgrade,
    Enforcer,
    Ignored,
    Include,
    IncludeException,
    Kind,
    Proof,
    Registry,
    Repository,
    Rule,
    RuleException,
    Status,
    Tier,
    Violation,
)

_EnumT = TypeVar("_EnumT", bound=Enum)

# Printed with / on every system, as the registry writes paths.
REGISTRY_PATH = PurePosixPath("rules/registry.toml")

_TOP_KEYS = {
    "schema_version",
    "repo",
    "category",
    "discovery",
    "rule",
    "agents",
    "ci_scripts",
    "issue_repository",
    "repository",
    "include",
}
_REPOSITORY_KEYS = {
    "rule_prefix",
    "pr_workflow",
    "script_directories",
    "test_directories",
    "packages",
    "file_exception_directories",
    "generated_docs",
}
# The first part of every rule id: one lowercase word.
_RULE_PREFIX = re.compile(r"[a-z][a-z0-9]*")
# A GitHub repository's owner/name.
_REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_AGENTS_KEYS = {"instructions", "adapters", "max_adapter_lines"}
_CI_SCRIPTS_KEYS = {
    "workflows",
    "test_globs",
    "multiline_baseline",
    "untested_baseline",
    "shellcheck_baseline",
}
_RULE_KEYS = {
    "id",
    "category",
    "statement",
    "rationale",
    "scope",
    "tier",
    "status",
    "autofix",
    "review_by",
    "enforcer",
    "ci",
    "proof",
    "baseline",
    "exception",
    "downgrade",
}
_DOWNGRADE_KEYS = {"reason", "issue", "max_count"}
DOWNGRADE_ISSUE_FIX = (
    "write issue = <number of the open issue that tracks restoring the rule>"
)
DOWNGRADE_MAX_COUNT_FIX = (
    "write max_count = <the highest count a pull request may raise the "
    "rule's count to>, or remove it"
)
_INCLUDE_KEYS = {"package", "check", "rules", "ci", "exception"}
_INCLUDE_EXCEPTION_KEYS = {"rule", "path", "function", "finding", "reason", "until"}
_DISCOVERY_KEYS = {
    "workflows",
    "guard_test_globs",
    "extra_guard_tests",
    "ignore_jobs",
    "ignore_tests",
}


class _Collector:
    def __init__(self) -> None:
        self.violations: list[Violation] = []

    def add(self, rule_id: str | None, message: str, fix: str) -> None:
        self.violations.append(Violation(rule_id, "schema", message, fix))

    def unknown_keys(
        self, rule_id: str | None, table: dict[str, Any], allowed: set[str], where: str
    ) -> None:
        for key in sorted(set(table) - allowed):
            self.add(
                rule_id,
                f"unknown key '{key}' in {where}",
                f"remove it or use one of {sorted(allowed)}",
            )

    def string(
        self, rule_id: str | None, table: dict[str, Any], key: str, where: str
    ) -> str:
        value = table.get(key)
        if isinstance(value, str) and value.strip():
            return value
        self.add(rule_id, f"{where}.{key} must be a non-empty string", f"set {key}")
        return ""

    def string_list(
        self,
        rule_id: str | None,
        table: dict[str, Any],
        key: str,
        where: str,
        *,
        required: bool = True,
    ) -> tuple[str, ...]:
        value = table.get(key)
        if value is None and not required:
            return ()
        if (
            isinstance(value, list)
            and all(isinstance(item, str) and item for item in value)
            and (value or not required)
        ):
            return tuple(value)
        self.add(
            rule_id,
            f"{where}.{key} must be a non-empty list of strings",
            f'set {key} = ["..."]',
        )
        return ()

    def enum(
        self, rule_id: str | None, enum_type: type[_EnumT], value: object, where: str
    ) -> _EnumT | None:
        try:
            return enum_type(value)
        except ValueError:
            allowed = [member.value for member in enum_type]
            self.add(rule_id, f"{where} is {value!r}", f"use one of {allowed}")
            return None

    def day(self, rule_id: str | None, value: object, where: str) -> date | None:
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            try:
                return date.fromisoformat(value)
            except ValueError:
                pass
        self.add(rule_id, f"{where} must be a date", "write it as YYYY-MM-DD")
        return None


def _ignored(c: _Collector, raw: object, key: str, field: str) -> tuple[Ignored, ...]:
    if raw is None:
        return ()
    items = []
    for entry in raw if isinstance(raw, list) else [raw]:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get(field), str)
            and isinstance(entry.get("reason"), str)
            and entry["reason"].strip()
        ):
            items.append(Ignored(entry[field], entry["reason"]))
        else:
            c.add(
                None,
                f"discovery.{key} entries need '{field}' and a non-empty 'reason'",
                f'write {{ {field} = "...", reason = "..." }}',
            )
    return tuple(items)


def _repository(c: _Collector, raw: object) -> Repository:
    """Read ``[repository]``, which every registry needs; report what is missing."""
    if raw is None:
        c.add(
            None,
            "the registry has no [repository] table",
            "add [repository] with rule_prefix, pr_workflow, script_directories, "
            "test_directories, packages and file_exception_directories",
        )
        return Repository()
    if not isinstance(raw, dict):
        c.add(None, "repository must be a table", "write [repository]")
        return Repository()
    c.unknown_keys(None, raw, _REPOSITORY_KEYS, "repository")
    where = "repository"
    prefix = c.string(None, raw, "rule_prefix", where)
    if prefix and not _RULE_PREFIX.fullmatch(prefix):
        c.add(
            None,
            f"repository.rule_prefix is {prefix!r}, not one lowercase word",
            "use the word every rule id starts with, such as 'emitter'",
        )
    return Repository(
        rule_prefix=prefix,
        pr_workflow=c.string(None, raw, "pr_workflow", where),
        script_directories=c.string_list(None, raw, "script_directories", where),
        test_directories=c.string_list(None, raw, "test_directories", where),
        packages=c.string_list(None, raw, "packages", where),
        file_exception_directories=c.string_list(
            None, raw, "file_exception_directories", where
        ),
        generated_docs=_generated_docs(c, raw),
    )


def _generated_docs(c: _Collector, raw: dict[str, Any]) -> bool:
    """Read ``generated_docs``, which is optional and true by default."""
    value = raw.get("generated_docs", True)
    if isinstance(value, bool):
        return value
    c.add(
        None,
        "repository.generated_docs must be true or false",
        "set generated_docs = false, or remove it to have rules.md and the "
        "AGENTS.md block generated",
    )
    return True


def _discovery(c: _Collector, raw: object, repository: Repository) -> Discovery:
    """Read ``[discovery]``; its workflows default to the pull-request workflow."""
    default = Discovery(
        workflows=(repository.pr_workflow,) if repository.pr_workflow else ()
    )
    if raw is None:
        return default
    if not isinstance(raw, dict):
        c.add(None, "discovery must be a table", "write [discovery]")
        return default
    c.unknown_keys(None, raw, _DISCOVERY_KEYS, "discovery")
    workflows = c.string_list(None, raw, "workflows", "discovery", required=False)
    return Discovery(
        workflows=workflows or default.workflows,
        guard_test_globs=c.string_list(
            None, raw, "guard_test_globs", "discovery", required=False
        ),
        extra_guard_tests=c.string_list(
            None, raw, "extra_guard_tests", "discovery", required=False
        ),
        ignore_jobs=_ignored(c, raw.get("ignore_jobs"), "ignore_jobs", "job"),
        ignore_tests=_ignored(c, raw.get("ignore_tests"), "ignore_tests", "node"),
    )


def _agents(c: _Collector, raw: object) -> Agents | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        c.add(None, "agents must be a table", "write [agents]")
        return None
    c.unknown_keys(None, raw, _AGENTS_KEYS, "agents")
    max_lines = raw.get("max_adapter_lines", 20)
    if not isinstance(max_lines, int) or max_lines < 1:
        c.add(None, "agents.max_adapter_lines must be a positive integer", "fix it")
        max_lines = 20
    return Agents(
        instructions=c.string(None, raw, "instructions", "agents"),
        adapters=c.string_list(None, raw, "adapters", "agents"),
        max_adapter_lines=max_lines,
    )


def _workflow_globs(c: _Collector, raw: dict[str, Any]) -> tuple[str, ...]:
    """Read ``[ci_scripts].workflows``: one glob, or a list of them."""
    value = raw.get("workflows")
    if isinstance(value, str) and value.strip():
        return (value,)
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, str) and item.strip() for item in value)
    ):
        return tuple(value)
    c.add(
        None,
        "ci_scripts.workflows must be a glob or a non-empty list of globs",
        'set workflows = [".github/workflows/*.yml", ".github/workflows/*.yaml"]',
    )
    return ()


def _ci_scripts(c: _Collector, raw: object, repository: Repository) -> CiScripts | None:
    """Read ``[ci_scripts]``; its script directories are ``[repository]``'s."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        c.add(None, "ci_scripts must be a table", "write [ci_scripts]")
        return None
    c.unknown_keys(None, raw, _CI_SCRIPTS_KEYS, "ci_scripts")
    where = "ci_scripts"
    return CiScripts(
        workflows=_workflow_globs(c, raw),
        script_directories=repository.script_directories,
        test_globs=c.string_list(None, raw, "test_globs", where),
        multiline_baseline=c.string(None, raw, "multiline_baseline", where),
        untested_baseline=c.string(None, raw, "untested_baseline", where),
        shellcheck_baseline=c.string(None, raw, "shellcheck_baseline", where),
    )


def _enforcer(
    c: _Collector, rule_id: str | None, raw: dict[str, Any], label: str
) -> Enforcer:
    """Read ``[rule.enforcer]``; a missing table or unknown kind enforces nothing."""
    enforcer_raw = raw.get("enforcer")
    if not isinstance(enforcer_raw, dict):
        c.add(rule_id, f"{label}.enforcer must be a table", "add [rule.enforcer]")
        return Enforcer(Kind.NONE)
    kind = c.enum(rule_id, Kind, enforcer_raw.get("kind"), f"{label}.enforcer.kind")
    fields = {k: v for k, v in enforcer_raw.items() if k != "kind"}
    return Enforcer(kind or Kind.NONE, fields)


def _ci_refs(
    c: _Collector, rule_id: str | None, raw: dict[str, Any], label: str
) -> tuple[CiRef, ...]:
    """Read the ``[[rule.ci]]`` or ``[[include.ci]]`` entries that are tables."""
    ci_refs = []
    ci_raw = raw.get("ci", [])
    for entry in ci_raw if isinstance(ci_raw, list) else [ci_raw]:
        if not isinstance(entry, dict):
            table = "include.ci" if label.startswith("include ") else "rule.ci"
            c.add(rule_id, f"{label}.ci entries must be tables", f"write [[{table}]]")
            continue
        c.unknown_keys(rule_id, entry, {"workflow", "job", "invocation"}, f"{label}.ci")
        ci_refs.append(
            CiRef(
                c.string(rule_id, entry, "workflow", f"{label}.ci"),
                c.string(rule_id, entry, "job", f"{label}.ci"),
                c.string(rule_id, entry, "invocation", f"{label}.ci"),
            )
        )
    return tuple(ci_refs)


def _proof(
    c: _Collector, rule_id: str | None, raw: dict[str, Any], label: str
) -> Proof | None:
    """Read ``[rule.proof]``, which is optional but must be a table when present."""
    if "proof" not in raw:
        return None
    if isinstance(raw["proof"], dict):
        return Proof(dict(raw["proof"]))
    c.add(rule_id, f"{label}.proof must be a table", "write [rule.proof]")
    return None


def _baseline(
    c: _Collector, rule_id: str | None, raw: dict[str, Any], label: str
) -> Baseline | None:
    """Read ``[rule.baseline]``, which needs a file and an integer count."""
    if "baseline" not in raw:
        return None
    braw = raw["baseline"]
    if isinstance(braw, dict) and isinstance(braw.get("count"), int):
        c.unknown_keys(rule_id, braw, {"file", "count"}, f"{label}.baseline")
        return Baseline(
            c.string(rule_id, braw, "file", f"{label}.baseline"), braw["count"]
        )
    c.add(
        rule_id,
        f"{label}.baseline needs 'file' and an integer 'count'",
        "write [rule.baseline] with file and count",
    )
    return None


def _optional_text(entry: dict[str, Any], key: str) -> str:
    value = entry.get(key, "")
    return value if isinstance(value, str) else ""


def _exceptions(
    c: _Collector, rule_id: str | None, raw: dict[str, Any], label: str
) -> tuple[RuleException, ...]:
    """Read the ``[[rule.exception]]`` entries; one without a date never expires."""
    exceptions = []
    exc_raw = raw.get("exception", [])
    for entry in exc_raw if isinstance(exc_raw, list) else [exc_raw]:
        if not isinstance(entry, dict):
            c.add(
                rule_id,
                f"{label}.exception entries must be tables",
                "write [[rule.exception]]",
            )
            continue
        c.unknown_keys(
            rule_id,
            entry,
            {"path", "reason", "expires", "match", "category", "removal", "issue"},
            f"{label}.exception",
        )
        expires = (
            c.day(rule_id, entry["expires"], f"{label}.exception.expires")
            if "expires" in entry
            else None
        )
        issue = entry.get("issue")
        if issue is not None and _issue_number(issue) is None:
            c.add(
                rule_id,
                f"{label}.exception.issue must be a positive issue number",
                "write issue = <number>",
            )
            issue = None
        exceptions.append(
            RuleException(
                c.string(rule_id, entry, "path", f"{label}.exception"),
                c.string(rule_id, entry, "reason", f"{label}.exception"),
                expires or date.max,
                match=_optional_text(entry, "match"),
                category=_optional_text(entry, "category"),
                removal=_optional_text(entry, "removal"),
                issue=issue,
            )
        )
    return tuple(exceptions)


def _issue_number(value: object) -> int | None:
    """Return ``value`` if it is a positive issue number, otherwise None.

    TOML's ``true`` reads as a Python ``bool``, which is an ``int``; it is no
    issue number.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _downgrade(
    c: _Collector, rule_id: str | None, raw: dict[str, Any], label: str
) -> Downgrade | None:
    """Read ``[rule.downgrade]``, which is optional.

    It needs a reason and the number of the issue that tracks restoring the
    rule. A section without both is reported and read as absent, so it never
    allows a weaker rule. Its optional ``max_count`` must be a whole number of
    at least 0; any other value is reported and read as absent, so it never
    allows a rise.
    """
    if "downgrade" not in raw:
        return None
    downgrade_raw = raw["downgrade"]
    where = f"{label}.downgrade"
    if not isinstance(downgrade_raw, dict):
        c.add(
            rule_id,
            f"{where} must be a table",
            'write [rule.downgrade] with reason = "..." and issue = <number>',
        )
        return None
    c.unknown_keys(rule_id, downgrade_raw, _DOWNGRADE_KEYS, where)
    reason = c.string(rule_id, downgrade_raw, "reason", where)
    issue = _issue_number(downgrade_raw.get("issue"))
    if issue is None:
        c.add(
            rule_id,
            f"{where}.issue must be a positive issue number",
            DOWNGRADE_ISSUE_FIX,
        )
    max_count = _read_max_count(c, rule_id, downgrade_raw, where)
    if not reason or issue is None:
        return None
    return Downgrade(reason, issue, max_count)


def _read_max_count(
    c: _Collector, rule_id: str | None, downgrade_raw: dict[str, Any], where: str
) -> int | None:
    """Read ``max_count``, which is optional, from a ``[rule.downgrade]`` table.

    TOML's ``true`` reads as a Python ``bool``, which is an ``int``; it is no
    count.
    """
    if "max_count" not in downgrade_raw:
        return None
    value = downgrade_raw["max_count"]
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    c.add(
        rule_id,
        f"{where}.max_count must be a whole number of at least 0",
        DOWNGRADE_MAX_COUNT_FIX,
    )
    return None


def _autofix(
    c: _Collector, rule_id: str | None, raw: dict[str, Any], label: str
) -> bool:
    """Read ``autofix``, which must be a boolean; anything else counts as false."""
    autofix = raw.get("autofix")
    if isinstance(autofix, bool):
        return autofix
    c.add(rule_id, f"{label}.autofix must be true or false", "set autofix")
    return False


def _rule(c: _Collector, raw: object, index: int) -> Rule | None:
    if not isinstance(raw, dict):
        c.add(None, f"rule #{index + 1} must be a table", "write [[rule]]")
        return None
    rule_id = raw.get("id") if isinstance(raw.get("id"), str) else None
    label = rule_id or f"rule #{index + 1}"
    c.unknown_keys(rule_id, raw, _RULE_KEYS, label)

    enforcer = _enforcer(c, rule_id, raw, label)
    ci_refs = _ci_refs(c, rule_id, raw, label)
    proof = _proof(c, rule_id, raw, label)
    baseline = _baseline(c, rule_id, raw, label)
    exceptions = _exceptions(c, rule_id, raw, label)
    downgrade = _downgrade(c, rule_id, raw, label)
    autofix = _autofix(c, rule_id, raw, label)
    review_by = None
    if "review_by" in raw:
        review_by = c.day(rule_id, raw["review_by"], f"{label}.review_by")

    tier = c.enum(rule_id, Tier, raw.get("tier"), f"{label}.tier")
    status = c.enum(rule_id, Status, raw.get("status"), f"{label}.status")
    if tier is None or status is None:
        return None

    return Rule(
        id=c.string(rule_id, raw, "id", label),
        category=c.string(rule_id, raw, "category", label),
        statement=c.string(rule_id, raw, "statement", label),
        rationale=c.string(rule_id, raw, "rationale", label),
        scope=c.string_list(rule_id, raw, "scope", label),
        tier=tier,
        status=status,
        autofix=autofix,
        enforcer=enforcer,
        ci=ci_refs,
        review_by=review_by,
        proof=proof,
        baseline=baseline,
        exceptions=exceptions,
        downgrade=downgrade,
    )


def _includes(c: _Collector, raw: object) -> tuple[Include, ...]:
    """Read the ``[[include]]`` tables; a lone ``[include]`` stands for one."""
    includes = []
    for number, entry in enumerate(raw if isinstance(raw, list) else [raw], 1):
        label = f"include #{number}"
        if not isinstance(entry, dict):
            c.add(None, f"{label} must be a table", "write [[include]]")
            continue
        c.unknown_keys(None, entry, _INCLUDE_KEYS, label)
        includes.append(
            Include(
                package=c.string(None, entry, "package", label),
                check=c.string(None, entry, "check", label),
                rules=c.string_list(None, entry, "rules", label),
                ci=_ci_refs(c, None, entry, label),
                exceptions=_include_exceptions(c, entry, label),
            )
        )
    return tuple(includes)


def _include_exceptions(
    c: _Collector, raw: dict[str, Any], label: str
) -> tuple[IncludeException, ...]:
    """Read the ``[[include.exception]]`` rows of one include."""
    exceptions = []
    where = f"{label}.exception"
    entries = raw.get("exception", [])
    for entry in entries if isinstance(entries, list) else [entries]:
        if not isinstance(entry, dict):
            c.add(None, f"{where} must be a table", "write [[include.exception]]")
            continue
        c.unknown_keys(None, entry, _INCLUDE_EXCEPTION_KEYS, where)
        required = {
            key: c.string(None, entry, key, where)
            for key in ("rule", "path", "finding", "reason")
        }
        optional = {
            key: c.string(None, entry, key, where)
            for key in ("function", "until")
            if key in entry
        }
        exceptions.append(IncludeException(**required, **optional))
    return tuple(exceptions)


def _issue_repository(c: _Collector, raw: dict[str, Any]) -> str:
    """Read ``issue_repository``, which is optional but must be owner/name."""
    value = raw.get("issue_repository")
    if value is None:
        return ""
    if isinstance(value, str) and _REPOSITORY.fullmatch(value):
        return value
    c.add(
        None,
        "registry.issue_repository must be <owner>/<name>, the GitHub repository "
        "that tracks issues",
        'set issue_repository = "<owner>/<name>"',
    )
    return ""


def parse(raw: dict[str, Any]) -> tuple[Registry | None, list[Violation]]:
    """Turn raw TOML data into a ``Registry``, collecting every schema problem."""
    c = _Collector()
    c.unknown_keys(None, raw, _TOP_KEYS, "registry")

    schema_version = raw.get("schema_version")
    if schema_version != 1:
        c.add(None, f"schema_version is {schema_version!r}", "set schema_version = 1")

    categories = []
    for entry in raw.get("category", []):
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            c.unknown_keys(None, entry, {"id", "title"}, f"category {entry['id']}")
            categories.append(
                Category(entry["id"], c.string(None, entry, "title", "category"))
            )
        else:
            c.add(
                None,
                "each [[category]] needs an id and title",
                "fix the category table",
            )

    rules = [_rule(c, entry, i) for i, entry in enumerate(raw.get("rule", []))]
    repository = _repository(c, raw.get("repository"))

    registry = Registry(
        schema_version=1,
        repo=c.string(None, raw, "repo", "registry"),
        categories=tuple(categories),
        discovery=_discovery(c, raw.get("discovery"), repository),
        rules=tuple(rule for rule in rules if rule is not None),
        agents=_agents(c, raw.get("agents")),
        ci_scripts=_ci_scripts(c, raw.get("ci_scripts"), repository),
        issue_repository=_issue_repository(c, raw),
        repository=repository,
        includes=_includes(c, raw.get("include", [])),
    )
    return registry, c.violations


def load_text(text: str) -> tuple[Registry | None, list[Violation]]:
    """Parse registry TOML text, or return None and one violation if it is not TOML."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        return None, [
            Violation(
                None,
                "schema",
                f"registry is not valid TOML ({error})",
                "fix the TOML syntax",
            )
        ]
    return parse(raw)


def find_root(start: Path) -> Path | None:
    """Return the closest folder that holds a registry: ``start`` or one above it."""
    for folder in (start, *start.parents):
        if (folder / REGISTRY_PATH).is_file():
            return folder
    return None


def load_registry(root: Path) -> tuple[Registry | None, list[Violation]]:
    """Load the registry under ``root``, or return None and a violation if missing."""
    path = root / REGISTRY_PATH
    if not path.exists():
        return None, [
            Violation(
                None, "schema", f"{REGISTRY_PATH} is missing", f"create {REGISTRY_PATH}"
            )
        ]
    return load_text(path.read_text(encoding="utf-8"))
