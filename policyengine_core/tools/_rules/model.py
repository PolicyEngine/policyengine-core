"""Data model for the rules registry."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from datetime import date


class Tier(StrEnum):
    """How mechanically a rule can be checked; judgment-tier rules never block."""

    MECHANICAL = "mechanical"
    METRIC = "metric"
    JUDGMENT = "judgment"


class Status(StrEnum):
    """How a rule is enforced today; only enforced and ratcheted rules can block."""

    ENFORCED = "enforced"
    RATCHETED = "ratcheted"
    ADVISORY = "advisory"
    DOC_ONLY = "doc-only"


class Kind(StrEnum):
    """The checker behind a rule; it decides which ``[rule.enforcer]`` fields apply."""

    PYTEST = "pytest"
    QUALITY_GUARD = "quality-guard"
    RUFF = "ruff"
    MYPY = "mypy"
    PYRIGHT = "pyright"
    IMPORT_LINTER = "import-linter"
    WORKFLOW_JOB = "workflow-job"
    DOCS_GUARD = "docs-guard"
    LLM_REVIEW = "llm-review"
    NONE = "none"


def _describe_pytest(fields: Mapping[str, Any]) -> str:
    """Name the test files behind a pytest enforcer, under its project if any."""
    prefix = f"{fields['project'].rstrip('/')}/" if "project" in fields else ""
    files = sorted({node.split("::", 1)[0] for node in fields.get("nodes", [])})
    return "pytest " + ", ".join(f"`{prefix}{path}`" for path in files)


def _describe_ruff(fields: Mapping[str, Any]) -> str:
    """Describe a ruff enforcer by its mode: format, a per-file ignore or a check."""
    codes = ", ".join(fields.get("codes", []))
    mode = fields.get("mode", "")
    if mode == "format":
        return "ruff format"
    if mode == "per-file-ignore":
        return f"ruff per-file ignore of {codes} for `{fields.get('pattern', '')}`"
    return f"ruff check ({codes})"


# How each kind of enforcer describes itself; a kind not listed enforces nothing.
_ENFORCER_DESCRIPTIONS: dict[Kind, Callable[[Mapping[str, Any]], str]] = {
    Kind.PYTEST: _describe_pytest,
    Kind.QUALITY_GUARD: lambda fields: f"quality guard `{fields.get('name', '')}`",
    Kind.RUFF: _describe_ruff,
    Kind.MYPY: lambda _fields: "mypy",
    Kind.WORKFLOW_JOB: lambda _fields: "CI job",
    Kind.PYRIGHT: lambda fields: (
        f"{Kind.PYRIGHT.value} in "
        + ", ".join(f"`{project}`" for project in fields.get("projects", []))
    ),
    Kind.IMPORT_LINTER: (
        lambda fields: f"{Kind.IMPORT_LINTER.value} `{fields.get('config', '')}`"
    ),
    Kind.DOCS_GUARD: lambda fields: f"docs guard on `{fields.get('doc', '')}`",
    Kind.LLM_REVIEW: lambda fields: f"LLM review with `{fields.get('prompt', '')}`",
}


def normalized_package(package: str) -> str:
    """Return a package directory in one spelling, so ./libs/x and libs/x match."""
    return os.path.normpath(package).replace(os.sep, "/")


@dataclass(frozen=True)
class Violation:
    """One guard failure. ``fix`` always tells the reader what to do next.

    ``example``, when set, is text the fix refers to, such as a registry row to
    copy. It is printed on lines of its own, after the fix.
    """

    rule_id: str | None
    check: str
    message: str
    fix: str
    example: str = ""

    def __str__(self) -> str:
        """Format as ``[rule] check: message. Fix: fix.``; rule defaults to registry."""
        subject = self.rule_id or "registry"
        text = f"[{subject}] {self.check}: {self.message}. Fix: {self.fix}."
        return f"{text}\n{self.example}" if self.example else text


@dataclass(frozen=True)
class Category:
    """A ``[[category]]`` grouping rules, in declared order, in the rendered views."""

    id: str
    title: str


@dataclass(frozen=True)
class Ignored:
    """A discovered item deliberately left out of the registry."""

    target: str
    reason: str


@dataclass(frozen=True)
class Repository:
    """The ``[repository]`` table: where this repository keeps what checks read.

    ``rule_prefix`` starts every rule id. ``pr_workflow`` is the workflow that
    runs on every pull request. ``script_directories`` hold the scripts that
    workflows call, ``packages`` are globs of the package directories (``.`` is
    the repository root), ``test_directories`` are the directory names that
    hold tests and their support code, and ``file_exception_directories`` are
    the directory names under which a ruff per-file ignore may switch rules off.
    ``generated_docs`` is whether the repository keeps the rendered views,
    ``docs/generated/rules.md`` and the block in ``AGENTS.md``.
    """

    rule_prefix: str = ""
    pr_workflow: str = ""
    script_directories: tuple[str, ...] = ()
    test_directories: tuple[str, ...] = ()
    packages: tuple[str, ...] = ()
    file_exception_directories: tuple[str, ...] = ()
    generated_docs: bool = True

    def rule_id(self, name: str) -> str:
        """Return the id of this repository's rule ``name``, such as ``ci.x``."""
        return f"{self.rule_prefix}.{name}"


@dataclass(frozen=True)
class Discovery:
    """Where the guard looks for unregistered checks, and which ones it may skip.

    ``workflows`` defaults to the repository's pull-request workflow.
    """

    workflows: tuple[str, ...] = ()
    guard_test_globs: tuple[str, ...] = ()
    extra_guard_tests: tuple[str, ...] = ()
    ignore_jobs: tuple[Ignored, ...] = ()
    ignore_tests: tuple[Ignored, ...] = ()


@dataclass(frozen=True)
class Agents:
    """Agent instruction files: one source, plus thin per-tool adapters."""

    instructions: str
    adapters: tuple[str, ...]
    max_adapter_lines: int = 20


@dataclass(frozen=True)
class CiScripts:
    """Which workflows to read, where scripts' tests are, and the baselines.

    ``workflows`` holds one or more globs. ``script_directories`` is the
    ``[repository]`` table's: the directories whose shell scripts are checked.
    """

    workflows: tuple[str, ...]
    test_globs: tuple[str, ...]
    multiline_baseline: str
    untested_baseline: str
    shellcheck_baseline: str
    script_directories: tuple[str, ...] = ()


@dataclass(frozen=True)
class Enforcer:
    """What checks a rule: its ``kind`` plus the raw ``[rule.enforcer]`` fields."""

    kind: Kind
    fields: Mapping[str, Any] = field(default_factory=dict)

    def get(
        self,
        key: str,
        default: object = None,
    ) -> Any:  # noqa: ANN401  # a raw TOML value that callers read by its shape
        """Return a raw enforcer field, or ``default`` when the registry omits it."""
        return self.fields.get(key, default)

    @property
    def description(self) -> str:
        """Short human-readable description of what enforces the rule."""
        describe = _ENFORCER_DESCRIPTIONS.get(self.kind)
        return "nothing" if describe is None else describe(self.fields)

    @property
    def expects_proof(self) -> bool:
        """Custom checkers need proof; third-party tools and CI jobs are the check."""
        return self.kind in (
            Kind.PYTEST,
            Kind.QUALITY_GUARD,
            Kind.DOCS_GUARD,
            Kind.IMPORT_LINTER,
            Kind.LLM_REVIEW,
        )


@dataclass(frozen=True)
class CiRef:
    """A ``[[rule.ci]]`` reference: a workflow job whose run text has ``invocation``."""

    workflow: str
    job: str
    invocation: str


@dataclass(frozen=True)
class Proof:
    """The raw ``[rule.proof]`` fields; which keys are required depends on the tier."""

    fields: Mapping[str, Any]


@dataclass(frozen=True)
class Baseline:
    """A ratcheted rule's file of tolerated violations and the number it lists.

    The count must match the file and may not grow relative to the base branch,
    except up to a ``max_count`` the base branch's ``[rule.downgrade]`` records.
    """

    file: str
    count: int


@dataclass(frozen=True)
class RuleException:
    """A carve-out of ``path`` from a rule; the guard fails once expired.

    ``match`` narrows the carve-out to one site in the file (a substring of the
    command or call), ``category`` names a class of allowed site (for example
    ``pinned-tool``), ``removal`` says when the exception can go, and ``issue``
    is the tracking issue for a dated exception. Guards that need these fields
    check them; the registry loader only reads them.
    """

    path: str
    reason: str
    expires: date
    match: str = ""
    category: str = ""
    removal: str = ""
    issue: int | None = None


@dataclass(frozen=True)
class Downgrade:
    """A ``[rule.downgrade]``: why a person weakened the rule, and its tracking issue.

    ``issue`` is the number of the open issue, in ``Registry.issue_repository``,
    that tracks restoring the rule. ``max_count``, when a person records it,
    is the highest count a pull request may raise the rule's baseline count
    to; the rules guard reads it from the base branch's registry.
    """

    reason: str
    issue: int
    max_count: int | None = None


@dataclass(frozen=True)
class Rule:
    """One ``[[rule]]`` registry entry; rules-registry.md explains each field."""

    id: str
    category: str
    statement: str
    rationale: str
    scope: tuple[str, ...]
    tier: Tier
    status: Status
    autofix: bool
    enforcer: Enforcer
    ci: tuple[CiRef, ...] = ()
    review_by: date | None = None
    proof: Proof | None = None
    baseline: Baseline | None = None
    exceptions: tuple[RuleException, ...] = ()
    downgrade: Downgrade | None = None

    @property
    def blocking(self) -> bool:
        """Derived, never declared: whether a violation can fail a merge."""
        return (
            self.status in (Status.ENFORCED, Status.RATCHETED)
            and self.tier is not Tier.JUDGMENT
        )


@dataclass(frozen=True)
class IncludeException:
    """An ``[[include.exception]]``: a finding of an included rule that may stay.

    It covers one expression, ``finding``, as the check prints it, in one
    ``function`` of the file, or anywhere in the file when ``function`` is
    empty. ``until`` says in words what ends the exception, with its issue.
    """

    rule: str
    path: str
    finding: str
    reason: str
    function: str = ""
    until: str = ""


@dataclass(frozen=True)
class Include:
    """An ``[[include]]``: rules core declares that this repository follows.

    ``check`` is the id of one of core's shared checks, which reads ``package``,
    a folder of this repository, and ``rules`` are the ids of that check's
    rules that apply. ``ci`` names each job that runs the check.
    """

    package: str
    check: str
    rules: tuple[str, ...]
    ci: tuple[CiRef, ...] = ()
    exceptions: tuple[IncludeException, ...] = ()


@dataclass(frozen=True)
class Registry:
    """The parsed contents of rules/registry.toml."""

    schema_version: int
    repo: str
    categories: tuple[Category, ...]
    discovery: Discovery
    rules: tuple[Rule, ...]
    agents: Agents | None = None
    ci_scripts: CiScripts | None = None
    # The GitHub repository, as owner/name, whose issues downgrades name.
    issue_repository: str = ""
    repository: Repository = field(default_factory=Repository)
    includes: tuple[Include, ...] = ()

    def rule(self, rule_id: str) -> Rule | None:
        """Return the rule with ``rule_id``, or None if the registry has none."""
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None
