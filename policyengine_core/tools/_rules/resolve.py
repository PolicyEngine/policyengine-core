"""Check that each rule's enforcer and CI wiring really exist.

Everything here reads files statically (``ast``, ``tomllib`` and the workflow
subset reader) so it needs no project dependencies and never imports project
code.
"""

from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from functools import cache
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from policyengine_core.tools._rules.file_exceptions import (
    linted_files,
    matching_files,
    out_of_scope_files,
)
from policyengine_core.tools._rules.model import (
    CiRef,
    Kind,
    Repository,
    Rule,
    Violation,
    normalized_package,
)
from policyengine_core.tools._rules.workflows import (
    JobBlock,
    local_action,
    parse_action,
    parse_jobs,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from policyengine_core.tools._rules.model import Registry

DEFAULT_RUNNER = "scripts/run_quality_guards.py"
RUFF_DEFAULT_SELECT = ("E4", "E7", "E9", "F")
PROOF_CI_FIELDS = ("workflow", "job", "invocation")
ACTION_FILES = ("action.yml", "action.yaml")
YAML_FIX = "keep workflows and actions within the supported YAML subset"
# How many offending files a file-level exception violation names.
SHOWN_OUT_OF_SCOPE_FILES = 3


# --- shared readers -------------------------------------------------------


@cache
def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def clear_caches() -> None:
    """Forget cached file reads and parses, so the next check sees the files afresh."""
    _read.cache_clear()
    workflow_jobs.cache_clear()
    test_names.cache_clear()
    linted_files.cache_clear()


@cache
def workflow_jobs(
    root: Path, workflow: str
) -> tuple[dict[str, JobBlock], tuple[str, ...]]:
    """Return a workflow's jobs by id and its parse problems; cached per path.

    ``workflow`` is the file's path from ``root``. A job's commands, step names
    and actions include those of each of the repository's own actions it runs.
    """
    text = _read(root / workflow)
    if text is None:
        return {}, (f"{workflow} is missing",)
    jobs, problems = parse_jobs(text)
    return {
        job_id: _with_local_actions(root, job) for job_id, job in jobs.items()
    }, tuple(problems)


def _with_local_actions(root: Path, job: JobBlock) -> JobBlock:
    """Return ``job`` with the steps of the repository's own actions it runs.

    An action that another one runs counts too, and each is read once.
    """
    run_text, names, uses = [job.run_text], [*job.step_names], [*job.step_uses]
    problems: list[tuple[str, str]] = []
    read: set[str] = set()
    to_read = [*job.step_uses]
    while to_read:
        folder = local_action(to_read.pop(0))
        if folder is None or folder in read:
            continue
        read.add(folder)
        file = next(
            (name for name in ACTION_FILES if (root / folder / name).is_file()), None
        )
        if file is None and (root / folder / "Dockerfile").is_file():
            # GitHub runs a folder that holds only a Dockerfile: it has no steps.
            continue
        if file is None:
            problems.append(
                (
                    f"uses ./{folder}, which holds no {' or '.join(ACTION_FILES)}",
                    "add the action file, or correct the step's uses",
                )
            )
            continue
        steps, found = parse_action(_read(root / folder / file) or "")
        problems += [
            (f"uses {folder}/{file}, which can't be read: {problem}", YAML_FIX)
            for problem in found
        ]
        run_text.append(steps.run_text)
        names += steps.step_names
        uses += steps.step_uses
        to_read += steps.step_uses
    return replace(
        job,
        run_text="\n".join(run_text),
        step_names=tuple(names),
        step_uses=tuple(uses),
        action_problems=tuple(problems),
    )


@cache
def test_names(path: Path) -> frozenset[str] | None:
    """Pytest-collectable names in a file: ``func`` and ``Class::method``.

    Pytest collects a class named ``Test...``, and a unittest class whatever
    its name. A file that is missing or isn't valid Python gives None.
    """
    text = _read(path) if path.suffix == ".py" else None
    if text is None:
        return None
    try:
        tree = ast.parse(text.removeprefix("\ufeff"))
    except (SyntaxError, ValueError):
        return None
    return frozenset(_tests_in(tree.body))


def _tests_in(statements: list[ast.stmt], prefix: str = "") -> Iterator[str]:
    """Yield the test functions and methods that ``statements`` define.

    Those in an ``if``, ``try`` or ``with`` block and in a nested class count
    too. A test that a class inherits isn't seen as that class's.
    """
    for node in statements:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                yield prefix + node.name
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("Test") or _is_unittest_class(node):
                yield from _tests_in(node.body, f"{prefix}{node.name}::")
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            for field in ("body", "orelse", "finalbody"):
                yield from _tests_in(getattr(node, field, []), prefix)
            for handler in getattr(node, "handlers", []):
                yield from _tests_in(handler.body, prefix)


def _is_unittest_class(node: ast.ClassDef) -> bool:
    """Whether a class names a unittest test case as a base, such as ``TestCase``."""
    names = [
        base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", "")
        for base in node.bases
    ]
    return any(name.endswith("TestCase") for name in names)


def split_node(node: str) -> tuple[str, str]:
    """``path::name[param]`` -> (``path``, ``name``); a whole file has no name."""
    path, _, name = node.partition("::")
    return path, re.sub(r"\[.*\]$", "", name)


def node_tests(root: Path, node: str) -> set[str]:
    """Return the tests a node stands for: itself, or every test of a whole file."""
    path, name = split_node(node)
    if "::" in node:
        return {f"{path}::{name}"} if name else set()
    return {f"{path}::{test}" for test in test_names(root / path) or ()}


def root_relative_nodes(rule: Rule) -> list[str]:
    """Pytest nodes of a rule, prefixed with the project directory if any."""
    project = rule.enforcer.get("project")
    nodes = rule.enforcer.get("nodes", [])
    prefix = f"{project.rstrip('/')}/" if project else ""
    return [f"{prefix}{node}" for node in nodes]


def node_exists(root: Path, node: str) -> str | None:
    """Return a problem description, or None if the node resolves.

    A node without ``::`` names a whole file, which must hold a test.
    """
    path, name = split_node(node)
    if "::" in node and not name:
        return f"'{node}' names no test after '::'"
    if not path.endswith(".py"):
        return f"{path} is not a Python file"
    names = test_names(root / path)
    if names is None:
        is_file = (root / path).is_file()
        problem = f"{path} is not valid Python"
        return problem if is_file else f"test file {path} does not exist"
    if not name:
        return None if names else f"{path} has no test"
    if name not in names:
        return f"{path} has no test '{name}'"
    return None


def guard_names(root: Path, runner: str = DEFAULT_RUNNER) -> list[str] | None:
    """Return the string names in the runner's ``GUARDS`` tuple.

    Return None if the runner is missing, and an empty list if it has no ``GUARDS``.
    """
    text = _read(root / runner)
    if text is None:
        return None
    for node in ast.parse(text).body:
        target, value = None, None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if (
            isinstance(target, ast.Name)
            and target.id == "GUARDS"
            and isinstance(value, ast.Tuple)
        ):
            return [
                element.elts[0].value
                for element in value.elts
                if (
                    isinstance(element, ast.Tuple)
                    and element.elts
                    and isinstance(element.elts[0], ast.Constant)
                    and isinstance(element.elts[0].value, str)
                )
            ]
    return []


def package_directories(root: Path, patterns: Iterable[str]) -> list[str]:
    """Return the package directories the glob ``patterns`` match, sorted.

    A package directory holds a pyproject.toml; ``.`` names the repository root.
    """
    found = set()
    for pattern in patterns:
        if normalized_package(pattern) == ".":
            if (root / "pyproject.toml").is_file():
                found.add(".")
            continue
        found.update(
            path.parent.relative_to(root).as_posix()
            for path in root.glob(f"{pattern.rstrip('/')}/pyproject.toml")
        )
    return sorted(found)


def _toml(path: Path) -> dict[str, Any]:
    text = _read(path)
    return tomllib.loads(text) if text else {}


def ruff_lint_config(root: Path) -> dict[str, Any]:
    """Return ruff.toml's ``lint`` table, else ``[tool.ruff.lint]`` in pyproject."""
    ruff_toml = _toml(root / "ruff.toml")
    if ruff_toml:
        return ruff_toml.get("lint", {})
    return (
        _toml(root / "pyproject.toml").get("tool", {}).get("ruff", {}).get("lint", {})
    )


def ruff_selected(root: Path) -> tuple[str, ...]:
    """Return ruff's ``select`` (its default when unset) plus ``extend-select``."""
    lint = ruff_lint_config(root)
    selected = tuple(lint.get("select", RUFF_DEFAULT_SELECT))
    return selected + tuple(lint.get("extend-select", ()))


def mypy_files(root: Path) -> list[str]:
    """Return ``[tool.mypy].files`` as a list, even when it is a single string."""
    files = (
        _toml(root / "pyproject.toml").get("tool", {}).get("mypy", {}).get("files", [])
    )
    return [files] if isinstance(files, str) else list(files)


def make_target_paths(root: Path, target: str) -> list[str] | None:
    """Pytest path arguments in a Makefile target's recipe."""
    text = _read(root / "Makefile")
    if text is None:
        return None
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if re.match(rf"^{re.escape(target)}\s*:", line):
            recipe = []
            for body in lines[index + 1 :]:
                if not body.startswith("\t"):
                    break
                recipe.append(body)
            paths = []
            for body in recipe:
                if "pytest" not in body:
                    continue
                tokens = body.split("pytest", 1)[1].split()
                paths += [
                    t
                    for t in tokens
                    if not t.startswith("-") and ("/" in t or t.endswith(".py"))
                ]
            return paths
    return None


# --- per-kind resolvers ---------------------------------------------------


def _v(rule: Rule, message: str, fix: str) -> Violation:
    return Violation(rule.id, "enforcer", message, fix)


def _resolve_pytest(rule: Rule, root: Path, _repository: Repository) -> list[Violation]:
    violations = []
    project = rule.enforcer.get("project")
    if project and not (root / project).is_dir():
        violations.append(
            _v(
                rule,
                f"project directory {project} does not exist",
                "fix enforcer.project",
            )
        )
    for node in root_relative_nodes(rule):
        problem = node_exists(root, node)
        if problem:
            violations.append(
                _v(
                    rule,
                    problem,
                    "point enforcer.nodes at an existing test, or restore the test",
                )
            )
    return violations


def _resolve_quality_guard(
    rule: Rule, root: Path, _repository: Repository
) -> list[Violation]:
    runner = rule.enforcer.get("runner", DEFAULT_RUNNER)
    names = guard_names(root, runner)
    if names is None:
        return [
            _v(rule, f"guard runner {runner} does not exist", "fix enforcer.runner")
        ]
    name = rule.enforcer.get("name")
    if name not in names:
        return [
            _v(
                rule,
                f"no guard named '{name}' in GUARDS of {runner}",
                f"use one of {names}",
            )
        ]
    return []


def _resolve_ruff(rule: Rule, root: Path, repository: Repository) -> list[Violation]:
    mode = rule.enforcer.get("mode")
    codes = rule.enforcer.get("codes", [])
    if mode == "lint":
        selected = ruff_selected(root)
        missing = [
            code for code in codes if not any(code.startswith(s) for s in selected)
        ]
        if missing:
            return [
                _v(
                    rule,
                    f"ruff does not select {missing} (selected: {list(selected)})",
                    "add them to the ruff select list or fix enforcer.codes",
                )
            ]
    elif mode == "per-file-ignore":
        ignores = ruff_lint_config(root).get("per-file-ignores", {})
        pattern = rule.enforcer.get("pattern")
        if sorted(ignores.get(pattern, [])) != sorted(codes):
            return [
                _v(
                    rule,
                    f"ruff per-file-ignores has no entry {pattern!r} = {codes}",
                    "match enforcer.pattern/codes to the ruff config",
                )
            ]
        return _file_level_exception_scope(
            rule, root, pattern, repository.file_exception_directories
        )
    return []


def _file_level_exception_scope(
    rule: Rule, root: Path, pattern: str, allowed_directories: tuple[str, ...]
) -> list[Violation]:
    """Check a per-file ignore covers only files that may take one.

    Those are files under ``allowed_directories`` and modules that run as a
    program.
    """
    out_of_scope = out_of_scope_files(root, pattern, allowed_directories)
    if out_of_scope is None:
        return [
            _v(
                rule,
                f"ruff per-file-ignores pattern {pattern!r} is negated",
                "name the files the exception covers",
            )
        ]
    if not matching_files(root, pattern):
        return [
            _v(
                rule,
                f"ruff per-file-ignores pattern {pattern!r} matches no files",
                "fix the pattern, or remove the exception",
            )
        ]
    if out_of_scope:
        shown = ", ".join(out_of_scope[:SHOWN_OUT_OF_SCOPE_FILES])
        hidden = len(out_of_scope) - SHOWN_OUT_OF_SCOPE_FILES
        more = f" and {hidden} more" if hidden > 0 else ""
        return [
            _v(
                rule,
                f"ruff per-file-ignores {pattern!r} covers files that may not take "
                f"file-level exceptions: {shown}{more}",
                "file-level exceptions are only for files under "
                f"{' or '.join(allowed_directories)} and for modules that run as "
                "a program; narrow the pattern and suppress other findings "
                "inline with a reason",
            )
        ]
    return []


def _resolve_mypy(rule: Rule, root: Path, _repository: Repository) -> list[Violation]:
    configured = mypy_files(root)
    missing = [p for p in rule.enforcer.get("paths", []) if p not in configured]
    if missing:
        return [
            _v(
                rule,
                f"{missing} not in [tool.mypy].files",
                "add them to [tool.mypy].files or fix enforcer.paths",
            )
        ]
    return []


def _resolve_pyright(
    rule: Rule, root: Path, _repository: Repository
) -> list[Violation]:
    """Check that each package exists and says in pyproject.toml what Pyright checks."""
    violations = []
    for project in rule.enforcer.get("projects", []):
        if not (root / project).is_dir():
            violations.append(
                _v(rule, f"project {project} does not exist", "fix enforcer.projects")
            )
            continue
        if (root / project / "pyrightconfig.json").exists():
            violations.append(
                _v(
                    rule,
                    f"{project} has a pyrightconfig.json, which Pyright reads instead "
                    "of its [tool.pyright]",
                    "move its settings into [tool.pyright] in the package's "
                    "pyproject.toml",
                )
            )
        pyproject = _toml(root / project / "pyproject.toml")
        if not pyproject.get("tool", {}).get("pyright", {}).get("include"):
            violations.append(
                _v(
                    rule,
                    f"{project}/pyproject.toml has no [tool.pyright] include",
                    "list the paths Pyright checks in the package's "
                    "[tool.pyright] include",
                )
            )
    return violations


def _resolve_file_field(
    field_name: str,
) -> Callable[[Rule, Path, Repository], list[Violation]]:
    def resolve(rule: Rule, root: Path, _repository: Repository) -> list[Violation]:
        value = rule.enforcer.get(field_name)
        if value and not (root / value).exists():
            return [
                _v(
                    rule,
                    f"{field_name} file {value} does not exist",
                    f"create it or fix enforcer.{field_name}",
                )
            ]
        return []

    return resolve


def _resolve_workflow_job(
    rule: Rule, root: Path, _repository: Repository
) -> list[Violation]:
    step = rule.enforcer.get("step")
    if not step:
        return []
    violations = []
    for ref in rule.ci:
        job = workflow_jobs(root, ref.workflow)[0].get(ref.job)
        if job and not any(step in name for name in job.step_names):
            violations.append(
                _v(
                    rule,
                    f"job '{ref.job}' has no step named like '{step}'",
                    "fix enforcer.step",
                )
            )
    return violations


# Each resolver checks one kind of enforcer, given the registry's [repository].
RESOLVERS: dict[Kind, Callable[[Rule, Path, Repository], list[Violation]]] = {
    Kind.PYTEST: _resolve_pytest,
    Kind.QUALITY_GUARD: _resolve_quality_guard,
    Kind.RUFF: _resolve_ruff,
    Kind.MYPY: _resolve_mypy,
    Kind.PYRIGHT: _resolve_pyright,
    Kind.IMPORT_LINTER: _resolve_file_field("config"),
    Kind.WORKFLOW_JOB: _resolve_workflow_job,
    Kind.DOCS_GUARD: _resolve_file_field("doc"),
    Kind.LLM_REVIEW: _resolve_file_field("prompt"),
    Kind.NONE: lambda _rule, _root, _repository: [],
}


def resolve_enforcer(rule: Rule, root: Path, repository: Repository) -> list[Violation]:
    """Check that the rule's enforcer exists where its kind says it should."""
    return RESOLVERS[rule.enforcer.kind](rule, root, repository)


# --- CI wiring ------------------------------------------------------------


def job_for(
    rule_id: str, ref: CiRef, root: Path, check: str, field: str
) -> tuple[JobBlock | None, list[Violation]]:
    """Return the job a CI reference names if it runs the invocation, plus problems."""

    def v(message: str, fix: str) -> Violation:
        return Violation(rule_id, check, message, fix)

    if not (root / ref.workflow).is_file():
        return None, [
            v(f"workflow {ref.workflow} does not exist", f"fix {field}.workflow")
        ]
    jobs, problems = workflow_jobs(root, ref.workflow)
    violations = [
        v(
            f"{ref.workflow}: {problem}",
            YAML_FIX,
        )
        for problem in problems
    ]
    job = jobs.get(ref.job)
    if job is None:
        violations.append(
            v(f"no job '{ref.job}' in {ref.workflow}", f"use one of {sorted(jobs)}")
        )
        return None, violations
    if not job.invokes(ref.invocation):
        violations.append(
            v(
                f"job '{ref.job}' in {ref.workflow} does not run '{ref.invocation}'",
                f"correct {field}.invocation, or make the job run it",
            )
        )
        return None, violations
    return job, violations


def check_local_actions(registry: Registry, root: Path) -> list[Violation]:
    """Report each action file that a job uses and the guard can't read, once.

    It reads the workflows that the registry names: those it looks for
    unregistered checks in, and those its rules, proofs and includes run in.
    """
    references = [ref for rule in registry.rules for ref in rule.ci]
    references += [ref for include in registry.includes for ref in include.ci]
    proofs = [
        rule.proof.fields.get("workflow") for rule in registry.rules if rule.proof
    ]
    workflows = {
        *registry.discovery.workflows,
        *(ref.workflow for ref in references),
        *(workflow for workflow in proofs if isinstance(workflow, str)),
    }
    return [
        Violation(
            None,
            "ci",
            f"job '{job.id}' in {workflow} {problem}",
            fix,
        )
        for workflow in sorted(workflows)
        for job in workflow_jobs(root, workflow)[0].values()
        for problem, fix in job.action_problems
    ]


def resolve_ci(rule: Rule, root: Path) -> list[Violation]:
    """Each CI reference names a real job that really runs the enforcer."""
    violations = []
    for ref in rule.ci:
        job, problems = job_for(rule.id, ref, root, "ci", "rule.ci")
        violations += problems
        if job is not None and rule.enforcer.kind is Kind.PYTEST:
            required = _RequiredTests(
                rule_id=rule.id,
                check="ci",
                nodes=root_relative_nodes(rule),
                project=rule.enforcer.get("project"),
            )
            violations += _test_coverage(required, ref.invocation, job, root)
        if job is not None and rule.enforcer.kind is Kind.PYRIGHT:
            for project in rule.enforcer.get("projects", []):
                violations += _matrix_violations(rule.id, "ci", project, job)
    return violations


def resolve_proof_ci(rule: Rule, root: Path) -> list[Violation]:
    """Check that a CI job collects the rule's proof test.

    Without that, nothing shows the checker still works. The proof test itself
    asserts that the bad fixture is rejected and the good one accepted; the
    guard checks that some CI job collects it. A proof runs in the rule's own
    CI job when the rule is pytest-enforced; otherwise the proof names its job
    with ``workflow``, ``job`` and ``invocation``.
    """
    if rule.proof is None or not isinstance(rule.proof.fields.get("test"), str):
        return []
    fields = rule.proof.fields
    project = fields.get("project") if isinstance(fields.get("project"), str) else None
    prefix = f"{project.rstrip('/')}/" if project else ""
    node = prefix + fields["test"]
    if all(isinstance(fields.get(key), str) for key in PROOF_CI_FIELDS):
        refs = [CiRef(fields["workflow"], fields["job"], fields["invocation"])]
    elif rule.enforcer.kind is Kind.PYTEST:
        refs = list(rule.ci)
    else:
        refs = []
    if not refs:
        return [
            Violation(
                rule.id,
                "proof",
                "the proof test is not tied to a CI job",
                "add proof.workflow, proof.job and proof.invocation naming the "
                "job that runs it",
            )
        ]
    violations = []
    for ref in refs:
        job, problems = job_for(rule.id, ref, root, "proof", "proof")
        violations += problems
        if job is not None:
            required = _RequiredTests(
                rule_id=rule.id, check="proof", nodes=[node], project=project
            )
            violations += _test_coverage(required, ref.invocation, job, root)
    return violations


@dataclass(frozen=True)
class _RequiredTests:
    """Root-relative test nodes a CI job must collect, and how to report a miss."""

    rule_id: str
    check: str
    nodes: list[str]
    project: str | None


def _test_coverage(
    required: _RequiredTests, invocation: str, job: JobBlock, root: Path
) -> list[Violation]:
    """Check that the job's test command collects the required test nodes.

    Only ``make`` targets and ``unittest discover`` commands are inspected; any
    other command, such as ``pytest``, is trusted.
    """
    violations = []
    collected: list[str] | None = None
    pattern = "*"
    described = ""
    if invocation.startswith("make "):
        target = invocation.split()[1]
        collected = make_target_paths(root, target)
        described = f"'make {target}' (collects {collected})"
    elif "unittest discover" in invocation:
        # The invocation may be only the start of the command that the job runs.
        command = next(
            (line for line in job.run_text.splitlines() if invocation in line),
            invocation,
        )
        folder = _option(command, "-s", "--start-directory")
        collected = [folder] if folder else None
        pattern = _option(command, "-p", "--pattern") or "test*.py"
        described = f"'{invocation}' (collects {pattern} in {collected})"
    if collected:
        for node in required.nodes:
            path = split_node(node)[0]
            in_folder = any(
                path == p or path.startswith(p.rstrip("/") + "/") for p in collected
            )
            if not in_folder or not fnmatchcase(PurePosixPath(path).name, pattern):
                violations.append(
                    Violation(
                        required.rule_id,
                        required.check,
                        f"{path} is not collected by {described}",
                        "add it to what the job runs, or move the test",
                    )
                )
    if required.project:
        violations += _matrix_violations(
            required.rule_id, required.check, required.project, job
        )
    return violations


def _option(command: str, short: str, long: str) -> str | None:
    """Return the value a command gives an option, without quotation marks."""
    match = re.search(rf"\s(?:{short}|{long})[\s=]+(\S+)", command)
    return match.group(1).strip("'\"") if match else None


def _matrix_violations(
    rule_id: str, check: str, project: str, job: JobBlock
) -> list[Violation]:
    """Report ``project`` when the job has a matrix that doesn't list it."""
    if not job.matrix or any(project in values for values in job.matrix.values()):
        return []
    return [
        Violation(
            rule_id,
            check,
            f"project {project} is not in the matrix of job '{job.id}'",
            "add the project to the job matrix",
        )
    ]
