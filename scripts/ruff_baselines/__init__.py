"""Check Ruff's baselined rule families against their recorded findings.

pyproject.toml selects every Ruff rule and ignores the rule families that core
doesn't meet yet, so ``ruff check .`` passes. Those families aren't left
unchecked: each has a ratcheted rule in rules/registry.toml whose enforcer is
the quality guard ``ruff-baselines`` and whose baseline file,
rules/baselines/ruff/<prefix>.txt, lists the family's findings, one
``<path>: <code>`` entry per finding. This check runs Ruff with every rule
selected and keeps those families' findings. It fails on a finding a baseline
doesn't list, on a listed finding that is gone, on an empty baseline, on a
baseline file that no rule names, on a finding with no known rule code (such
as a file Ruff can't parse), on a whole family that is ignored without a
baseline rule, on an ignore entry that is neither one rule nor a whole family,
on a baselined family that isn't ignored, on an ignore setting outside
[tool.ruff.lint]'s ignore, extend-ignore and per-file-ignores, on a baseline
rule whose id doesn't name its family, and on a Ruff release other than the
one pyproject.toml pins. The rules guard refuses a baseline count that grows,
so each family's findings can only fall.

A family is one of Ruff's linters, as ``ruff linter`` lists them, except
pycodestyle, which has no prefix of its own and is split into its categories
E and W. Codes map to families through Ruff's own tables, never by their
leading letters (EM101 belongs to EM, not E).

Run it with ``python -m scripts.ruff_baselines``; ``--write`` rewrites each
existing family's baseline and registry count from Ruff's current findings.
It uses only the standard library and the ``ruff`` on PATH.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

GUARD_NAME = "ruff-baselines"
# Deprecated top-level [tool.ruff] settings that Ruff still applies as ignores.
TOP_LEVEL_IGNORE_SETTINGS = (
    "ignore",
    "extend-ignore",
    "per-file-ignores",
    "extend-per-file-ignores",
)
REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIRECTORY = "rules/baselines/ruff"
WORKFLOW_DIRECTORY = ".github/workflows"
PINNED_RUFF = re.compile(r"^ruff==(?P<version>\S+)$")
WORKFLOW_RUFF = re.compile(r"\bruff(?:@|==)(?P<version>[0-9][0-9A-Za-z.]*)")
UNPINNED_WORKFLOW_RUFF = re.compile(r"\buvx\s+ruff(?![@=\w-])")
WRITE_COMMAND = "python -m scripts.ruff_baselines --write"
RENDER_COMMAND = "python -m scripts.rules render"


@dataclass(frozen=True)
class Family:
    """A Ruff rule family whose findings are listed in a baseline file."""

    rule_id: str
    prefix: str
    baseline: Path
    count: int


class RuffTables:
    """Ruff's tables of rules and linters, which map a rule code to its family."""

    def __init__(
        self,
        rules: Sequence[Mapping[str, object]],
        linters: Sequence[Mapping[str, object]],
    ) -> None:
        """Index Ruff's rule table by code and its linter table by name."""
        self._linter_of_code = {
            str(rule["code"]): str(rule["linter"]) for rule in rules if rule["code"]
        }
        self._linters = {str(linter["name"]): linter for linter in linters}
        self._family_names: dict[str, str] = {}
        for linter in linters:
            prefix = str(linter["prefix"])
            if prefix:
                self._family_names[prefix] = str(linter["name"])
                continue
            for category in _categories(linter):
                self._family_names[str(category["prefix"])] = (
                    f"{linter['name']} {str(category['name']).lower()}s"
                )

    @classmethod
    def from_ruff(cls, ruff: str) -> RuffTables:
        """Read the tables from the Ruff at ``ruff``."""
        rules = json.loads(
            _run_ruff(ruff, ["rule", "--all", "--output-format", "json"])
        )
        linters = json.loads(_run_ruff(ruff, ["linter", "--output-format", "json"]))
        return cls(rules, linters)

    def family_of(self, code: str) -> str | None:
        """Return the prefix of the family the rule ``code`` belongs to.

        Returns None for a code Ruff's tables don't hold.
        """
        linter_name = self._linter_of_code.get(code)
        if linter_name is None:
            return None
        linter = self._linters[linter_name]
        prefix = str(linter["prefix"])
        if prefix:
            return prefix
        for category in _categories(linter):
            if code.startswith(str(category["prefix"])):
                return str(category["prefix"])
        return None

    def is_family(self, entry: str) -> bool:
        """Return whether ``entry`` names a whole family, such as ``EM`` or ``E``."""
        return entry in self._family_names

    def is_rule(self, entry: str) -> bool:
        """Return whether ``entry`` is one rule's code, such as ``COM812``."""
        return entry in self._linter_of_code

    def family_name(self, prefix: str) -> str:
        """Return a family's name, such as ``flake8-errmsg`` for ``EM``."""
        return self._family_names.get(prefix, prefix)


def _categories(linter: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Return a linter's categories, or an empty list when it has none."""
    categories = linter.get("categories") or []
    return list(categories) if isinstance(categories, list) else []


def _run_ruff(ruff: str, arguments: Sequence[str], cwd: Path | None = None) -> str:
    """Run Ruff and return its standard output, raising on a failed run."""
    completed = subprocess.run(
        [ruff, *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        cwd=cwd,
    )
    if completed.returncode != 0:
        message = f"ruff {' '.join(arguments)} failed: {completed.stderr.strip()}"
        raise RuntimeError(message)
    return completed.stdout


def baseline_entries(text: str) -> Counter[str]:
    """Count a baseline file's entries: its lines that aren't blank or comments.

    The rules tool counts a baseline's entries the same way.
    """
    return Counter(
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def baselined_families(root: Path) -> list[Family]:
    """Return the families that rules/registry.toml keeps baselines for."""
    registry_file = root / "rules" / "registry.toml"
    registry = tomllib.loads(registry_file.read_text(encoding="utf-8"))
    families = []
    for rule in registry.get("rule", []):
        enforcer = rule.get("enforcer", {})
        if (
            enforcer.get("kind") != "quality-guard"
            or enforcer.get("name") != GUARD_NAME
        ):
            continue
        baseline = rule.get("baseline", {})
        file = Path(baseline.get("file", ""))
        families.append(
            Family(
                rule_id=rule["id"],
                prefix=file.stem,
                baseline=file,
                count=int(baseline.get("count", 0)),
            ),
        )
    return families


def registry_rule_prefix(root: Path) -> str | None:
    """Return the rule_prefix that rules/registry.toml's [repository] sets."""
    registry_file = root / "rules" / "registry.toml"
    registry = tomllib.loads(registry_file.read_text(encoding="utf-8"))
    prefix = registry.get("repository", {}).get("rule_prefix")
    return str(prefix) if prefix else None


def expected_rule_id(rule_prefix: str, family_name: str) -> str:
    """Return the id of the baseline rule of the family named ``family_name``."""
    slug = re.sub(r"[^a-z0-9]+", "-", family_name.lower()).strip("-")
    return f"{rule_prefix}.quality.ruff-baseline-{slug}"


def family_problems(
    families: Sequence[Family],
    tables: RuffTables,
    rule_prefix: str | None = None,
) -> list[str]:
    """Return problems with how the registry names the baselined families.

    Each family's rule id is fixed by its name, because the registry guard
    compares baseline counts by rule id: a renamed rule would start again with
    any count. Without a ``rule_prefix``, the id's own first part is used.
    """
    problems = []
    for family in families:
        if tables.is_family(family.prefix):
            expected = expected_rule_id(
                rule_prefix or family.rule_id.split(".", 1)[0],
                tables.family_name(family.prefix),
            )
            if family.rule_id != expected:
                problems.append(
                    f"{family.rule_id}: the baseline rule of the Ruff family "
                    f"'{family.prefix}' must have the id {expected}, so its count "
                    "is compared with the base branch's",
                )
        if family.baseline.parent.as_posix() != BASELINE_DIRECTORY:
            problems.append(
                f"{family.rule_id}: its baseline {family.baseline.as_posix()} must be "
                f"in {BASELINE_DIRECTORY}/, named after the family's prefix",
            )
        elif not tables.is_family(family.prefix):
            problems.append(
                f"{family.rule_id}: '{family.prefix}' in {family.baseline.as_posix()} "
                "is not a Ruff rule family (a prefix that `ruff linter` lists, "
                "or E or W for pycodestyle)",
            )
    return problems


def stray_baseline_problems(root: Path, families: Sequence[Family]) -> list[str]:
    """Return a problem for each baseline file that no baselined family names."""
    named = {family.baseline.as_posix() for family in families}
    directory = root / BASELINE_DIRECTORY
    files = sorted(directory.glob("*.txt")) if directory.is_dir() else []
    return [
        f"{BASELINE_DIRECTORY}/{file.name} is a baseline file that no "
        f"{GUARD_NAME} rule in rules/registry.toml names; remove it"
        for file in files
        if f"{BASELINE_DIRECTORY}/{file.name}" not in named
    ]


def compare(family: Family, listed: Counter[str], found: Counter[str]) -> list[str]:
    """Return the differences between a family's listed and found findings."""
    file = family.baseline.as_posix()
    if not listed:
        return [
            (
                f"{file} lists no findings: the {family.prefix} family has none "
                f"left, so remove '{family.prefix}' from [tool.ruff.lint] ignore in "
                f"pyproject.toml, the rule {family.rule_id} and {file}, in one pull "
                "request"
            ),
        ]
    problems = [
        f"{entry}: not listed in {file}; fix it, since the family's findings may "
        "only fall"
        for entry in sorted((found - listed).elements())
    ]
    problems.extend(
        f"{entry}: listed in {file} but no longer found; remove it, or run "
        f"`{WRITE_COMMAND}` and `{RENDER_COMMAND}`"
        for entry in sorted((listed - found).elements())
    )
    return problems


def ignore_entries(root: Path) -> list[str]:
    """Return the entries of [tool.ruff.lint] ignore and extend-ignore.

    settings_problems reports every other place Ruff reads ignores from.
    """
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    lint = pyproject.get("tool", {}).get("ruff", {}).get("lint", {})
    return [*lint.get("ignore", []), *lint.get("extend-ignore", [])]


def settings_problems(root: Path) -> list[str]:
    """Return problems with Ruff ignore settings the check doesn't read.

    Ruff applies the deprecated top-level [tool.ruff] lists only when
    [tool.ruff.lint] doesn't set the same key, and the rules registry checks
    the patterns of per-file-ignores but not of extend-per-file-ignores, which
    could switch off a family for every file. Ignores belong in
    [tool.ruff.lint]'s ignore, extend-ignore and per-file-ignores.
    """
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    ruff = pyproject.get("tool", {}).get("ruff", {})
    misplaced = [
        f"[tool.ruff] {setting}"
        for setting in TOP_LEVEL_IGNORE_SETTINGS
        if setting in ruff
    ]
    if "extend-per-file-ignores" in ruff.get("lint", {}):
        misplaced.append("[tool.ruff.lint] extend-per-file-ignores")
    return [
        f"pyproject.toml sets {setting}, which the Ruff baseline check doesn't "
        "read; put Ruff's ignores in [tool.ruff.lint] ignore, extend-ignore or "
        "per-file-ignores"
        for setting in misplaced
    ]


def ignore_problems(
    ignores: Sequence[str],
    baselined_prefixes: Sequence[str],
    tables: RuffTables,
) -> list[str]:
    """Return problems with the entries of Ruff's ignore list.

    Each entry must be one rule's code or a whole family. A family ignored
    without a baseline rule would go unchecked for good, and so would every
    rule under an entry that is neither, such as PLR or D1. A baselined family
    that isn't ignored fails ``ruff check`` on its findings.
    """
    ignored_families = {entry for entry in ignores if tables.is_family(entry)}
    problems = [
        f"pyproject.toml's Ruff ignore settings list '{entry}', which is neither "
        "a rule code that `ruff rule --all` lists nor a whole family, so it can "
        "hide rules without a baseline; ignore single rules by their current "
        "codes, or a whole family with a baseline rule"
        for entry in ignores
        if not tables.is_family(entry) and not tables.is_rule(entry)
    ]
    problems += [
        f"pyproject.toml ignores the whole Ruff family '{prefix}', which has no "
        "baseline rule in rules/registry.toml; fix its findings instead, or ignore "
        "single rules only"
        for prefix in sorted(ignored_families - set(baselined_prefixes))
    ]
    problems.extend(
        f"the Ruff family '{prefix}' has a baseline rule but pyproject.toml's "
        "[tool.ruff.lint] ignore doesn't list it, so ruff check fails on its "
        "findings; add it to the ignore list, or remove its rule and baseline"
        for prefix in sorted(set(baselined_prefixes) - ignored_families)
    )
    return problems


def single_rule_ignores(ignores: Sequence[str], tables: RuffTables) -> list[str]:
    """Return the ignore entries that are single rules, in their order."""
    return [entry for entry in ignores if tables.is_rule(entry)]


def pinned_ruff_version(root: Path) -> str | None:
    """Return the Ruff version pyproject.toml's dev dependencies pin, if any."""
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    dev = pyproject.get("project", {}).get("optional-dependencies", {}).get("dev", [])
    for requirement in dev:
        match = PINNED_RUFF.match(requirement.replace(" ", ""))
        if match:
            return match.group("version")
    return None


def version_problems(root: Path, running_version: str) -> list[str]:
    """Return problems with the Ruff versions that run and that CI names.

    The baselines are counted with one Ruff release; another release finds
    other findings. So pyproject.toml pins Ruff exactly, the Ruff that runs
    this check must be that release, and every workflow that names a Ruff
    release must name it too.
    """
    pinned = pinned_ruff_version(root)
    if pinned is None:
        return [
            (
                "pyproject.toml's dev dependencies don't pin Ruff exactly "
                "(ruff==<version>); the baselines are counted with one Ruff release"
            ),
        ]
    problems = []
    if running_version != pinned:
        problems.append(
            f"the Ruff on PATH is {running_version}, but pyproject.toml pins "
            f"{pinned}; install ruff=={pinned}",
        )
    workflow_directory = root / WORKFLOW_DIRECTORY
    workflows = sorted(
        [*workflow_directory.glob("*.yaml"), *workflow_directory.glob("*.yml")],
    )
    for workflow in workflows:
        path = workflow.relative_to(root).as_posix()
        text = workflow.read_text(encoding="utf-8")
        problems.extend(
            f"{path} runs Ruff {match.group('version')}, but pyproject.toml pins "
            f"{pinned}"
            for match in WORKFLOW_RUFF.finditer(text)
            if match.group("version") != pinned
        )
        if UNPINNED_WORKFLOW_RUFF.search(text):
            problems.append(
                f"{path} runs `uvx ruff` without a version; use `uvx ruff@{pinned}`",
            )
    return problems


def running_ruff_version(ruff: str) -> str:
    """Return the version of the Ruff at ``ruff``, such as 0.16.10."""
    return _run_ruff(ruff, ["--version"]).split()[1]


def current_findings(
    root: Path,
    ruff: str,
    prefixes: Sequence[str],
    single_ignores: Sequence[str],
    tables: RuffTables,
) -> tuple[dict[str, Counter[str]], list[str]]:
    """Count the findings of the families ``prefixes``.

    Ruff runs with every rule selected and only the single-rule ignores, as
    ``ruff check .`` would if no family were ignored: a command-line --select
    replaces pyproject.toml's select and ignore lists but keeps its per-file
    ignores and exclusions. Selecting only the baselined families instead
    would make RUF100 report each ``# noqa`` comment for an enforced rule as
    naming a rule that isn't enabled. Findings of other families are left to
    ``ruff check .``. Returns the findings by family prefix, as
    ``<path>: <code>`` entries with paths relative to ``root``, and problems
    with findings whose code is no rule's, such as ``invalid-syntax`` for a
    file Ruff can't parse.
    """
    findings: dict[str, Counter[str]] = {prefix: Counter() for prefix in prefixes}
    if not prefixes:
        return findings, []
    arguments = [
        "check",
        "--exit-zero",
        "--no-fix",
        "--output-format",
        "json",
        "--select",
        "ALL",
    ]
    if single_ignores:
        arguments += ["--ignore", ",".join(single_ignores)]
    arguments.append(".")
    resolved_root = root.resolve()
    problems = []
    for finding in json.loads(_run_ruff(ruff, arguments, cwd=root)):
        path = Path(finding["filename"]).resolve().relative_to(resolved_root).as_posix()
        code = finding.get("code")
        family = tables.family_of(code) if code else None
        if family is None:
            message = finding.get("message", "")
            problems.append(f"{path}: Ruff reported {code or 'no code'!r}: {message}")
        elif family in findings:
            findings[family][f"{path}: {code}"] += 1
    return findings, problems


def run_check(root: Path, ruff: str) -> list[str]:
    """Run the whole check on the repository at ``root`` with the Ruff at ``ruff``."""
    problems = version_problems(root, running_ruff_version(ruff))
    if problems:
        return problems
    tables = RuffTables.from_ruff(ruff)
    families = baselined_families(root)
    problems = family_problems(families, tables, registry_rule_prefix(root))
    if problems:
        return problems
    prefixes = [family.prefix for family in families]
    ignores = ignore_entries(root)
    problems = settings_problems(root)
    problems += ignore_problems(ignores, prefixes, tables)
    problems += stray_baseline_problems(root, families)
    findings, problems_found = current_findings(
        root,
        ruff,
        prefixes,
        single_rule_ignores(ignores, tables),
        tables,
    )
    problems.extend(problems_found)
    for family in families:
        file = root / family.baseline
        if not file.is_file():
            problems.append(
                f"{family.baseline.as_posix()}, the baseline of {family.rule_id}, is "
                "missing",
            )
            continue
        listed = baseline_entries(file.read_text(encoding="utf-8"))
        problems.extend(compare(family, listed, findings[family.prefix]))
    return problems


def find_ruff() -> str | None:
    """Return the path of the Ruff on PATH, or None."""
    return shutil.which("ruff")


def check() -> list[str]:
    """Run the check on this repository, for scripts/run_quality_guards.py."""
    ruff = find_ruff()
    if ruff is None:
        pinned = pinned_ruff_version(REPO_ROOT) or "<version>"
        return [f"Ruff is not on PATH; install ruff=={pinned}"]
    return run_check(REPO_ROOT, ruff)


def baseline_text(
    family_name: str, prefix: str, ruff_version: str, entries: Counter[str]
) -> str:
    """Return a family's baseline file: a comment header, then sorted entries."""
    header = [
        f"# Ruff's {family_name} findings ({prefix}) that core doesn't fix yet,",
        f'# one "<path>: <code>" entry per finding, counted with Ruff {ruff_version}.',
        "# The ruff-baselines check fails on a finding this file doesn't list and",
        "# on a listed finding that is gone; the count may only fall.",
        f"# Update with `{WRITE_COMMAND}`, then `{RENDER_COMMAND}`.",
    ]
    return "\n".join([*header, *sorted(entries.elements())]) + "\n"


def _with_registry_count(registry_text: str, baseline: str, count: int) -> str:
    """Return the registry text with the count of the baseline ``baseline`` set."""
    lines = registry_text.splitlines(keepends=True)
    file_line = re.compile(rf'^\s*file\s*=\s*"{re.escape(baseline)}"\s*$')
    count_line = re.compile(r"^(\s*count\s*=\s*)\d+(\s*)$")
    for index, line in enumerate(lines):
        if not file_line.match(line):
            continue
        start = index
        while start > 0 and not lines[start].lstrip().startswith("["):
            start -= 1
        end = index + 1
        while end < len(lines) and not lines[end].lstrip().startswith("["):
            end += 1
        for position in range(start, end):
            match = count_line.match(lines[position].rstrip("\n"))
            if match:
                newline = "\n" if lines[position].endswith("\n") else ""
                lines[position] = f"{match.group(1)}{count}{match.group(2)}{newline}"
                return "".join(lines)
    message = f"rules/registry.toml has no [rule.baseline] count for {baseline}"
    raise ValueError(message)


def write_baseline_files(
    root: Path,
    families: Sequence[Family],
    findings: Mapping[str, Counter[str]],
    ruff_version: str,
    tables: RuffTables,
) -> list[str]:
    """Rewrite each family's baseline file and registry count from ``findings``.

    Only families that already have a rule are written: a new family needs its
    rule, its ignore entry and a downgrade issue, which a person adds. Returns
    a note for each file written.
    """
    registry_file = root / "rules" / "registry.toml"
    registry_text = registry_file.read_text(encoding="utf-8")
    texts = {}
    notes = []
    for family in families:
        entries = findings.get(family.prefix, Counter())
        texts[family.baseline] = baseline_text(
            tables.family_name(family.prefix), family.prefix, ruff_version, entries
        )
        total = sum(entries.values())
        # Every count is set before any file is written, so a registry the
        # update can't read changes nothing.
        registry_text = _with_registry_count(
            registry_text, family.baseline.as_posix(), total
        )
        notes.append(f"{family.baseline.as_posix()}: {total} findings")
    for baseline, text in texts.items():
        (root / baseline).parent.mkdir(parents=True, exist_ok=True)
        (root / baseline).write_text(text, encoding="utf-8")
    registry_file.write_text(registry_text, encoding="utf-8")
    return notes


def write_baselines(root: Path, ruff: str) -> tuple[list[str], list[str]]:
    """Rewrite every existing family's baseline from Ruff's current findings.

    Returns problems that stop the rewrite, then notes on what was written.
    The rewrite stops on a Ruff release other than the pinned one, a rule
    naming its baseline wrongly, ignores the check doesn't read, and a finding
    with no rule code, such as a file Ruff can't parse, whose other findings
    would otherwise be dropped.
    """
    problems = version_problems(root, running_ruff_version(ruff))
    if problems:
        return problems, []
    tables = RuffTables.from_ruff(ruff)
    families = baselined_families(root)
    problems = family_problems(families, tables, registry_rule_prefix(root))
    problems += settings_problems(root)
    if problems:
        return problems, []
    ignores = ignore_entries(root)
    findings, problems = current_findings(
        root,
        ruff,
        [family.prefix for family in families],
        single_rule_ignores(ignores, tables),
        tables,
    )
    if problems:
        return problems, []
    notes = write_baseline_files(
        root, families, findings, running_ruff_version(ruff), tables
    )
    notes.append(f"Now run `{RENDER_COMMAND}` to update the rendered rules.")
    return [], notes
