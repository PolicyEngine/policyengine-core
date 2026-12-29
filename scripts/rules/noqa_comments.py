"""The noqa-comments quality guard: inline suppressions may not grow in number.

They may grow only up to a ``max_count`` a person recorded on the base branch.

Every suppression directive Ruff 0.16.10 applies in a tracked Python file
(``.py`` or ``.pyi``), and every ignore comment Pyright 1.1.414 applies there,
is one entry, ``<path>: <codes>``, with the codes sorted and joined by ", ", or
``<path>: (all)`` for a blanket one:

- an inline ``noqa`` directive, with no label;
- Ruff's ``ignore[...]``, ``disable[...]`` and ``file-ignore[...]`` forms,
  labelled ``(ruff: ignore)``, ``(ruff: disable)`` and ``(ruff: file-ignore)``
  (an ``enable[...]`` ends a disabled range and is not one);
- a file-level ``ruff: noqa`` or ``flake8: noqa`` on its own line, labelled
  ``(ruff: noqa)`` or ``(flake8: noqa)``;
- the isort comments that switch off import sorting, as code ``I001``: a
  whole ``skip_file`` or ``off`` comment, with or without ``ruff:``, and a
  comment containing the skip marker after an import on the same line;
- a type checker's ``type: ignore`` or ``pyright: ignore`` comment, labelled
  ``(type: ignore)`` or ``(pyright: ignore)``, with the bracketed names as its
  codes, read as Pyright 1.1.414 reads it: the directive at the start of the
  comment or after another hash sign in it, in lowercase, with no space before
  the colon, then ``ignore`` followed by the end of the comment, by spaces or
  tabs that no bracket follows, or by bracketed names (letters, digits,
  underscores, hyphens, commas, spaces and tabs, and colons for
  ``type: ignore``). Brackets holding any other character, after ``ignore``
  or after spaces or tabs, mean Pyright doesn't read the directive there.
  Each comment has at most one of each, the first Pyright reads. A
  ``type: ignore`` before any code (a byte-order mark is not code), which
  Pyright applies to the whole file, is labelled
  ``(file-level type: ignore)``.

Codes are read as Ruff reads them: uppercase letters then digits, with or
without commas or spaces between codes, a comma allowed before the first, and
a space allowed before the colon. A directive Ruff does not apply is not
counted: codes it rejects, such as lowercase ones, a file-level noqa after
code, and an isort comment Ruff ignores. Only comments count: text in a
string, or a comment that names noqa without the directive, does not. The
rule's baseline file lists each entry once per directive, so moving a
directive within its file changes nothing.

The guard compares the counts per entry. It fails on a directive the baseline
does not list, and on a listed entry with fewer directives left than it lists,
so the baseline has to change with the directives. The baseline's total may
not grow against the base branch, except up to the ``max_count`` a person
recorded in the rule's ``[rule.downgrade]`` on the base branch, which the rules
guard checks as for every ratcheted rule; otherwise a pull request may add a
suppression only by removing another.
That comparison counts directives only, so swapping one for another at the
same total, renaming a file or adding a code to an existing comment passes,
once the baseline lists the result.

policyengine-core's copy differs from PolicyEngine/microcosm-emitter's at
bde3ff03360d7844b1471b3795f9847500c3b9d8 only in counting the type checker's
``type: ignore`` and ``pyright: ignore`` comments (``_IGNORE_ENDING``,
``TYPE_CHECKER_IGNORES``, ``_NOT_CODE``, ``_type_checker_entries`` and
``comment_entries``), in dropping a byte-order mark at the start of a file
before reading it (``comment_entries``), in reading ``.pyi`` files as
well as ``.py`` files (``find_entries``), and in naming the rule's
``max_count`` in the fix for a new suppression
(``NEW_SUPPRESSION_WITHIN_MAX_COUNT_FIX`` and ``_new_suppression_fix``).
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.baseline import baseline_lines
from policyengine_core.tools._rules.load import load_registry
from policyengine_core.tools._rules.model import Kind, Registry, Rule, Violation
from scripts.rules.locked_installs import tracked_files

if TYPE_CHECKING:
    from collections.abc import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_NAME = "noqa-comments"
# Ruff's inline directive: a hash sign and the word noqa, in any case, which
# may follow other text in the comment. What follows it is read by codes_after.
NOQA_DIRECTIVE = re.compile(r"#\s*(?i:noqa)(?P<rest>.*)")
# Ruff's bracketed forms, such as ignore[BLE001] after "ruff:".
RUFF_BRACKETED = re.compile(
    r"#\s*ruff\s*:\s*(?P<form>ignore|disable|enable|file-ignore)\s*"
    r"\[(?P<codes>[^\]]*)\]"
)
# A file-level noqa after "ruff:" or "flake8:", which Ruff applies only on a
# line of its own.
FILE_NOQA_DIRECTIVE = re.compile(
    r"#\s*(?P<tool>ruff|flake8)\s*:\s*(?i:noqa)(?P<rest>.*)"
)
# The isort comments, which switch off Ruff's import sorting (I001), as Ruff
# 0.16.10's extract_isort_directives reads them: each whole comment below, with
# trailing space removed, or else any comment containing one of SKIP_MARKERS.
ISORT_SPLIT = frozenset({"# isort: split", "# ruff: isort: split"})
ISORT_SKIP_FILE = frozenset(
    {
        "# isort: skip_file",
        "# isort:skip_file",
        "# ruff: isort: skip_file",
        "# ruff: isort:skip_file",
    }
)
ISORT_OFF = frozenset({"# isort: off", "# ruff: isort: off"})
ISORT_ON = frozenset({"# isort: on", "# ruff: isort: on"})
ISORT_SKIP_MARKERS = ("isort: skip", "isort:skip")
ISORT_CODE = "I001"
RULE_CODE = re.compile(r"[A-Z]+[0-9]+")
# A type checker's ignore comments, as Pyright 1.1.414's tokenizer reads them:
# after a hash sign and optional spaces or tabs, the directive in lowercase and
# a colon, optional spaces or tabs, then ignore followed by the end of the
# comment, by spaces or tabs that no bracket follows, or by bracketed names.
# Brackets holding any other character are not read, so the comment is not
# one. Only type: ignore allows a colon among its names.
_IGNORE_ENDING = r"ignore(?:[ \t]*\[(?P<names>{characters}*)\]|[ \t]+(?![ \t\[])|$)"
TYPE_CHECKER_IGNORES = (
    (
        "type: ignore",
        re.compile(
            r"#[ \t]*type:[ \t]*"
            + _IGNORE_ENDING.format(characters=r"[A-Za-z0-9_ \t,:-]")
        ),
    ),
    (
        "pyright: ignore",
        re.compile(
            r"#[ \t]*pyright:[ \t]*"
            + _IGNORE_ENDING.format(characters=r"[A-Za-z0-9_ \t,-]")
        ),
    ),
)
CODE_SEPARATOR = re.compile(r"[\s,]*")
NEW_SUPPRESSION_FIX = (
    "fix the finding instead of suppressing it, or remove another suppression and "
    "list this one in {file}: the total may not grow"
)
NEW_SUPPRESSION_WITHIN_MAX_COUNT_FIX = (
    "fix the finding instead of suppressing it, or list this one in {file} and "
    "raise the rule's baseline count, which may grow up to the max_count the "
    "rule's [rule.downgrade] records on the base branch; beyond that, remove "
    "another suppression"
)
REMOVED_SUPPRESSION_FIX = (
    "remove the extra entry from {file} and lower the rule's baseline count"
)


def codes_after(rest: str) -> list[str] | None:
    """Read the codes after a noqa directive as Ruff does.

    Return ``[]`` for a blanket directive, the codes in the order written, or
    None when Ruff applies nothing: a colon followed by no code it accepts, or
    other text joined to the word noqa.
    """
    stripped = rest.lstrip()
    if not stripped.startswith(":"):
        return [] if not rest or rest[0].isspace() or rest[0] == "#" else None
    text = stripped[1:].lstrip()
    codes = []
    # Ruff skips a comma before the first code, with a warning.
    position = CODE_SEPARATOR.match(text).end()
    while code := RULE_CODE.match(text, position):
        codes.append(code.group())
        position = CODE_SEPARATOR.match(text, code.end()).end()
    return codes or None


def _entry(path: str, codes: list[str], label: str = "") -> str:
    listed = ", ".join(sorted(codes)) or "(all)"
    return f"{path}: {listed}{f' ({label})' if label else ''}"


def _file_level_entries(path: str, comment: str, *, own_line: bool) -> list[str]:
    """Return the entry for a file-level noqa, which Ruff applies on its own line."""
    file_level = FILE_NOQA_DIRECTIVE.search(comment)
    if file_level is None or not own_line:
        return []
    codes = codes_after(file_level.group("rest"))
    if codes is None:
        return []
    return [_entry(path, codes, f"{file_level.group('tool')}: noqa")]


class _IsortReader:
    """Read a file's isort comments in order, as Ruff does.

    A whole comment of skip_file applies to the file, and one of off starts a
    range that a whole comment of on ends; inside that range Ruff reads no
    other isort comment. Any other comment containing a skip marker leaves out
    of sorting only the import that starts on the comment's line, so it
    applies to nothing on any other line. A split is not a suppression.
    """

    def __init__(self, import_lines: set[int]) -> None:
        self.import_lines = import_lines
        self.off = False

    def entries(self, path: str, comment: str, line_number: int) -> list[str]:
        """Return the entry for one comment, if Ruff applies it as a suppression."""
        label = self._label(comment.rstrip(), line_number)
        return [] if label is None else [_entry(path, [ISORT_CODE], label)]

    def _label(self, text: str, line_number: int) -> str | None:
        """Return the entry's label for an applied isort comment, or None."""
        prefix = "ruff: " if text.startswith("# ruff:") else ""
        if text in ISORT_SPLIT:
            return None
        if text in ISORT_SKIP_FILE:
            return f"{prefix}isort: skip_file"
        if self.off:
            self.off = text not in ISORT_ON
            return None
        if any(marker in text for marker in ISORT_SKIP_MARKERS):
            return "isort: skip" if line_number in self.import_lines else None
        if text in ISORT_OFF:
            self.off = True
            return f"{prefix}isort: off"
        return None


def _import_lines(source: str) -> set[int]:
    """Return the lines on which an import statement starts."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }


# Tokens that come before code without being code.
_NOT_CODE = frozenset(
    (
        tokenize.ENCODING,
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
    )
)


def _type_checker_entries(path: str, comment: str, *, before_code: bool) -> list[str]:
    """Return the entries for the type checker's ignore comments in ``comment``.

    A type: ignore in a comment ``before_code`` applies to the whole file.
    """
    entries = []
    for checker_label, pattern in TYPE_CHECKER_IGNORES:
        label = checker_label
        if before_code and checker_label == "type: ignore":
            label = "file-level type: ignore"
        directive = pattern.search(comment)
        if directive is None:
            continue
        names = [
            name.strip()
            for name in (directive.group("names") or "").split(",")
            if name.strip()
        ]
        entries.append(_entry(path, names, label))
    return entries


def _directive_entries(path: str, comment: str, *, own_line: bool) -> list[str]:
    """Return the entries for the suppression directives in one comment.

    Ruff reads each kind of directive in a comment on its own, so a file-level
    noqa that it does not apply hides none of the others.
    """
    entries = _file_level_entries(path, comment, own_line=own_line)
    entries += [
        _entry(
            path, RULE_CODE.findall(form.group("codes")), f"ruff: {form.group('form')}"
        )
        for form in RUFF_BRACKETED.finditer(comment)
        if form.group("form") != "enable" and RULE_CODE.search(form.group("codes"))
    ]
    inline = NOQA_DIRECTIVE.search(comment)
    if inline is not None:
        codes = codes_after(inline.group("rest"))
        if codes is not None:
            entries.append(_entry(path, codes))
    return entries


def comment_entries(path: str, source: str) -> list[str]:
    """Return one entry for each suppression Ruff or Pyright applies in ``source``."""
    # Ruff and Pyright skip a byte-order mark; tokenize reads it as a name.
    source = source.removeprefix("\ufeff")
    entries = []
    isort = _IsortReader(_import_lines(source))
    before_code = True
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in _NOT_CODE:
            before_code = False
        if token.type != tokenize.COMMENT:
            continue
        own_line = not token.line[: token.start[1]].strip()
        entries.extend(isort.entries(path, token.string, token.start[0]))
        entries.extend(_directive_entries(path, token.string, own_line=own_line))
        entries.extend(
            _type_checker_entries(path, token.string, before_code=before_code)
        )
    return entries


def find_entries(root: Path, paths: Iterable[str]) -> Counter[str]:
    """Count the suppression entries in the ``.py`` and ``.pyi`` files in ``paths``."""
    found: Counter[str] = Counter()
    for path in sorted(paths):
        if path.endswith((".py", ".pyi")):
            source = (root / path).read_text(encoding="utf-8")
            found.update(comment_entries(path, source))
    return found


def noqa_rule(registry: Registry) -> Rule | None:
    """Return the rule this guard enforces, if the registry has one."""
    return next(
        (
            rule
            for rule in registry.rules
            if rule.enforcer.kind is Kind.QUALITY_GUARD
            and rule.enforcer.get("name") == GUARD_NAME
        ),
        None,
    )


def baseline_entries(root: Path, rule: Rule | None) -> Counter[str]:
    """Count the entries the rule's baseline lists, skipping blanks and comments."""
    if rule is None or rule.baseline is None:
        return Counter()
    file = root / rule.baseline.file
    if not file.is_file():
        return Counter()
    return Counter(baseline_lines(file.read_text(encoding="utf-8")))


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _new_suppression_fix(rule: Rule | None, baseline_file: str) -> str:
    """Return the fix for a suppression the baseline doesn't list.

    The rules guard lets the count grow up to the ``max_count`` the rule's
    ``[rule.downgrade]`` records on the base branch. This guard reads only this
    branch's registry, so the fix names that allowance, without a number,
    when this branch's rule records a ``max_count``.
    """
    downgrade = rule.downgrade if rule is not None else None
    if downgrade is None or downgrade.max_count is None:
        return NEW_SUPPRESSION_FIX.format(file=baseline_file)
    return NEW_SUPPRESSION_WITHIN_MAX_COUNT_FIX.format(file=baseline_file)


def compare(
    found: Counter[str],
    baseline: Counter[str],
    rule: Rule | None,
    baseline_file: str,
) -> list[Violation]:
    """Report each directive the baseline doesn't list, and each entry left over."""
    rule_id = rule.id if rule is not None else None
    new_suppression_fix = _new_suppression_fix(rule, baseline_file)
    violations = []
    for entry in sorted(found):
        violations.extend(
            Violation(
                rule_id,
                GUARD_NAME,
                f"inline suppression not in the baseline: {entry}",
                new_suppression_fix,
            )
            for _ in range(found[entry] - baseline[entry])
        )
    violations.extend(
        Violation(
            rule_id,
            GUARD_NAME,
            (
                f"baseline entry no longer applies: {entry} is listed "
                f"{_plural(baseline[entry], 'time')}, but the file has "
                f"{_plural(found[entry], 'such directive')}"
            ),
            REMOVED_SUPPRESSION_FIX.format(file=baseline_file),
        )
        for entry in sorted(baseline)
        if baseline[entry] > found[entry]
    )
    return violations


def run_check(root: Path = REPO_ROOT) -> list[Violation]:
    """Load the registry under ``root`` and return every noqa-comments violation.

    Without a rule for this guard, nothing is checked.
    """
    registry, violations = load_registry(root)
    if registry is None:
        return violations
    rule = noqa_rule(registry)
    if rule is None:
        return []
    baseline_file = rule.baseline.file if rule.baseline else "the baseline"
    found = find_entries(root, tracked_files(root))
    return compare(found, baseline_entries(root, rule), rule, baseline_file)


def check() -> list[str]:
    """Adapter for scripts/run_quality_guards.py."""
    return [str(violation) for violation in run_check(REPO_ROOT)]
