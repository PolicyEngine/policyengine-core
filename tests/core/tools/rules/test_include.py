"""Tests for ``[[include]]``: rules core declares for another repository's registry."""

from __future__ import annotations

import re
import subprocess
from importlib import resources
from pathlib import Path

import pytest

from policyengine_core.tools import _rules
from policyengine_core.tools._rules import baseline, include, load, render, shared
from tests.core.tools.rules.support import REGISTRY, WORKFLOW, Repo

SKILLS = Path(__file__).parents[4] / "docs" / "engineering" / "skills"
GUIDE = SKILLS / "rules-registry.md"

CURRENT_LAW = "core.formulas.current-law"
BRANCHES = "core.formulas.branches"
UNITS = "core.parameters.units"

SHARED_RULES = """
[[check]]
id = "check-formulas"
command = "policyengine-core check-formulas"

[[check]]
id = "check-parameters"
command = "policyengine-core check-parameters"

[[rule]]
id = "core.formulas.current-law"
check = "check-formulas"
category = "formulas"
tier = "mechanical"
statement = "A formula reads current law in one way."
rationale = "docs/engineering/skills/formulas.md#current-law"

[[rule]]
id = "core.formulas.branches"
check = "check-formulas"
category = "formulas"
tier = "mechanical"
statement = "A formula creates no simulation branch."
rationale = "docs/engineering/skills/formulas.md#branches"

[[rule]]
id = "core.parameters.units"
check = "check-parameters"
category = "parameters"
tier = "mechanical"
statement = "Every parameter has a unit."
rationale = "docs/engineering/skills/parameters.md"
"""

INCLUDE = """
[[include]]
package = "pkg"
check = "check-formulas"
rules = ["core.formulas.current-law", "core.formulas.branches"]
[[include.ci]]
workflow = ".github/workflows/pr.yml"
job = "lint"
invocation = "policyengine-core check-formulas"
"""

EXCEPTION = """
[[include.exception]]
rule = "core.formulas.current-law"
path = "pkg/formulas.py"
function = "income_tax.formula"
finding = "simulation.baseline"
reason = "Core has no parameters.current_law(period) yet."
until = "The formula reads parameters.current_law(period)."
"""

FORMULAS = """
def measure(simulation):
    return simulation.baseline


class income_tax:
    def formula(person, period):
        def rate():
            return person.simulation.baseline

        return rate()
"""

FILES = {
    "rules/registry.toml": REGISTRY + INCLUDE + EXCEPTION,
    ".github/workflows/pr.yml": WORKFLOW.replace(
        "ruff format --check .",
        "ruff format --check .\n          policyengine-core check-formulas pkg",
    ),
    "pkg/formulas.py": FORMULAS,
}


@pytest.fixture(autouse=True)
def shared_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the rules core ships, so that these tests don't depend on them."""
    example = shared.parse_shared_rules(SHARED_RULES)
    monkeypatch.setattr(shared, "load_shared_rules", lambda: example)


def finding(
    expression: str = "simulation.baseline",
    *,
    path: str = "pkg/formulas.py",
    function: str = "income_tax.formula",
    rule: str = CURRENT_LAW,
):
    return include.Finding(rule, path, function, expression)


def included(*tables: str):
    """Return the ``[[include]]`` of the example registry with ``tables`` added."""
    registry, violations = load.load_text(REGISTRY + INCLUDE + "".join(tables))
    assert registry is not None
    assert not violations
    return registry.includes[0]


def compare(findings, base_findings, *, tables=(), base_tables=()):
    """Compare two sides that include the same rules, and return messages and notes."""
    violations, notes = include.compare_with_base(
        included(*tables), findings, included(*base_tables), base_findings
    )
    return [str(violation) for violation in violations], notes


def validate(registry_text: str, files: dict[str, str] | None = None):
    """Validate the includes of a repository, and return messages and notes."""
    changed = {**FILES, "rules/registry.toml": registry_text, **(files or {})}
    with Repo(changed, render=False) as repo:
        registry, violations = load.load_registry(repo.root)
        assert registry is not None
        assert not violations
        violations, notes = include.validate_includes(registry, repo.root)
    return [str(violation) for violation in violations], notes


# The registry table


def test_a_registry_includes_shared_rules_by_name() -> None:
    table = included(EXCEPTION)
    assert (table.package, table.check) == ("pkg", "check-formulas")
    assert table.rules == (CURRENT_LAW, BRANCHES)
    assert [(ref.workflow, ref.job, ref.invocation) for ref in table.ci] == [
        (".github/workflows/pr.yml", "lint", "policyengine-core check-formulas")
    ]
    (exception,) = table.exceptions
    assert exception.rule == CURRENT_LAW
    assert exception.path == "pkg/formulas.py"
    assert exception.function == "income_tax.formula"
    assert exception.finding == "simulation.baseline"
    assert exception.reason == "Core has no parameters.current_law(period) yet."
    assert exception.until == "The formula reads parameters.current_law(period)."


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('package = "pkg"', 'package = "pkg"\nstatus = "x"', "unknown key 'status'"),
        ('package = "pkg"\n', "", "include #1.package must be a non-empty string"),
        ('check = "check-formulas"\n', "", "include #1.check must be a non-empty"),
        (f'rules = ["{CURRENT_LAW}", "{BRANCHES}"]', "rules = []", "include #1.rules"),
        ('job = "lint"', 'job = "lint"\nstep = "x"', "unknown key 'step'"),
        ('finding = "simulation.baseline"\n', "", "include #1.exception.finding"),
        (
            'reason = "Core has no parameters.current_law(period) yet."\n',
            "",
            "include #1.exception.reason",
        ),
        ('until = "The', 'expires = "The', "unknown key 'expires'"),
        (
            'function = "income_tax.formula"',
            "function = 1",
            "include #1.exception.function",
        ),
        (
            'until = "The formula reads parameters.current_law(period)."',
            "until = 1",
            "include #1.exception.until",
        ),
    ],
)
def test_a_malformed_include_is_reported(old: str, new: str, message: str) -> None:
    text = INCLUDE + EXCEPTION
    assert text.count(old) == 1
    _, violations = load.load_text(REGISTRY + text.replace(old, new))
    assert [message in str(violation) for violation in violations] == [True]


@pytest.mark.parametrize("value", ["include = 3", 'include = ["pkg"]'])
def test_an_include_that_is_no_table_is_reported(value: str) -> None:
    _, violations = load.load_text(value + REGISTRY)
    assert [str(violation) for violation in violations] == [
        "[registry] schema: include #1 must be a table. Fix: write [[include]]."
    ]


def test_a_ci_entry_that_is_no_table_is_reported() -> None:
    without_ci, _, _ = INCLUDE.partition("[[include.ci]]")
    _, violations = load.load_text(REGISTRY + without_ci + 'ci = ["lint"]\n')
    assert [str(violation) for violation in violations] == [
        (
            "[registry] schema: include #1.ci entries must be tables. "
            "Fix: write [[include.ci]]."
        )
    ]


# Checking the includes against the repository


def test_a_valid_include_passes() -> None:
    assert validate(FILES["rules/registry.toml"]) == ([], [])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            'check = "check-formulas"',
            'check = "check-nothing"',
            "core has no shared check 'check-nothing'",
        ),
        (f'"{BRANCHES}"', '"core.formulas.none"', "no rule 'core.formulas.none'"),
        (f'"{BRANCHES}"', f'"{UNITS}"', f"no rule '{UNITS}'"),
        (f'"{BRANCHES}"', f'"{CURRENT_LAW}"', f"names '{CURRENT_LAW}' twice"),
        ('package = "pkg"', 'package = "other"', "package folder other does not exist"),
        ('job = "lint"', 'job = "none"', "no job 'none'"),
        ('job = "lint"', 'job = "test"', "does not run 'policyengine-core check-"),
        (
            'path = "pkg/formulas.py"',
            'path = "pkg/none.py"',
            "pkg/none.py does not exist",
        ),
        ('path = "pkg/formulas.py"', 'path = "docs/guide.md"', "is not in pkg"),
        (
            'path = "pkg/formulas.py"',
            'path = "pkg/../docs/guide.md"',
            "is not in pkg",
        ),
        (
            'function = "income_tax.formula"',
            'function = "income_tax.other"',
            "pkg/formulas.py has no function 'income_tax.other'",
        ),
        (
            f'[[include.exception]]\nrule = "{CURRENT_LAW}"',
            f'[[include.exception]]\nrule = "{UNITS}"',
            f"names '{UNITS}', which this table doesn't include",
        ),
    ],
)
def test_an_include_that_names_something_missing_is_reported(
    old: str, new: str, message: str
) -> None:
    text = INCLUDE + EXCEPTION
    assert text.count(old) == 1
    messages, _ = validate(REGISTRY + text.replace(old, new))
    assert any(message in reported for reported in messages), messages


def test_an_include_that_no_ci_job_runs_is_reported() -> None:
    table, _, _ = INCLUDE.partition("[[include.ci]]")
    messages, _ = validate(REGISTRY + table)
    assert len(messages) == 1
    assert "no CI job runs it" in messages[0]


def test_the_same_check_is_included_once_for_a_package() -> None:
    messages, _ = validate(REGISTRY + INCLUDE + INCLUDE.replace('"pkg"', '"./pkg"'))
    assert len(messages) == 1
    assert "check-formulas is included twice for pkg" in messages[0]


def test_an_included_rule_is_not_also_the_registrys_own() -> None:
    own = REGISTRY.replace('id = "ex.quality.types"', f'id = "{BRANCHES}"')
    messages, _ = validate(own + INCLUDE)
    assert len(messages) == 1
    assert messages[0].startswith(f"[{BRANCHES}] include:")
    assert "this registry has a rule of its own with that id" in messages[0]


@pytest.mark.parametrize(
    "function", ["measure", "income_tax.formula", "income_tax.formula.rate"]
)
def test_an_exception_names_a_function_by_its_dotted_name(function: str) -> None:
    row = EXCEPTION.replace("income_tax.formula", function)
    assert validate(REGISTRY + INCLUDE + row) == ([], [])


def test_an_exception_names_a_method_that_a_class_assigns() -> None:
    files = {
        "pkg/formulas.py": "def refuse(self):\n    return self.baseline\n\n\n"
        "class income_tax:\n    formula = formula_2024 = refuse\n"
    }

    accepted = validate(FILES["rules/registry.toml"], files)
    only_read = EXCEPTION.replace("income_tax.formula", "income_tax.refuse")
    refused, _ = validate(REGISTRY + INCLUDE + only_read, files)

    assert accepted == ([], [])
    assert len(refused) == 1
    assert "pkg/formulas.py has no function 'income_tax.refuse'" in refused[0]


def test_an_exception_in_a_file_that_does_not_parse_is_reported() -> None:
    messages, _ = validate(
        FILES["rules/registry.toml"], {"pkg/formulas.py": "def formula(:\n"}
    )
    assert len(messages) == 1
    assert "pkg/formulas.py doesn't parse" in messages[0]


def test_a_shared_rule_that_is_not_included_is_a_note() -> None:
    text = INCLUDE.replace(f', "{BRANCHES}"', "")
    messages, notes = validate(REGISTRY + text)
    assert messages == []
    assert notes == [
        (
            f"check-formulas for pkg doesn't include {BRANCHES}: "
            "A formula creates no simulation branch."
        )
    ]


def test_guard_checks_the_includes() -> None:
    with Repo(FILES) as repo:
        assert repo.messages() == []
        repo.edit("rules/registry.toml", f', "{BRANCHES}"', ', "core.formulas.none"')
        repo.render()
        result = repo.guard()
    assert ["no rule 'core.formulas.none'" in str(v) for v in result.violations] == [
        True
    ]
    assert any(BRANCHES in note for note in result.notes)


# The rendered views


def test_the_rendered_views_list_the_included_rules() -> None:
    registry, _ = load.load_text(FILES["rules/registry.toml"])
    assert registry is not None
    guide = (
        "https://github.com/PolicyEngine/policyengine-core/blob/master/"
        "docs/engineering/skills/formulas.md#branches"
    )
    page = render.render_rules_md(registry)
    block = render.render_agents_block(registry)
    for text in (page, block):
        assert "Rules included from policyengine-core" in text
        (line,) = [line for line in text.splitlines() if f"`{BRANCHES}`" in line]
        assert "A formula creates no simulation branch." in line
        assert guide in line
        assert "lint" in line
        assert "`pkg`" in line


def test_a_registry_without_an_include_has_no_section_for_one() -> None:
    registry, _ = load.load_text(REGISTRY)
    assert registry is not None
    assert "included from" not in render.render_rules_md(registry)
    assert "included from" not in render.render_agents_block(registry)


# Comparing the findings with the base branch's


def note(rule: str, head: str, base: int) -> str:
    """Return the note that gives a rule's counts on both sides."""
    counts = f"{head} in pkg, {base} in the base branch"
    return f"{rule}: {counts}, exceptions left out"


def test_one_more_finding_than_the_base_fails() -> None:
    old = finding()
    new = finding(path="pkg/credits.py", function="credit.formula")
    messages, notes = compare([old, new], [old])
    assert len(messages) == 1
    assert messages[0].startswith(f"[{CURRENT_LAW}] check-formulas:")
    assert "pkg/credits.py, in credit.formula: simulation.baseline" in messages[0]
    assert "2 findings, up from 1" in messages[0]
    assert "income_tax.formula" not in messages[0]
    assert notes == [
        note(CURRENT_LAW, "2 findings", 1),
        note(BRANCHES, "0 findings", 0),
    ]


def test_the_same_expression_a_second_time_in_a_function_fails() -> None:
    messages, _ = compare([finding(), finding()], [finding()])
    assert len(messages) == 1


def test_counts_are_compared_for_each_rule() -> None:
    fewer = finding()
    more = finding("simulation.get_branch('x')", rule=BRANCHES)
    messages, _ = compare([more], [fewer])
    assert len(messages) == 1
    assert messages[0].startswith(f"[{BRANCHES}]")


def test_a_finding_in_a_moved_file_is_not_named() -> None:
    old = finding(path="pkg/a.py", function="a.formula")
    moved = finding(path="pkg/b.py", function="a.formula")
    new = finding(path="pkg/c.py", function="c.formula")
    assert compare([moved], [old])[0] == []
    messages, _ = compare([moved, new], [old])
    assert len(messages) == 1
    assert "pkg/c.py" in messages[0]


def test_fewer_findings_pass_without_any_other_change() -> None:
    first, second = finding(), finding(function="measure")
    assert compare([first], [first, second])[0] == []
    assert compare([], [first, second])[0] == []
    assert compare([second], [first])[0] == []


@pytest.mark.parametrize(
    "new",
    [
        finding(path="pkg/credits.py", function="credit.formula"),
        finding(path="pkg/credits.py", function=""),
        finding("""simulation.get_branch("a", 'b\\n')"""),
        finding("f(\n    'é\x7f\t'\n)"),
    ],
    ids=["in a function", "module level", "quotes", "control characters"],
)
def test_an_exception_row_accepts_a_finding(new) -> None:
    old = finding()
    messages, _ = compare([old, new], [old])
    _, _, row = messages[0].partition("[[include.exception]]")
    assert compare([old, new], [old], tables=("\n[[include.exception]]" + row,)) == (
        [],
        [
            note(CURRENT_LAW, "1 finding", 1),
            note(BRANCHES, "0 findings", 0),
        ],
    )


def test_an_exception_accepts_only_its_expression_in_its_function() -> None:
    accepted = finding()
    others = [
        finding("simulation.current_law_system"),
        finding(function="measure"),
        finding(path="pkg/credits.py"),
        finding(rule=BRANCHES),
    ]
    messages, _ = compare([accepted, *others], [], tables=(EXCEPTION,))
    assert len(messages) == len(others)


def test_an_exception_without_a_function_covers_the_file() -> None:
    whole_file = EXCEPTION.replace('function = "income_tax.formula"\n', "")
    findings = [finding(), finding(function="measure"), finding(function="")]
    assert compare(findings, [], tables=(whole_file,))[0] == []


def test_the_base_branchs_exceptions_are_taken_out_of_its_count() -> None:
    accepted, new = finding(), finding(path="pkg/credits.py")
    messages, _ = compare(
        [accepted, new], [accepted], tables=(EXCEPTION,), base_tables=(EXCEPTION,)
    )
    assert len(messages) == 1
    assert "pkg/credits.py" in messages[0]


def test_removing_a_row_whose_finding_stays_fails() -> None:
    messages, _ = compare([finding()], [finding()], base_tables=(EXCEPTION,))
    assert len(messages) == 1
    assert "simulation.baseline is no longer excepted" in messages[0]
    assert "1 finding, up from 0" in messages[0]
    assert "pkg/formulas.py, in income_tax.formula" in messages[0]


def test_an_exception_that_matches_nothing_fails_unless_the_base_has_it_too() -> None:
    added = compare([], [], tables=(EXCEPTION,))
    left_behind = compare(
        [], [finding()], tables=(EXCEPTION,), base_tables=(EXCEPTION,)
    )
    for messages, _ in (added, left_behind):
        assert len(messages) == 1
        assert "accepts no finding" in messages[0]
        assert (
            "pkg/formulas.py, in income_tax.formula: simulation.baseline"
            in (messages[0])
        )
    already_there = compare([], [], tables=(EXCEPTION,), base_tables=(EXCEPTION,))
    assert already_there[0] == []


def test_a_registry_added_with_rows_for_old_findings_passes() -> None:
    old, other = finding(), finding(function="measure")
    new = finding("simulation.current_law_system")
    head = included(EXCEPTION)
    violations, _ = include.compare_with_base(head, [old, other], None, [old, other])
    assert violations == []
    violations, _ = include.compare_with_base(
        head, [old, other, new], None, [old, other]
    )
    assert [f"{new} is new" in str(violation) for violation in violations] == [True]


def test_a_row_for_an_old_finding_makes_no_room_for_a_new_one() -> None:
    old, new = finding(), finding("simulation.current_law_system")
    messages, _ = compare([old, new], [old], tables=(EXCEPTION,))
    assert len(messages) == 1
    assert f"{new} is new" in messages[0]
    assert compare([old], [old], tables=(EXCEPTION,))[0] == []


def test_each_new_finding_needs_its_own_row() -> None:
    old, new = finding(), finding(function="measure")
    messages, _ = compare([old, old, new], [old])
    assert [message.count(" is new") for message in messages] == [1, 1]
    messages, _ = compare([old, old, new], [old], tables=(EXCEPTION,))
    assert len(messages) == 1
    assert f"{new} is new" in messages[0]


# A rule whose list only shrinks


@pytest.fixture
def shrinking_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let no row accept a new finding of the rule on current law."""
    statement = 'statement = "A formula reads current law in one way."\n'
    text = SHARED_RULES.replace(statement, f"{statement}only_shrinks = true\n")
    example = shared.parse_shared_rules(text)
    monkeypatch.setattr(shared, "load_shared_rules", lambda: example)


NEW_ROW = EXCEPTION.replace("income_tax.formula", "measure")


@pytest.mark.usefixtures("shrinking_list")
@pytest.mark.parametrize("tables", [(EXCEPTION,), (EXCEPTION, NEW_ROW)])
def test_no_row_accepts_a_new_finding_of_a_list_that_only_shrinks(tables) -> None:
    old, new = finding(), finding(function="measure")
    messages, _ = compare([old, new], [old], tables=tables, base_tables=(EXCEPTION,))
    assert len(messages) == 1
    assert f"{new} is new" in messages[0]
    assert "2 findings, up from 1" in messages[0]
    assert "A formula reads current law in one way." in messages[0]
    assert f"{shared.RATIONALE_URL}docs/engineering/skills/formulas.md" in messages[0]
    assert "[[include.exception]]" not in messages[0]


def test_another_rule_still_accepts_a_new_row() -> None:
    old, new = finding(), finding(function="measure")
    messages, _ = compare(
        [old, new], [old], tables=(EXCEPTION, NEW_ROW), base_tables=(EXCEPTION,)
    )
    assert messages == []


@pytest.mark.usefixtures("shrinking_list")
def test_a_list_that_only_shrinks_keeps_its_old_rows() -> None:
    old, moved = finding(), finding(path="pkg/moved.py")
    row = EXCEPTION.replace("pkg/formulas.py", "pkg/moved.py")
    assert compare([old], [old], tables=(EXCEPTION,))[0] == []
    assert compare([moved], [old], tables=(row,), base_tables=(EXCEPTION,))[0] == []
    assert compare([], [old], base_tables=(EXCEPTION,))[0] == []
    messages, _ = compare([old], [old], base_tables=(EXCEPTION,))
    assert len(messages) == 1
    assert "no longer excepted" in messages[0]
    assert "[[include.exception]]" in messages[0]


@pytest.mark.usefixtures("shrinking_list")
def test_the_notes_count_a_shrinking_list_with_its_exceptions() -> None:
    first, second = finding(), finding(function="measure")
    _, notes = compare(
        [first], [first, second], tables=(EXCEPTION,), base_tables=(EXCEPTION, NEW_ROW)
    )
    counts = "1 finding in pkg, 2 in the base branch, exceptions included"
    assert notes == [
        note(CURRENT_LAW, "0 findings", 0),
        f"{CURRENT_LAW}: {counts}. This list only shrinks",
        note(BRANCHES, "0 findings", 0),
    ]


@pytest.mark.parametrize(
    ("old", "new", "removed"),
    [
        (INCLUDE, "", [CURRENT_LAW, BRANCHES]),
        (f'"{CURRENT_LAW}", ', "", [CURRENT_LAW]),
        ('package = "pkg"', 'package = "./pkg/"', []),
        ('package = "pkg"', 'package = "other"', [CURRENT_LAW, BRANCHES]),
    ],
    ids=["the table", "one rule", "the same folder", "another folder"],
)
def test_a_shared_rule_that_is_no_longer_included_is_noted(
    old: str, new: str, removed: list[str]
) -> None:
    base, _ = load.load_text(REGISTRY + INCLUDE)
    current, _ = load.load_text((REGISTRY + INCLUDE).replace(old, new))
    assert base is not None
    assert current is not None
    violations, notes = baseline.check_baselines(current, base)
    assert violations == []
    assert notes == [f"pkg no longer includes core's rule {rule}" for rule in removed]


# The base branch's files


def git(root: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    subprocess.run(
        ["git", *identity, *arguments], cwd=root, check=True, capture_output=True
    )


def commit(root: Path, message: str) -> None:
    git(root, "add", "--all")
    git(root, "commit", "--quiet", "--message", message)


def test_base_files_are_those_of_the_merge_base() -> None:
    with Repo(FILES) as repo:
        git(repo.root, "init", "--quiet", "--initial-branch", "main")
        commit(repo.root, "Base")
        git(repo.root, "switch", "--quiet", "--create", "change")
        repo.write("pkg/formulas.py", "changed = True\n")
        repo.write("pkg/added.py", "")
        commit(repo.root, "Change")
        git(repo.root, "switch", "--quiet", "main")
        repo.write("pkg/later.py", "")
        commit(repo.root, "Later change to the base branch")
        git(repo.root, "switch", "--quiet", "change")

        with include.base_files(repo.root, "main", "pkg") as folder:
            assert folder != repo.root
            files = {
                path.relative_to(folder).as_posix()
                for path in folder.rglob("*")
                if path.is_file()
            }
            assert files == {
                "pkg/formulas.py",
                "pkg/routes.py",
                "rules/registry.toml",
            }
            text = (folder / "pkg/formulas.py").read_text(encoding="utf-8")
            assert text == FORMULAS
        assert not folder.exists()


def test_base_files_leave_out_what_the_base_does_not_have() -> None:
    with Repo(FILES) as repo:
        git(repo.root, "init", "--quiet", "--initial-branch", "main")
        git(repo.root, "add", "docs")
        git(repo.root, "commit", "--quiet", "--message", "Base without a registry")
        commit(repo.root, "Everything else")
        with include.base_files(repo.root, "HEAD^1", "pkg") as folder:
            assert list(folder.iterdir()) == []


def test_base_files_need_a_base_that_exists() -> None:
    with Repo(FILES) as repo:
        git(repo.root, "init", "--quiet", "--initial-branch", "main")
        commit(repo.root, "Base")
        with (
            pytest.raises(baseline.BaseUnavailableError, match="origin/main"),
            include.base_files(repo.root, "origin/main", "pkg"),
        ):
            pass


# The rules core declares


def test_the_example_in_the_shared_rules_file_can_be_added_to_it() -> None:
    text = (resources.files(_rules) / shared.SHARED_RULES_FILE).read_text("utf-8")
    example = "\n".join(
        line.removeprefix("#") for line in text.splitlines() if line.startswith("#   ")
    )
    # Names of its own, since the file may come to hold the rule that it shows.
    example = example.replace('"check-formulas"', '"check-example"')
    example = example.replace('"core.formulas.current-law"', '"core.example"')
    added = shared.parse_shared_rules(f"{text}\n{example}\n")
    assert list(added.rules_of("check-example")) == ["core.example"]


def test_the_guides_examples_load() -> None:
    guide = GUIDE.read_text(encoding="utf-8")
    _, _, sections = guide.partition("\n## Including core's shared rules\n")
    include_example, registry_example = re.findall(
        r"```toml\n(.*?)```", sections, re.DOTALL
    )
    registry, violations = load.load_text(registry_example + include_example)
    assert violations == []
    assert registry is not None
    assert [included.package for included in registry.includes] == ["policyengine_uk"]
    # These are names of directories, which no path matches.
    directories = registry.repository.file_exception_directories
    assert [name for name in directories if "/" in name] == []


def test_the_rules_core_ships_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    rules = shared.load_shared_rules()
    checks = {check.id for check in rules.checks}
    assert {rule.check for rule in rules.rules} <= checks


USAGE_INCLUDE = """
[[include]]
package = "pkg"
check = "check-usage"
rules = [
    "core.usage.replaced-methods",
    "core.usage.swapped-functions",
    "core.usage.private-names",
    "core.usage.core-internal-names",
    "core.usage.deprecated-names",
]
[[include.ci]]
workflow = ".github/workflows/pr.yml"
job = "lint"
invocation = "ruff format --check ."

[[include.exception]]
rule = "core.usage.replaced-methods"
path = "pkg/formulas.py"
function = "income_tax.formula"
finding = "Variable.formula"
reason = "Core has no declaration for it yet."
"""


def test_a_registry_includes_the_usage_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    assert validate(REGISTRY + USAGE_INCLUDE) == ([], [])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            f'id = "{BRANCHES}"',
            f'id = "{CURRENT_LAW}"',
            f"duplicate rule {CURRENT_LAW}",
        ),
        ('id = "check-parameters"', 'id = "check-formulas"', "duplicate check check-"),
        (
            'check = "check-parameters"',
            'check = "check-nothing"',
            f"{UNITS} names an unknown check 'check-nothing'",
        ),
        (
            'statement = "Every parameter has a unit."\n',
            "",
            f"{UNITS} has no statement",
        ),
        ('command = "policyengine-core check-parameters"\n', "", "has no command"),
        (
            'category = "parameters"',
            'category = "parameters"\nautofix = true',
            "autofix",
        ),
        (
            'category = "parameters"\ntier = "mechanical"',
            'category = "parameters"\ntier = "strict"',
            "strict",
        ),
        (
            'category = "parameters"\ntier = "mechanical"',
            'category = "parameters"\ntier = "judgment"',
            f"{UNITS}'s tier is 'judgment', but a check enforces it",
        ),
        (
            '[[rule]]\nid = "core.parameters.units"',
            '[[rules]]\nid = "core.parameters.units"',
            "unknown tables ['rules']",
        ),
        (
            'rationale = "docs/engineering/skills/parameters.md"',
            'rationale = "README.md"',
            f"{UNITS}'s rationale README.md isn't under docs/",
        ),
    ],
)
def test_shared_rules_that_are_not_well_formed_are_refused(
    old: str, new: str, message: str
) -> None:
    assert SHARED_RULES.count(old) == 1
    with pytest.raises(shared.SharedRulesError) as refused:
        shared.parse_shared_rules(SHARED_RULES.replace(old, new))
    assert message in str(refused.value)
