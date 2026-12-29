"""Tests for ``policyengine-core check-formulas`` and the shared formula rules.

Each kind of access has a pair of examples in ``tests/fixtures/formula_rules``: a
country package's formula code that the rule refuses, and the form to use instead.
"""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from policyengine_core import model_api
from policyengine_core.scripts import policyengine_command

EXAMPLES = Path(__file__).parents[2] / "fixtures" / "formula_rules"
TEMPLATE = Path(policyengine_command.__file__).parents[1] / "country_template"
CURRENT_LAW = "core.formulas.current-law"
NO_VIOLATION = 0
VIOLATION = 1
USAGE_ERROR = 2


class Example(NamedTuple):
    """The rule that a failing example breaks, and the expressions it breaks it with."""

    rule: str
    expressions: list[str]


EXAMPLES_BY_KIND = {
    "current-law": Example(
        "current-law", ["parameters.baseline", "simulation.baseline"]
    ),
    "population-calls": Example(
        "population-calls",
        [
            "simulation.calculate('wages', period)",
            "simulation.calculate_add('benefits', period)",
            "separate_simulation(person).calculate('total_income', period)",
        ],
    ),
    "branches": Example(
        "branches",
        [
            "branch.tax_benefit_system.neutralize_variable('tax_credit')",
            "simulation.branch_name",
            "simulation.branches",
            "simulation.get_branch('without_credit', clone_system=True)",
        ],
    ),
    "builds-simulations": Example(
        "branches",
        [
            "CountrySimulation(system, single.populations)",
            "CountryTaxBenefitSystem()",
            "Simulation(tax_benefit_system=system, populations={})",
        ],
    ),
    "stored-values": Example(
        "stored-values",
        [
            "holder._memory_storage",
            "holder.get_known_periods()",
            "person.simulation.get_array('taxable_income', period)",
        ],
    ),
    "calculation-order": Example(
        "stored-values",
        [
            "requires_computation_after = 'taxable_income'",
            "person.simulation.requires_computation_after",
        ],
    ),
    "state-outside-values": Example(
        "state-outside-values",
        [
            "RATES[period]",
            "WARNED.append(period)",
            "simulation.tax_benefit_system.last_period",
            "simulation.tax_is_running",
        ],
    ),
    "parameters-argument": Example(
        "parameters-argument",
        [
            "system.get_parameters_at_instant(period.start)",
            "system.parameters(period)",
        ],
    ),
    "dated-parameters": Example(
        "dated-parameters",
        ["tax.bands.children.values()", "tax.multiplier", "tax.rate.values_list"],
    ),
    "formula-functions": Example(
        "formula-functions",
        [
            "base_tax.formula(person, period, parameters)",
            "base_tax.formula_2024_07(person, period, parameters)",
        ],
    ),
    "variable-definitions": Example(
        "variable-definitions",
        [
            "person.get_holder('savings').variable",
            "system.get_variable('pension')",
            "system.variables['taxable_income']",
        ],
    ),
    "system-comparison": Example(
        "variable-definitions",
        [
            "same_rules(simulation.tax_benefit_system, household_system)",
            "system is other_system",
        ],
    ),
    "system-objects": Example(
        "outside-data",
        ["getattr(system, 'growth_forecast', None)", "system.published_rates"],
    ),
    "dataset": Example("outside-data", ["person.simulation.dataset"]),
    "data-files": Example(
        "outside-data",
        [
            "Path('rates.txt').open()",
            "Path(__file__).with_name('note.txt').read_text()",
            "pd.read_csv('rents.csv')",
        ],
    ),
    "stores-values": Example(
        "stores-values",
        [
            "person.get_holder('tax_credit').put_in_cache(income, period)",
            "simulation.delete_arrays('tax_credit', period.last_year)",
            "simulation.set_input('taxable_income', period.last_year, income)",
        ],
    ),
    "growth": Example(
        "growth",
        [
            "index_value(prices, period.start)",
            (
                "person('wages', period.last_year) * prices(period) / "
                "prices(period.last_year)"
            ),
            "this_year / last_year",
        ],
    ),
    "supplied-inputs": Example(
        "supplied-inputs",
        [
            "person.simulation.input_variables",
            "reported(person, period)",
            "person.get_holder('reported_tax').get_input_periods()",
            "input_periods(person)",
        ],
    ),
    "survey-data": Example(
        "survey-data",
        [
            "getattr(person.simulation, 'is_over_dataset', False)",
            "comes_from_survey(person)",
        ],
    ),
}

FORMULA = """
class income_tax(Variable):
    def formula(person, period, parameters):
        simulation = person.simulation
"""
HELPER = """
def with_inputs_held(simulation, period):
"""


def formula(*statements: str) -> str:
    """Return a variable whose formula runs the statements."""
    return FORMULA + "".join(f"        {statement}\n" for statement in statements)


def helper(*statements: str) -> str:
    """Return a helper that runs the statements, and a formula that calls it."""
    body = "".join(f"    {statement}\n" for statement in statements)
    return HELPER + body + formula("return with_inputs_held(simulation, period)")


def write_package(root: Path, files: dict[str, str]) -> Path:
    """Write a country package ``pkg`` with these files, and return its folder."""
    folder = root / "pkg"
    for name, text in {"__init__.py": "", **files}.items():
        file = folder / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    return folder


def check_package(folder: Path) -> list:
    """Return the findings in a package's folder."""
    check = importlib.import_module("policyengine_core.tools._formula_rules.check")
    return check.check_package(folder)


def found_in(tmp_path: Path, files: dict[str, str]) -> list[tuple[str, str]]:
    """Return the rule and the expression of each finding in a package's files."""
    return [
        (finding.rule, finding.expression)
        for finding in check_package(write_package(tmp_path, files))
    ]


@pytest.mark.parametrize("kind", EXAMPLES_BY_KIND)
def test_rule_proof(kind):
    example = EXAMPLES_BY_KIND[kind]

    found = check_package(EXAMPLES / kind)

    assert sorted(finding.expression for finding in found) == sorted(
        example.expressions
    )
    assert {(finding.rule, finding.path) for finding in found} == {
        (f"core.formulas.{example.rule}", f"{kind}/failing.py")
    }


# --- reading current law -----------------------------------------------------

REGISTRY = """
schema_version = 1
repo = "example"

[repository]
rule_prefix = "ex"
pr_workflow = ".github/workflows/pr.yml"
script_directories = ["scripts"]
test_directories = ["tests"]
packages = ["."]
file_exception_directories = ["tests", ".github", "scripts"]

[discovery]
guard_test_globs = []

[[include]]
package = "pkg"
check = "check-formulas"
rules = ["core.formulas.current-law"]
[[include.ci]]
workflow = ".github/workflows/pr.yml"
job = "test"
invocation = "policyengine-core check-formulas"
"""


def exception_row(function: str, expression: str) -> str:
    """Return the registry row that lets a function use an expression."""
    return f"""
[[include.exception]]
rule = "core.formulas.current-law"
path = "pkg/formulas.py"
function = "{function}"
finding = "{expression}"
reason = "It holds some inputs fixed."
"""


def refused(tmp_path: Path, source: str, rows: str = "") -> list[str]:
    """Return the new findings that a registry with these exception rows refuses."""
    include = importlib.import_module("policyengine_core.tools._rules.include")
    load = importlib.import_module("policyengine_core.tools._rules.load")
    folder = write_package(tmp_path, {"formulas.py": source})
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / "registry.toml").write_text(REGISTRY + rows)
    registry, problems = load.load_registry(tmp_path)
    assert problems == []
    violations, _ = include.compare_with_base(
        registry.includes[0], check_package(folder), None, []
    )
    return [violation.message for violation in violations]


CURRENT_LAW_CALLS = {
    "entity-value": formula('return person.current_law("tax", period)'),
    "parameters-value": formula("return parameters.current_law(period).gov.rate"),
    "asks-for-a-reform": formula("return simulation.compares_with_current_law"),
}
CURRENT_LAW_EXCEPTIONS = {
    "simulation-in-a-named-helper": (
        helper(
            "held = simulation.current_law_simulation()",
            'return held.populations["person"]("tax", period)',
        ),
        exception_row("with_inputs_held", "simulation.current_law_simulation()"),
    ),
    "system-in-a-named-helper": (
        helper("return compare(simulation.current_law_system)"),
        exception_row("with_inputs_held", "simulation.current_law_system"),
    ),
    "parameters-with-a-row": (
        formula(
            "law = person.simulation.current_law_system.parameters(period)",
            "return law.gov.rate",
        ),
        exception_row(
            "income_tax.formula",
            "person.simulation.current_law_system.parameters(period)",
        ),
    ),
}


@pytest.mark.parametrize("form", [*CURRENT_LAW_CALLS, *CURRENT_LAW_EXCEPTIONS])
def test_current_law_form_passes(form, tmp_path):
    if form in CURRENT_LAW_CALLS:
        assert found_in(tmp_path, {"formulas.py": CURRENT_LAW_CALLS[form]}) == []
    else:
        assert refused(tmp_path, *CURRENT_LAW_EXCEPTIONS[form]) == []


REFUSED_CURRENT_LAW_FORMS = {
    "parameters-without-a-row": (
        formula("return simulation.current_law_system.parameters(period).gov.rate"),
        ["simulation.current_law_system.parameters(period)"],
    ),
    "simulation-in-a-formula": (
        formula(
            "law = simulation.current_law_simulation()",
            'return law.populations["person"]("tax", period)',
        ),
        ["simulation.current_law_simulation()"],
    ),
    "system-in-a-formula": (
        formula("return simulation.current_law_system"),
        ["simulation.current_law_system"],
    ),
    "simulation-baseline": (
        formula(
            'if getattr(simulation, "baseline", None) is None:',
            "    return 0",
            'return simulation.baseline.populations["person"]("tax", period)',
        ),
        ["getattr(simulation, 'baseline', None)", "simulation.baseline"],
    ),
    "parameters-baseline": (
        formula(
            "before = parameters.baseline.gov.rate(period)",
            "return before + parameters(period).baseline.gov.rate",
        ),
        ["parameters(period).baseline", "parameters.baseline"],
    ),
    "system-baseline": (
        formula("return simulation.tax_benefit_system.baseline"),
        ["simulation.tax_benefit_system.baseline"],
    ),
    "supplied-current-law-value": (
        formula('return simulation.supplied_current_law_value("tax", period)'),
        ["simulation.supplied_current_law_value('tax', period)"],
    ),
    "base-tax-benefit-system": (
        formula("return simulation.base_tax_benefit_system"),
        ["simulation.base_tax_benefit_system"],
    ),
    "default-tax-benefit-system-instance": (
        formula("return type(simulation).default_tax_benefit_system_instance"),
        ["type(simulation).default_tax_benefit_system_instance"],
    ),
}
BASELINE_IN_A_NAMED_HELPER = "simulation-baseline-in-a-named-helper"


@pytest.mark.parametrize(
    "form", [*REFUSED_CURRENT_LAW_FORMS, BASELINE_IN_A_NAMED_HELPER]
)
def test_current_law_form_is_reported(form, tmp_path):
    if form == BASELINE_IN_A_NAMED_HELPER:
        source = helper(
            "held = simulation.current_law_simulation()",
            "return held is simulation.baseline",
        )
        row = exception_row("with_inputs_held", "simulation.current_law_simulation()")

        messages = refused(tmp_path, source, row)

        assert len(messages) == 1
        assert (
            "pkg/formulas.py, in with_inputs_held: simulation.baseline" in (messages[0])
        )
    else:
        source, expressions = REFUSED_CURRENT_LAW_FORMS[form]
        assert found_in(tmp_path, {"formulas.py": source}) == [
            (CURRENT_LAW, expression) for expression in expressions
        ]


# A country package that builds its system when it's imported.
SYSTEM_MODULE = """
from policyengine_core.taxbenefitsystems import TaxBenefitSystem


class CountryTaxBenefitSystem(TaxBenefitSystem):
    pass


system = CountryTaxBenefitSystem()
parameters = system.parameters


def processed_parameters():
    return parameters


def parameters_at(instant):
    return parameters(instant)
"""
OWN_SYSTEM_IMPORTS = {
    "top-of-a-formula-file": (
        "from pkg.system import system\n" + formula("return system"),
        ["pkg.system.system"],
    ),
    "inside-a-function": (
        helper("from pkg.system import parameters", "return parameters(period)"),
        ["pkg.system.parameters"],
    ),
    "under-another-name": (
        formula("from .system import system as law", "return law.parameters(period)"),
        ["pkg.system.system"],
    ),
    "through-a-module-that-passes-it-on": (
        "from pkg.passing import own_parameters\n" + formula("return own_parameters"),
        ["pkg.passing.own_parameters"],
    ),
    "function-without-arguments": (
        formula(
            "from pkg import processed_parameters", "return processed_parameters()"
        ),
        ["pkg.processed_parameters"],
    ),
    "class": (
        formula(
            "from pkg.system import CountryTaxBenefitSystem",
            "return isinstance(simulation, CountryTaxBenefitSystem)",
        ),
        [],
    ),
    "function-with-arguments": (
        formula("from pkg.system import parameters_at", "return parameters_at(period)"),
        [],
    ),
    "every-name-of-its-module": (
        "from pkg.system import *\n" + formula("return system.parameters(period)"),
        ["pkg.system.system"],
    ),
    "every-name-of-a-module-that-passes-it-on": (
        "from pkg.passing import *\n" + formula("return own_parameters(period)"),
        ["pkg.passing.own_parameters"],
    ),
    "name-that-replaces-its-own-module": (
        formula("from pkg import system", "return system.parameters(period)"),
        ["pkg.system"],
    ),
    "part-that-a-helpers-module-keeps": (
        "from pkg.system import system\nLAW = system.parameters\n"
        + helper("return LAW(period)"),
        ["pkg.system.system"],
    ),
    "import-that-an-inner-function-uses": (
        formula(
            "from pkg.system import system",
            "def rate():",
            "    return system.parameters",
            "return rate()",
        ),
        ["pkg.system.system"],
    ),
    "part-that-another-module-keeps": (
        formula("from pkg.reading import rate", "return rate(period)"),
        ["pkg.system.system"],
    ),
}


@pytest.mark.parametrize("case", OWN_SYSTEM_IMPORTS)
def test_import_of_the_packages_own_system(case, tmp_path):
    source, imported = OWN_SYSTEM_IMPORTS[case]
    files = {
        "__init__.py": "from .system import *\n",
        "system.py": SYSTEM_MODULE,
        "passing.py": "from pkg.system import system\n"
        "own_parameters = system.parameters\n",
        "reading.py": "from pkg.system import system\nLAW = system.parameters\n"
        "def rate(period):\n    return LAW(period)\n",
        "formulas.py": source,
    }

    assert found_in(tmp_path, files) == [(CURRENT_LAW, name) for name in imported]


# --- the command -------------------------------------------------------------


def run_command(monkeypatch, capsys, *arguments: str) -> tuple[int, str, str]:
    """Run ``policyengine-core check-formulas``; return its exit code and output."""
    command = ["policyengine-core", "check-formulas", *arguments]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit) as result:
        policyengine_command.main()
    output = capsys.readouterr()
    code = result.value.code
    assert isinstance(code, int)
    return code, output.out, output.err


def git(root: Path, *arguments: str) -> None:
    """Run git in a repository, as an author of its own."""
    author = ["-c", "user.name=Author", "-c", "user.email=author@example.com"]
    subprocess.run(["git", *author, *arguments], cwd=root, check=True)


@pytest.fixture
def repository(tmp_path):
    """Return a repository whose base branch has one finding, on another branch."""
    write_package(
        tmp_path, {"formulas.py": formula("return simulation.baseline is None")}
    )
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / "registry.toml").write_text(REGISTRY)
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "Base")
    git(tmp_path, "checkout", "-q", "-b", "change")
    return tmp_path


def change(root: Path, source: str) -> None:
    """Commit another version of the repository's formulas."""
    write_package(root, {"formulas.py": source})
    git(root, "commit", "-q", "-a", "-m", "Change the formula")


def test_one_more_finding_than_the_base_fails(repository, monkeypatch, capsys):
    change(
        repository,
        formula(
            "if simulation.baseline is None:",
            "    return 0",
            "return parameters.baseline",
        ),
    )

    code, output, _ = run_command(
        monkeypatch, capsys, "--root", str(repository), "--base-ref", "main"
    )

    assert code == VIOLATION
    assert "2 findings in pkg, 1 in the base branch" in output
    assert "[[include.exception]]" in output
    assert 'finding = "parameters.baseline"' in output
    assert 'finding = "simulation.baseline"' not in output


def test_same_number_of_findings_passes(repository, monkeypatch, capsys):
    change(repository, formula("return parameters.baseline"))

    code, output, _ = run_command(
        monkeypatch, capsys, "--root", str(repository), "--base-ref", "main"
    )

    assert code == NO_VIOLATION
    assert "1 finding in pkg, 1 in the base branch" in output


def test_a_change_to_no_python_file_is_not_scanned(repository, monkeypatch, capsys):
    (repository / "pkg" / "rate.yaml").write_text("values: {2024-01-01: 1}\n")
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "Add a parameter")

    code, output, _ = run_command(
        monkeypatch, capsys, "--root", str(repository), "--base-ref", "main"
    )

    assert code == NO_VIOLATION
    assert "no Python file of pkg" in output
    assert "in the base branch" not in output


def test_an_exception_that_accepts_nothing_fails(repository, monkeypatch, capsys):
    rows = exception_row("income_tax.formula", "simulation.current_law_system")
    (repository / "rules" / "registry.toml").write_text(REGISTRY + rows)
    git(repository, "commit", "-q", "-a", "-m", "Add an exception")

    code, output, _ = run_command(
        monkeypatch, capsys, "--root", str(repository), "--base-ref", "main"
    )

    assert code == VIOLATION
    assert "accepts no finding" in output


def test_a_base_that_does_not_parse_is_not_compared(repository, monkeypatch, capsys):
    git(repository, "checkout", "-q", "main")
    change(repository, "def formula(:\n")
    git(repository, "checkout", "-q", "change")
    git(repository, "reset", "-q", "--hard", "main")
    change(repository, formula("return parameters.baseline"))

    code, output, _ = run_command(
        monkeypatch, capsys, "--root", str(repository), "--base-ref", "main"
    )

    assert code == NO_VIOLATION
    assert "pkg/formulas.py doesn't parse" in output
    assert "in the base branch, so nothing was compared" in output


def test_package_option_prints_every_finding(monkeypatch, capsys):
    code, output, _ = run_command(
        monkeypatch, capsys, "--package", str(EXAMPLES / "current-law")
    )

    assert code == NO_VIOLATION
    assert "current-law/failing.py, in income_tax.formula: parameters.baseline" in (
        output
    )
    assert "core.formulas.current-law: 2 findings" in output
    assert "core.formulas.branches: 0 findings" in output


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([], "one of the arguments --base-ref --package is required"),
        (["--package", "no/such/folder"], "isn't a folder"),
        (["--base-ref", "main", "--root", "/"], "rules/registry.toml"),
    ],
    ids=["no-option", "no-folder", "no-registry"],
)
def test_usage_errors_exit_with_2(arguments, message, monkeypatch, capsys):
    code, _, errors = run_command(monkeypatch, capsys, *arguments)

    assert code == USAGE_ERROR
    assert message in errors


def test_a_file_that_does_not_parse_is_an_error(tmp_path, monkeypatch, capsys):
    folder = write_package(tmp_path, {"formulas.py": "def formula(:\n"})

    code, _, errors = run_command(monkeypatch, capsys, "--package", str(folder))

    assert code == USAGE_ERROR
    assert "pkg/formulas.py doesn't parse" in errors


def test_names_that_model_api_passes_on_are_what_the_check_takes_them_for():
    modules = importlib.import_module("policyengine_core.tools._formula_rules.modules")

    for name, source in modules.PASSED_ON_BY_MODEL_API.items():
        assert getattr(model_api, name) is pkgutil.resolve_name(source)


def test_shared_rules_name_the_rules_that_the_check_finds():
    formula_rules = importlib.import_module(
        "policyengine_core.tools._formula_rules.rules"
    )
    shared = importlib.import_module("policyengine_core.tools._rules.shared")

    rules = shared.load_shared_rules().rules_of("check-formulas")

    assert list(rules) == list(formula_rules.RULES)


def test_the_guide_explains_every_shared_rule():
    shared = importlib.import_module("policyengine_core.tools._rules.shared")
    rules = shared.load_shared_rules().rules_of("check-formulas").values()
    guide = Path("docs/engineering/skills/formula-rules.md")

    text = (EXAMPLES.parents[2] / guide).read_text()

    assert {rule.rationale for rule in rules} == {
        f"{guide.as_posix()}#{heading.removeprefix('## ')}"
        for heading in text.splitlines()
        if heading.startswith("## ") and f"`core.formulas.{heading[3:]}`" in text
    }


def test_country_template_has_no_finding():
    assert check_package(TEMPLATE) == []


# --- what counts as formula code, and what an expression is --------------------

FOLLOWED = {
    "helper-imported-inside-the-formula": {
        "formulas.py": formula(
            "from pkg.helpers import tax", "return tax(person, period)"
        ),
        "helpers.py": "def tax(person, period):\n"
        "    return person.simulation.baseline\n",
    },
    "helper-passed-by-name": {
        "formulas.py": "from pkg import helpers as tools\n"
        + formula("return person.apply(tools.tax)"),
        "helpers.py": "def tax(person):\n    return person.simulation.baseline\n",
    },
    "formula-made-by-a-function": {
        "formulas.py": "from pkg.helpers import make\n"
        "class tax(Variable):\n    formula = make('tax')\n",
        "helpers.py": "def make(name):\n"
        "    def run(person, period, parameters):\n"
        "        return person.simulation.baseline\n"
        "    return run\n",
    },
    "helper-held-in-a-dictionary": {
        "formulas.py": "from pkg.helpers import tax\nBY_NAME = {'tax': tax}\n"
        + formula("return BY_NAME['tax'](person)"),
        "helpers.py": "def tax(person):\n    return person.simulation.baseline\n",
    },
    "helper-with-an-argument-filled-in": {
        "formulas.py": "from functools import partial\nfrom pkg.helpers import tax\n"
        "single_tax = partial(tax, single=True)\n"
        + formula("return single_tax(person)"),
        "helpers.py": "def tax(person, single):\n"
        "    return person.simulation.baseline\n",
    },
    "lambda-of-the-module": {
        "formulas.py": "tax = lambda person: person.simulation.baseline\n"
        + formula("return tax(person)"),
    },
    "variable-class-inside-a-reform": {
        "formulas.py": "def create_reform():\n"
        "    class tax(Variable):\n"
        "        def formula_2025_01_01(person, period, parameters):\n"
        "            return person.simulation.baseline\n"
        "    return tax\n",
    },
    "helper-named-for-something-else": {
        "formulas.py": formula(
            "from pkg.helpers import tax", "return tax(source=simulation)"
        ),
        "helpers.py": "def tax(source):\n    return source.baseline\n",
    },
}


@pytest.mark.parametrize("case", FOLLOWED)
def test_formula_code_is_followed(case, tmp_path):
    found = found_in(tmp_path, FOLLOWED[case])

    assert [rule for rule, _ in found] == [CURRENT_LAW]


# What a country package's own model_api passes on to its formula files.
MODEL_API = "from policyengine_core.model_api import *\n"

NOT_FORMULA_CODE = {
    "test-file": {
        "tests/test_tax.py": formula("return simulation.baseline"),
    },
    "function-that-no-formula-reaches": {
        "scenario.py": "def build(simulation):\n    return simulation.baseline\n",
        "formulas.py": formula("return 0"),
    },
    "type-checkers-import": {
        "system.py": SYSTEM_MODULE,
        "formulas.py": "if TYPE_CHECKING:\n    from pkg.system import system\n"
        + formula("return 0"),
    },
    "parameter-dated-under-its-own-name": {
        "formulas.py": formula(
            "parameters = parameters(period).gov", "return parameters.tax.rate"
        ),
    },
    "plain-values-named-parameters": {
        "formulas.py": """
from dataclasses import dataclass


@dataclass
class Bands:
    start_year: int


def read_bands(parameters, period):
    return Bands(parameters(period).gov.start_year)


def years_since(period, parameters: Bands):
    return period.start.year - parameters.start_year


def years_since_start(period, parameters):
    return years_since(period, parameters) + parameters.start_year
"""
        + formula("return years_since_start(period, read_bands(parameters, period))"),
    },
    "values-with-names-like-a-systems": {
        "formulas.py": formula(
            'heating_system = person("heating_system", period)',
            'cooling_system = person.household("cooling_system", period)',
            "gas = heating_system.possible_values.GAS",
            "return (heating_system == gas) * (cooling_system == heating_system)",
        ),
    },
    "values-that-a-method-or-an-index-gives": {
        "formulas.py": formula(
            "pension_system = person('pension_system', period).decode_to_str()",
            "old_system = person('in_old_system', period).astype(bool)",
            "new_system = person('in_new_system', period)[person('adult', period)]",
            "return pension_system.astype(str) + (old_system == new_system)",
        ),
    },
    "argument-that-its-call-describes": {
        "formulas.py": """
class DrawSettings:
    @classmethod
    def at(cls, parameters, period):
        return cls(parameters(period).gov.rate)

def draw(parameters):
    return parameters.rate * 2
"""
        + formula("return draw(DrawSettings.at(parameters, period))"),
    },
    "argument-that-nothing-describes": {
        "formulas.py": "from other_package import RECORDS\n"
        "def draw(parameters):\n    return parameters.rate * 2\n"
        + formula("return draw(RECORDS[0].draw_settings)"),
    },
    "annotations-that-are-more-than-a-class": {
        "formulas.py": """
from typing import Mapping, Optional
from other_package import OtherSettings

class DrawSettings:
    rate = 0.1

def quoted(parameters: "DrawSettings"):
    return parameters.rate * 2

def with_none(parameters: DrawSettings | None = None):
    return parameters.rate * 2

def optional(parameters: Optional["DrawSettings"]):
    return parameters.rate * 2

def mapping(parameters: Mapping[str, float]):
    return parameters["rate"] * 2

def outside(parameters: OtherSettings):
    return parameters.rate * 2

DRAWS = [quoted, with_none, optional, mapping, outside]
"""
        + formula("return DRAWS[0](person)"),
    },
    "object-with-fields-named-like-a-refused-read": {
        "formulas.py": """
class TaxChange:
    baseline: float
    reform: float
    dataset: float

def tax_change(person, period):
    current_law = person.current_law("tax", period)
    return TaxChange(current_law, person("tax", period), 0)
"""
        + formula(
            "tax = tax_change(person, period)",
            "return tax.reform - tax.baseline + tax.dataset",
        ),
    },
    "functions-named-like-a-calculation": {
        "formulas.py": """
import other_library
from pkg import sales_tax

class Schedule:
    @staticmethod
    def calculate(amount):
        return amount * 2
"""
        + formula(
            "paid = sales_tax.calculate(person('spending', period), 0.1)",
            "paid = paid + Schedule.calculate(sales_tax.dataset)",
            "return paid + other_library.calculate(paid)",
        ),
        "sales_tax.py": "dataset = 1\n"
        "def calculate(spending, rate):\n    return spending * rate\n",
    },
    "copies-of-a-modules-table": {
        "formulas.py": "RATES = {'a': 1}\nTABLE = load()\n"
        + formula(
            "rates = dict(RATES)",
            "rates['a'] = 2",
            "table = TABLE.copy()",
            "table['a'] = 2",
            "rows = TABLE[TABLE.year == 2026]",
            "rows['a'] = 2",
            "return rates['a']",
        ),
    },
    "parameters-dated-under-the-arguments-name": {
        "formulas.py": formula(
            "parameters = parameters(period).gov.contributions",
            "scale = parameters.employee_scale",
            "return scale.rates[1] * parameters.weeks",
        ),
    },
    "values-of-the-libraries-that-model-api-passes-on": {
        "model_api.py": MODEL_API,
        "formulas.py": "from pkg.model_api import *\n"
        + formula(
            "old_system = np.isin(person('year_moved', period), [2024, 2025])",
            "new_system = clip(person('systems', period), 0, 1)",
            "return where(old_system.astype(bool), new_system.astype(int), 0)",
        ),
    },
    "annotations-that-only-a-type-checker-reads": {
        "model_api.py": MODEL_API,
        "settings.py": "class DrawSettings:\n    rate = 0.1\n",
        "formulas.py": """
from typing import TYPE_CHECKING
from pkg.model_api import *

if TYPE_CHECKING:
    from other_package import OtherSettings
    from pkg.settings import DrawSettings

def draw(parameters: DrawSettings):
    return parameters.rate * 2

def other(parameters: Union[OtherSettings, None]):
    return parameters.rate * 2

DRAWS = [draw, other]
"""
        + formula("return DRAWS[0](person)"),
    },
    "copy-under-the-name-of-a-modules-list": {
        "formulas.py": "SOURCES = ['wages']\n"
        + formula(
            "sources = SOURCES",
            "if parameters(period).gov.counts_tips:",
            "    sources = [*sources, 'tips']",
            "    sources.append('bonus')",
            "return add(person, period, sources)",
        ),
    },
    "argument-that-its-annotation-describes": {
        "formulas.py": "from other_package import RECORDS\n"
        "class DrawSettings:\n    rate = 0.1\n"
        "def draw(parameters: DrawSettings):\n    return parameters.rate * 2\n"
        "def history(parameters):\n    return draw(parameters.by_year.get(2026))\n"
        + formula("return history(RECORDS[0].settings)"),
    },
    "table-that-a-module-loads-when-imported": {
        "formulas.py": "from pkg.tables import RENTS\n"
        + formula("return RENTS[person('area', period)]"),
        "tables.py": "import pandas as pd\n"
        "def load_rents():\n    return pd.read_csv('rents.csv')\n"
        "RENTS = load_rents()\n",
    },
    "argument-of-a-class-method": {
        "formulas.py": """
class Rates:
    @classmethod
    def total(cls, parameters, period):
        return parameters.gov.first + parameters.gov.second
"""
        + formula("return Rates.total(parameters(period), period)"),
    },
    "parameters-named-like-a-refused-read": {
        "formulas.py": formula(
            "p = parameters(period).gov.simulation",
            "total = p.formula.intercept + p.branches.high + p.is_derived",
            "return total + p.set_input.rate + p.dataset + p.simulation.rate",
        ),
    },
    "functions-of-a-module-named-like-changes": {
        "adding.py": "def add(first, second):\n    return first + second\n",
        "formulas.py": "import operator\nimport numpy as np\nfrom pkg import adding\n"
        + formula(
            "values = np.append(np.zeros(1), 0)",
            "return adding.add(operator.add(values, 1), np.insert(values, 0, 1))",
        ),
    },
    "dated-parameters-passed-to-a-helper": {
        "formulas.py": "def rate_of(parameters):\n    return parameters.tax.rate\n"
        + formula("return rate_of(parameters(period).gov)"),
    },
}


@pytest.mark.parametrize("case", NOT_FORMULA_CODE)
def test_accepted_code_has_no_finding(case, tmp_path):
    assert found_in(tmp_path, NOT_FORMULA_CODE[case]) == []


OTHER_FORMS = {
    "global-variable": (
        ("global calls", "calls += 1", "return calls"),
        ("state-outside-values", "calls"),
    ),
    "setattr": (
        ('setattr(simulation, "done", True)', "return 0"),
        ("state-outside-values", "setattr(simulation, 'done', True)"),
    ),
    "calculation-taken-before-it-is-called": (
        ("calculate = simulation.calculate", 'return calculate("wages", period)'),
        ("population-calls", "simulation.calculate"),
    ),
    "history-read-before-the-date-is-given": (
        (
            "p = parameters.gov.rate",
            "first = p.values_list[0].value",
            "p = p(period)",
            "return first * p",
        ),
        ("dated-parameters", "p.values_list"),
    ),
    "history-of-a-node-from-a-list": (
        (
            "nodes = [(parameters.gov, 1)]",
            "node, _ = nodes.pop()",
            "return node.values_list",
        ),
        ("dated-parameters", "node.values_list"),
    ),
    "parts-of-a-node-from-a-list": (
        (
            "nodes = [(parameters.gov, 1)]",
            "node, _ = nodes.pop()",
            "return list(node.children.items())",
        ),
        ("dated-parameters", "node.children.items()"),
    ),
    "parameter-as-a-dictionarys-key": (
        ("return {parameters.gov.name: 1}",),
        ("dated-parameters", "parameters.gov.name"),
    ),
    "builtin-open": (
        ('return float(open("rate.txt").read())',),
        ("outside-data", "open('rate.txt')"),
    ),
    "module-variable-changed-through-a-local-name": (
        ["seen = SEEN", "seen[period] = 1", "return 0"],
        ("state-outside-values", "seen[period]"),
    ),
    "simulation-changed-through-a-local-name": (
        ["cache = person.simulation.macro_cache", "cache[period] = 1", "return 0"],
        ("state-outside-values", "cache[period]"),
    ),
    "argument-that-only-its-name-describes": (
        [
            "def mark(system):",
            "    system.marked = True",
            "policy = new_policy()",
            "mark(policy)",
            "return 0",
        ],
        ("state-outside-values", "system.marked"),
    ),
    "growth-of-an-indexed-parameter": (
        [
            "now = parameters(period).gov.index",
            "before = parameters(period.last_year).gov.index",
            "return now['CA'] / before['CA']",
        ],
        ("growth", "now['CA'] / before['CA']"),
    ),
    "growth-from-the-whole-tree-at-a-date": (
        [
            "p = parameters(period)",
            "now = p.gov.index",
            "before = parameters('2026').gov.index",
            "return now / before",
        ],
        ("growth", "now / before"),
    ),
    "simulation-changed-through-getattr": (
        [
            "kept = getattr(person.simulation, '_kept_values', None)",
            "if kept is None:",
            "    kept = {}",
            "kept[period] = 1",
            "return 0",
        ],
        ("state-outside-values", "kept[period]"),
    ),
    "simulation-changed-through-one-of-two-values": (
        [
            "kept = person.simulation.kept_values or {}",
            "kept[period] = 1",
            "return 0",
        ],
        ("state-outside-values", "kept[period]"),
    ),
    "data-file-read-with-a-library-that-model-api-passes-on": (
        ["return pd.read_csv('rents.csv').rent[0]"],
        ("outside-data", "pd.read_csv('rents.csv')"),
    ),
    "simulation-under-the-name-of-a-text": (
        [
            "names = [each.strip() for each in 'wages, tips'.split(',')]",
            "for each in (simulation, other_simulation):",
            "    each.calculate('tax', period)",
            "return names",
        ],
        ("population-calls", "each.calculate('tax', period)"),
    ),
    "parameters-annotated-as-something-to-call": (
        [
            "def rate(parameters: Callable):",
            "    return parameters.baseline(period)",
            "return rate(parameters)",
        ],
        ("current-law", "parameters.baseline(period)"),
    ),
    "short-name-of-a-calculation": (
        ["return person.simulation.calc('wages', period)"],
        ("population-calls", "person.simulation.calc('wages', period)"),
    ),
    "short-name-of-a-table-of-calculations": (
        ["return person.simulation.df(['wages'], period)"],
        ("population-calls", "person.simulation.df(['wages'], period)"),
    ),
    "records-that-supplied-a-value": (
        ["return firm.supplied('paybill', period)"],
        ("supplied-inputs", "firm.supplied('paybill', period)"),
    ),
    "partial-input-of-a-holder": (
        ["return firm.get_holder('paybill').get_partial_input(period)"],
        ("supplied-inputs", "firm.get_holder('paybill').get_partial_input(period)"),
    ),
    "periods-with-a-partial-input": (
        ["return firm.get_holder('paybill').get_partial_input_periods()"],
        ("supplied-inputs", "firm.get_holder('paybill').get_partial_input_periods()"),
    ),
    "mask-of-an-input": (
        ["return firm.get_holder('paybill').get_input_mask(period)"],
        ("supplied-inputs", "firm.get_holder('paybill').get_input_mask(period)"),
    ),
    "source-of-a-value": (
        ["return firm.get_holder('paybill').value_source(period)"],
        ("supplied-inputs", "firm.get_holder('paybill').value_source(period)"),
    ),
    "records-marked-as-supplied": (
        ["firm.get_holder('paybill').mark_supplied(period, mask)", "return 0"],
        ("stores-values", "firm.get_holder('paybill').mark_supplied(period, mask)"),
    ),
    "mask-stored-for-an-input": (
        ["firm.get_holder('paybill').set_input_mask(period, mask)", "return 0"],
        ("stores-values", "firm.get_holder('paybill').set_input_mask(period, mask)"),
    ),
    "table-stored-by-a-formula": (
        ["simulation.set_inputs_from_table('firm', table, period)", "return 0"],
        (
            "stores-values",
            "simulation.set_inputs_from_table('firm', table, period)",
        ),
    ),
}


@pytest.mark.parametrize("case", OTHER_FORMS)
def test_other_forms_that_a_rule_refuses(case, tmp_path):
    lines, (rule, expression) = OTHER_FORMS[case]
    header = "from pkg.model_api import *\ncalls = 0\nSEEN = {}\n"

    found = found_in(
        tmp_path,
        {"model_api.py": MODEL_API, "formulas.py": header + formula(*lines)},
    )

    assert found == [(f"core.formulas.{rule}", expression)]


THAT_NAME_THEMSELVES = {
    "module-variable": {
        "rates.py": "RATES = load()\nRATES = RATES.set_index('year')\n",
        "formulas.py": "from pkg.rates import RATES\n" + formula("return RATES"),
    },
    "module-variable-narrowed-in-a-loop": {
        "rates.py": "TEXT = read()\nfor mark in MARKS:\n"
        "    TEXT = TEXT.replace(mark, '')\n",
        "formulas.py": "from pkg.rates import *\n" + formula("return TEXT"),
    },
    "class-that-replaces-the-one-it-reads": {
        "tax.py": "class income_tax(Variable):\n"
        "    def formula(person, period, parameters):\n        return 0\n",
        "formulas.py": "from pkg.tax import income_tax\n"
        "class income_tax(Variable):\n    formula = income_tax.formula\n",
    },
    "parameter-indexed-under-its-own-name": {
        "formulas.py": formula(
            "p = parameters(period).gov.tax",
            "p = p[person('filing_status', period)]",
            "return person('income', period) * p.rate",
        ),
    },
    "parameters-under-two-names-that-take-turns": {
        "formulas.py": formula(
            "first = parameters(period).gov.tax",
            "for part in PARTS:",
            "    second = first[part]",
            "    first = second.rate",
            "return person('income', period) * first / second",
        ),
    },
    "attribute-of-a-function": {
        "formulas.py": "def bands(period):\n"
        "    table = bands.table.get(period.start.year)\n    return table\n"
        "bands.table = {2026: 0.1}\n" + formula("return bands(period)"),
    },
    "class-that-takes-a-part-of-the-one-it-replaces": {
        "tax.py": "class income_tax(Variable):\n    adds = ['tax', 'credit']\n",
        "formulas.py": "from pkg.tax import income_tax\n"
        "class income_tax(Variable):\n    adds = income_tax.adds[1:]\n"
        "    def formula(person, period, parameters):\n"
        "        return add(person, period, income_tax.adds)\n",
    },
    "function-that-makes-formulas": {
        "formulas.py": """
def make(names):
    if isinstance(names, str):
        return make([names])

    def run(person, period, parameters):
        return 0

    return run


class tax(Variable):
    formula = make("tax")
""",
    },
    "functions-that-call-each-other": {
        "formulas.py": """
def first(simulation, depth):
    return second(simulation, depth) if depth else simulation


def second(simulation, depth):
    return first(simulation, depth - 1)
"""
        + formula("return first(simulation, 2).name"),
    },
}


@pytest.mark.parametrize("case", THAT_NAME_THEMSELVES)
def test_code_that_names_itself_is_followed_to_an_end(case, tmp_path):
    assert found_in(tmp_path, THAT_NAME_THEMSELVES[case]) == []


def test_code_nested_too_deeply_is_an_error(tmp_path, monkeypatch, capsys):
    folder = write_package(
        tmp_path, {"formulas.py": formula("return 1" + " + 1" * 5000)}
    )

    code, _, errors = run_command(monkeypatch, capsys, "--package", str(folder))

    assert code == USAGE_ERROR
    assert "pkg/formulas.py is nested past Python's recursion limit" in errors


def test_names_that_lead_too_far_are_an_error(tmp_path, monkeypatch, capsys):
    names = "".join(f"rate_{step + 1} = rate_{step}\n" for step in range(5000))
    folder = write_package(
        tmp_path,
        {"formulas.py": "rate_0 = 1\n" + names + formula("return rate_5000")},
    )

    code, _, errors = run_command(monkeypatch, capsys, "--package", str(folder))

    assert code == USAGE_ERROR
    assert "pkg/formulas.py" in errors
    assert "passes Python's recursion limit" in errors


def test_a_link_to_a_missing_file_is_left_out(tmp_path):
    folder = write_package(tmp_path, {"formulas.py": formula("return 0")})
    (folder / ".#formulas.py").symlink_to("missing.py")

    assert check_package(folder) == []


def test_an_included_folder_that_is_missing_is_an_error(
    repository, monkeypatch, capsys
):
    registry = repository / "rules" / "registry.toml"
    registry.write_text(registry.read_text().replace('"pkg"', '"missing"'))

    code, _, errors = run_command(
        monkeypatch, capsys, "--root", str(repository), "--base-ref", "main"
    )

    assert code == USAGE_ERROR
    assert "missing isn't a folder" in errors
