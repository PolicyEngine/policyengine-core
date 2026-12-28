"""The record's rule on import paths, ``[import_paths]``.

Only core's three public modules, and its example country, are import paths that
other packages can rely on. The record of deprecated names
(policyengine_core/_public_names/deprecated_names.toml) says so in one table, which
also lists the names that no public module exports, with what to do instead.
"""

import ast
import importlib
from pathlib import Path

import pytest

from policyengine_core._public_names import PUBLIC_MODULES, deprecated_names
from tests.fixtures.check_usage_command import entries

IN_USE = Path(__file__).parents[1] / "fixtures" / "import_paths_in_use.txt"

ENTRY = (
    "[[deprecated_name]]\n"
    'name = "policyengine_core.tools.old"\n'
    'kind = "function"\n'
    'replacement = "policyengine_core.new"\n'
)
TABLE = (
    "[import_paths]\n"
    'kept = ["policyengine_core.country_template"]\n'
    "[import_paths.no_public_path]\n"
    '"policyengine_core.tools.other" = "Write your own."\n'
)


def installed_record() -> str:
    """Return the text of core's own record."""
    return deprecated_names.RECORD_FILE.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "text", [TABLE + ENTRY, ENTRY + TABLE], ids=["table-first", "table-last"]
)
def test_the_record_holds_import_paths_beside_the_deprecated_names(text):
    assert list(deprecated_names.read_record(text)) == ["policyengine_core.tools.old"]
    assert deprecated_names.read_import_paths(text) == (
        ("policyengine_core.country_template",),
        {"policyengine_core.tools.other": "Write your own."},
    )


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        pytest.param('[other]\nkept = ["a"]\n', "'other'", id="another-table"),
        pytest.param("import_paths = 1\n", "isn't a table", id="not-a-table"),
        pytest.param(
            TABLE.replace("kept", "public"), "doesn't use: public", id="unknown-key"
        ),
        pytest.param(
            TABLE.replace('["policyengine_core.country_template"]', '"a"'),
            "kept isn't a list",
            id="kept-is-text",
        ),
        pytest.param(
            TABLE.replace("policyengine_core.country_template", "numpy"),
            "numpy, which isn't in policyengine_core",
            id="kept-outside-core",
        ),
        pytest.param(
            TABLE.replace("policyengine_core.tools.other", "other"),
            "other, which isn't in policyengine_core",
            id="name-outside-core",
        ),
        pytest.param(
            TABLE.replace("Write your own.", " "),
            "policyengine_core.tools.other has no text",
            id="nothing-to-do-instead",
        ),
        pytest.param(
            TABLE.replace("tools.other", "tools.old") + ENTRY,
            "policyengine_core.tools.old has an entry of its own",
            id="two-answers",
        ),
    ],
)
def test_the_record_refuses_a_malformed_import_paths_table(text, problem):
    for read in (deprecated_names.read_record, deprecated_names.read_import_paths):
        with pytest.raises(ValueError, match=r"import_paths|other") as refused:
            read(text)
        assert problem in str(refused.value)


def test_core_keeps_the_paths_of_its_example_country_only():
    kept = deprecated_names.read_import_paths(installed_record()).kept

    assert kept == ("policyengine_core.country_template",)
    assert not set(kept) & set(PUBLIC_MODULES)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param("", id="application"),
        pytest.param(
            "from policyengine_core.country_api import TaxBenefitSystem\n"
            "class CountryTaxBenefitSystem(TaxBenefitSystem):\n"
            "    pass\n",
            id="country",
        ),
    ],
)
def answers(request, tmp_path_factory) -> dict[str, str]:
    """Return what the command says about each import that a repository uses today."""
    files = {"module.py": IN_USE.read_text(encoding="utf-8"), "own.py": request.param}
    rows = entries(tmp_path_factory.mktemp("in_use"), "deprecated", files)
    found = (row.split(" :: ", maxsplit=3) for row in rows)
    return {statement: answer for _file, _function, statement, answer in found}


def imported(statement: str) -> object:
    """Return the object that an import statement gives."""
    match ast.parse(statement).body:
        case [ast.Import(names=[alias])]:
            return importlib.import_module(alias.name)
        case [ast.ImportFrom(module=str(module), names=[alias])]:
            return imported_from(module, alias.name)
    message = f"not one import: {statement}"
    raise ValueError(message)


def imported_from(module: str, name: str) -> object:
    """Return a name of a module, or the module of that name inside it."""
    holder = importlib.import_module(module)
    if hasattr(holder, name):
        return getattr(holder, name)
    return importlib.import_module(f"{module}.{name}")


def has_an_entry(statement: str, record: dict) -> bool:
    """Whether the record has an entry for an import's path, or a module above it."""
    path = statement.removeprefix("from ").replace(" import ", ".")
    return any(f"{path}.".startswith(f"{name}.") for name in record)


def is_deprecated(value: object, record: dict) -> bool:
    """Whether an object is one that the record deprecates by a path of its own."""
    paths = [name.rpartition(".") for name, entry in record.items()]
    return any(
        value is getattr(importlib.import_module(module), name, None)
        for module, _, name in paths
        if module in PUBLIC_MODULES
    )


def test_every_path_in_use_has_an_answer(answers):
    in_use = [
        statement
        for statement in IN_USE.read_text(encoding="utf-8").splitlines()
        if not statement.startswith("#")
    ]

    record = deprecated_names.read_record(installed_record())

    assert sorted(answers) == sorted(in_use)
    assert {
        statement: answer
        for statement, answer in answers.items()
        # The replacement in an entry can be in another package.
        if not has_an_entry(statement, record)
        and not answer.startswith(("use policyengine_core.", "no public path: "))
    } == {}


def test_each_replacement_is_the_same_object(answers):
    record = deprecated_names.read_record(installed_record())
    public_paths = {
        statement: answer.removeprefix("use ")
        for statement, answer in answers.items()
        # The replacement of a deprecated name is another one.
        if answer.startswith("use ")
        and not has_an_entry(statement, record)
        and not is_deprecated(imported(statement), record)
    }

    assert public_paths
    for statement, public_path in public_paths.items():
        module, _, name = public_path.rpartition(".")
        assert module in PUBLIC_MODULES
        assert imported_from(module, name) is imported(statement), statement


def test_no_public_path_is_missed(answers):
    exported = [
        value
        for module in map(importlib.import_module, PUBLIC_MODULES)
        for name, value in vars(module).items()
        if name in module.__all__
        and f"{module.__name__}.{name}"
        not in deprecated_names.read_record(installed_record())
    ]

    missed = [
        statement
        for statement, answer in answers.items()
        if answer.startswith("no public path: ") and not statement.endswith("*")
        if any(imported(statement) is value for value in exported)
    ]

    assert missed == []


@pytest.mark.parametrize(
    "path",
    deprecated_names.read_import_paths(installed_record()).no_public_path,
)
def test_each_name_listed_without_a_public_path_has_none(path):
    module, _, name = path.rpartition(".")

    listed = imported_from(module, name)

    public = [importlib.import_module(each) for each in PUBLIC_MODULES]
    assert not any(
        value is listed
        for each in public
        for exported, value in vars(each).items()
        if exported in each.__all__
    )
