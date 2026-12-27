"""Core's deprecation helper and its record of deprecated names.

policyengine_core/_public_names/deprecation.py holds CoreDeprecationWarning,
the deprecated decorator (typing_extensions.deprecated) and warn_deprecated.
policyengine_core/_public_names/deprecated_names.toml records every deprecated
name, its replacement and the first release that warns, and each warning's
message comes from it (rule core.compatibility.deprecated-names-recorded).
"""

import ast
import functools
import importlib
import inspect
import json
import types
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from policyengine_core._public_names import deprecation
from policyengine_core._public_names.deprecated_names import (
    NO_REPLACEMENT,
    RECORD_FILE,
    UNRELEASED,
    DeprecatedName,
    public_form,
    read_record,
    still_public,
    with_first_release,
)
from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
    deprecation_message,
    warn_deprecated,
)
from scripts import public_names

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "policyengine_core"
SNAPSHOT = PACKAGE / "_public_names" / "public_names.json"
EXAMPLE_MESSAGE = "example_name is deprecated: use other_name instead."
# The kinds of name a decorator marks. The record gives each such entry a
# decorator, or names in covered_by the entry whose warning reaches its users.
DECORATED_KINDS = {"function", "class", "method", "property"}
RETIRED_TAX_SCALES = [
    "policyengine_core.taxscales.AbstractRateTaxScale",
    "policyengine_core.taxscales.AbstractTaxScale",
]


@deprecated(EXAMPLE_MESSAGE, category=CoreDeprecationWarning)
def old_function() -> int:
    """Stand in for a deprecated function of core."""
    return 1


def call_old_function() -> int:
    """Call the deprecated function, as code in some module would."""
    return old_function()


def resolve(name: str) -> Any:
    """Return the object at the dotted path ``name``.

    The longest importable prefix is the module; the rest are attributes. The
    last attribute of a class is read without calling descriptors, so a
    property or a classmethod comes back as itself.
    """
    parts = name.split(".")
    for split in range(len(parts), 0, -1):
        try:
            found: Any = importlib.import_module(".".join(parts[:split]))
        except ModuleNotFoundError:
            continue
        for attribute in parts[split:]:
            found = (
                inspect.getattr_static(found, attribute)
                if isinstance(found, type)
                else getattr(found, attribute)
            )
        return found
    message = f"No module of {name} can be imported"
    raise ModuleNotFoundError(message)


def definition_of(marked: Any) -> Any:
    """Return the function or class a property, classmethod or staticmethod wraps."""
    if isinstance(marked, property):
        return marked.fget
    if isinstance(marked, (classmethod, staticmethod)):
        return marked.__func__
    return marked


def defining_path(marked: Any) -> str:
    """Return the module and qualified name where a function or class is defined."""
    definition = definition_of(marked)
    return f"{definition.__module__}.{definition.__qualname__}"


def current_line() -> int:
    """Return the number of the text line in the source that calls this function."""
    frame = inspect.currentframe()
    assert frame is not None
    assert frame.f_back is not None
    return frame.f_back.f_lineno


def expression_name(expression: ast.expr) -> str | None:
    """Return the last name of ``expression``, or None.

    ``AbstractTaxScale``, ``taxscales.AbstractTaxScale`` and
    ``AbstractTaxScale[int]`` each give AbstractTaxScale.
    """
    if isinstance(expression, ast.Name):
        return expression.id
    if isinstance(expression, ast.Attribute):
        return expression.attr
    if isinstance(expression, ast.Subscript):
        return expression_name(expression.value)
    return None


def decorator_name(decorator: ast.expr) -> str | None:
    """Return the name a decorator calls, as in @deprecated(...), or None."""
    if not isinstance(decorator, ast.Call):
        return None
    return expression_name(decorator.func)


def find_deprecated_definitions(
    statements: list[ast.stmt], prefix: str, found: dict[str, ast.Call]
) -> None:
    """Add to ``found`` each definition under ``prefix`` that @deprecated marks.

    The decorator counts as @deprecated(...) above a definition, or applied
    as ``name = deprecated(...)(name)``.
    """
    for statement in statements:
        applied = assigned_decorator(statement)
        if applied is not None:
            found[f"{prefix}.{applied[0]}"] = applied[1]
            continue
        if not isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        qualified_name = f"{prefix}.{statement.name}"
        for decorator in statement.decorator_list:
            if decorator_name(decorator) == "deprecated":
                assert isinstance(decorator, ast.Call)
                found[qualified_name] = decorator
        if isinstance(statement, ast.ClassDef):
            find_deprecated_definitions(statement.body, qualified_name, found)


def assigned_decorator(statement: ast.stmt) -> tuple[str, ast.Call] | None:
    """Return the name and deprecated(...) call of name = deprecated(...)(name).

    Only a name assigned its own decorated self counts, so the scan keys it
    where the record's test looks: the module that defines the function.
    """
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and isinstance(statement.value, ast.Call)
        and decorator_name(statement.value.func) == "deprecated"
        and [ast.dump(argument) for argument in statement.value.args]
        == [ast.dump(ast.Name(id=statement.targets[0].id, ctx=ast.Load()))]
    ):
        return None
    decorator = statement.value.func
    assert isinstance(decorator, ast.Call)
    return statement.targets[0].id, decorator


def core_sources() -> dict[str, str]:
    """Return the source of each module of policyengine_core, by module name."""
    sources = {}
    for source in sorted(PACKAGE.rglob("*.py")):
        module = ".".join(source.relative_to(ROOT).with_suffix("").parts)
        sources[module.removesuffix(".__init__")] = source.read_text(encoding="utf-8")
    return sources


def deprecated_definitions() -> dict[str, ast.Call]:
    """Return each definition in policyengine_core that @deprecated marks.

    Keys are the module and qualified name where it is defined, such as
    policyengine_core.taxscales.abstract_tax_scale.AbstractTaxScale.
    """
    found: dict[str, ast.Call] = {}
    for module, source in core_sources().items():
        find_deprecated_definitions(ast.parse(source).body, module, found)
    return found


def subclasses_of(class_names: set[str], sources: dict[str, str]) -> list[str]:
    """Return each class in ``sources`` that lists one of ``class_names`` as a base.

    A base matches by its last name, so taxscales.AbstractTaxScale matches
    AbstractTaxScale. ``sources`` maps a module's name to its source.
    """
    found = []
    for module, source in sources.items():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ClassDef):
                found.extend(
                    f"{module}.{node.name} subclasses {base_name}"
                    for base in node.bases
                    if (base_name := expression_name(base)) in class_names
                )
    return sorted(found)


def passed_name(call: ast.Call) -> ast.expr | None:
    """Return what ``call`` passes as warn_deprecated's name, or None."""
    if call.args:
        return call.args[0]
    return next(
        (keyword.value for keyword in call.keywords if keyword.arg == "name"), None
    )


def warn_deprecated_calls(sources: dict[str, str]) -> tuple[set[str], list[str]]:
    """Return the names ``sources`` pass to warn_deprecated, and calls it can't read.

    Each call should pass the name as a literal string, so a test can match it
    with the record.
    """
    names: set[str] = set()
    problems = []
    for module, source in sources.items():
        for node in ast.walk(ast.parse(source)):
            if not (
                isinstance(node, ast.Call)
                and expression_name(node.func) == "warn_deprecated"
            ):
                continue
            name = passed_name(node)
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                names.add(name.value)
            else:
                problems.append(
                    f"{module}, text line {node.lineno}, passes warn_deprecated a "
                    "name that isn't a literal string"
                )
    return names, sorted(problems)


def keyword_value_name(call: ast.Call, keyword_name: str) -> str | None:
    """Return the name passed as ``keyword_name`` in ``call``, or None."""
    for keyword in call.keywords:
        if keyword.arg == keyword_name:
            value = keyword.value
            if isinstance(value, ast.Name):
                return value.id
            if isinstance(value, ast.Attribute):
                return value.attr
    return None


def test_decorated_names_warn_and_carry_the_marker():
    """A function, method, property and class each warn once, and carry the marker.

    Type checkers read ``__deprecated__``: Pyright and mypy report each use
    of a name that carries it.
    """

    class Holder:
        @deprecated(EXAMPLE_MESSAGE, category=CoreDeprecationWarning)
        def old_method(self) -> int:
            return 2

        @property
        @deprecated(EXAMPLE_MESSAGE, category=CoreDeprecationWarning)
        def old_property(self) -> int:
            return 3

    @deprecated(EXAMPLE_MESSAGE, category=CoreDeprecationWarning)
    class OldClass:
        pass

    holder = Holder()
    uses = {
        "function": old_function,
        "method": holder.old_method,
        "property": lambda: holder.old_property,
        "class": OldClass,
    }
    for kind, use in uses.items():
        with pytest.warns(CoreDeprecationWarning) as caught:
            use()
        assert [str(warning.message) for warning in caught] == [EXAMPLE_MESSAGE], kind
        assert caught[0].filename == __file__, kind
    markers = [
        getattr(marked, "__deprecated__", None)
        for marked in (
            old_function,
            Holder.old_method,
            Holder.__dict__["old_property"].fget,
            OldClass,
        )
    ]
    assert markers == [EXAMPLE_MESSAGE] * 4
    assert issubclass(CoreDeprecationWarning, DeprecationWarning)


@pytest.mark.parametrize("name", RETIRED_TAX_SCALES)
def test_retired_tax_scales_warn_through_the_helper(name):
    """The two retired tax-scale classes warn with the record's message."""
    tax_scale_class = resolve(name)
    assert isinstance(tax_scale_class, type)
    assert getattr(tax_scale_class, "__deprecated__", None) == deprecation_message(name)
    with pytest.warns(CoreDeprecationWarning) as caught:
        instance = tax_scale_class()
    assert [str(warning.message) for warning in caught] == [deprecation_message(name)]
    assert type(instance) is tax_scale_class


def decorator_call_problems(path: str, decorator: ast.Call) -> list[str]:
    """Return what is wrong with the @deprecated(...) call that marks ``path``."""
    problems = []
    if not (
        decorator.args
        and isinstance(decorator.args[0], ast.Constant)
        and isinstance(decorator.args[0].value, str)
    ):
        problems.append(f"{path}'s @deprecated message is not a literal string")
    if keyword_value_name(decorator, "category") != "CoreDeprecationWarning":
        problems.append(
            f"{path}'s @deprecated doesn't pass category=CoreDeprecationWarning"
        )
    return problems


def decorator_problems(record: dict[str, DeprecatedName]) -> list[str]:
    """Return where core's @deprecated definitions and ``record`` disagree.

    Each decorator passes the message the record gives, as a literal string
    that type checkers read, with category=CoreDeprecationWarning. A record
    entry of a kind a decorator marks either resolves to a marked definition
    or names in covered_by the entry whose warning reaches its users. An
    entry without first_release records a name whose use core can't detect:
    it has no decorator.
    """
    decorators = deprecated_definitions()
    problems = []
    recorded_paths = set()
    for name, entry in record.items():
        if entry.kind not in DECORATED_KINDS or entry.covered_by is not None:
            continue
        definition = definition_of(resolve(name))
        path = defining_path(definition)
        recorded_paths.add(path)
        if entry.first_release is None:
            if path in decorators:
                problems.append(
                    f"{path} is marked @deprecated, but its entry {name} has no "
                    'first_release: write first_release = "next"'
                )
            continue
        if path not in decorators:
            problems.append(f"{name} is recorded, but {path} has no @deprecated")
            continue
        marker = getattr(definition, "__deprecated__", None)
        if marker != deprecation_message(name):
            problems.append(
                f"{path}'s message is {marker!r}, not the record's "
                f"{deprecation_message(name)!r}"
            )
    for path, decorator in decorators.items():
        if path not in recorded_paths:
            problems.append(
                f"{path} is marked @deprecated, but no entry in "
                "deprecated_names.toml resolves to it"
            )
        problems.extend(decorator_call_problems(path, decorator))
    return problems


def test_record_and_decorators_agree():
    """Every @deprecated in core has a record entry, with a first_release.

    Every entry of a kind a decorator marks, with a first_release and without
    covered_by, has a decorator.
    """
    record = deprecation.deprecated_names()
    assert decorator_problems(dict(record)) == []
    assert set(RETIRED_TAX_SCALES) <= set(record)


def deprecated_class_names(record: dict[str, DeprecatedName]) -> set[str]:
    """Return the last part of the name of each class ``record`` deprecates."""
    return {
        name.rpartition(".")[2]
        for name, entry in record.items()
        if entry.kind == "class" and entry.first_release is not None
    }


def warn_deprecated_problems(
    record: dict[str, DeprecatedName], sources: dict[str, str]
) -> list[str]:
    """Return where the warn_deprecated calls in ``sources`` and ``record`` disagree.

    An entry of a kind no decorator marks, with first_release and without
    covered_by, needs a warn_deprecated call that names it as a literal
    string; an entry without first_release records a name whose use core
    can't detect, which nothing warns about.
    """
    names, problems = warn_deprecated_calls(sources)
    problems += [
        f"warn_deprecated is passed {name}, which the record doesn't have"
        for name in sorted(names - set(record))
    ]
    problems += [
        f"warn_deprecated is passed {name}, whose entry has no first_release: "
        'write first_release = "next"'
        for name in sorted(names & set(record))
        if record[name].first_release is None
    ]
    problems += [
        f"{name} is recorded as a {entry.kind}, but no warn_deprecated call names it"
        for name, entry in record.items()
        if entry.kind not in DECORATED_KINDS
        and entry.first_release is not None
        and entry.covered_by is None
        and name not in names
    ]
    return problems


EXAMPLE_SOURCES = {
    "policyengine_core.example": (
        "from policyengine_core import taxscales\n"
        "from policyengine_core.taxscales import AbstractTaxScale\n"
        "\n"
        "\n"
        "class Direct(AbstractTaxScale): ...\n"
        "\n"
        "\n"
        "class Qualified(taxscales.AbstractRateTaxScale): ...\n"
        "\n"
        "\n"
        "class Unrelated(taxscales.TaxScaleLike): ...\n"
        "\n"
        "\n"
        "def build():\n"
        "    class Nested(AbstractTaxScale): ...\n"
        "\n"
        "    return Nested\n"
    ),
}


def test_the_subclass_scan_finds_each_subclass_of_a_deprecated_class():
    found = subclasses_of({"AbstractTaxScale", "AbstractRateTaxScale"}, EXAMPLE_SOURCES)
    assert found == [
        "policyengine_core.example.Direct subclasses AbstractTaxScale",
        "policyengine_core.example.Nested subclasses AbstractTaxScale",
        "policyengine_core.example.Qualified subclasses AbstractRateTaxScale",
    ]


def test_core_declares_no_subclass_of_a_deprecated_class():
    """Core may not subclass a deprecated class, which the error filter can miss.

    typing_extensions.deprecated warns when a subclass is declared, but for a
    class derived from abc.ABC, as both retired tax-scale classes are, the
    warning is attributed to the abc module, which pytest.ini's error filter
    doesn't match. So this test reads core's source instead.
    """
    record = dict(deprecation.deprecated_names())
    assert subclasses_of(deprecated_class_names(record), core_sources()) == []


WARN_SOURCES = {
    "policyengine_core.example": (
        "from policyengine_core._public_names import deprecation\n"
        "from policyengine_core._public_names.deprecation import warn_deprecated\n"
        "\n"
        "\n"
        "def read(name):\n"
        '    warn_deprecated("policyengine_core.example.OLD_CONSTANT")\n'
        "    deprecation.warn_deprecated(\n"
        '        name="policyengine_core.example.old_key", stacklevel=3\n'
        "    )\n"
        "    warn_deprecated(name)\n"
    ),
}


def test_the_warn_deprecated_scan_reads_each_literal_name():
    names, problems = warn_deprecated_calls(WARN_SOURCES)
    assert names == {
        "policyengine_core.example.OLD_CONSTANT",
        "policyengine_core.example.old_key",
    }
    assert problems == [
        (
            "policyengine_core.example, text line 10, passes warn_deprecated a "
            "name that isn't a literal string"
        )
    ]


def test_record_and_warn_deprecated_calls_agree():
    """Each name core passes to warn_deprecated is recorded, and the reverse.

    warn_deprecated raises KeyError for a name the record lacks, which would
    reach users in place of a warning. An entry of a kind no decorator marks,
    with a first_release and without covered_by, needs a warn_deprecated call
    that names it as a literal string, which this test reads.
    """
    record = dict(deprecation.deprecated_names())
    assert warn_deprecated_problems(record, core_sources()) == []


# Entries for names whose use core can't detect: nothing warns about them.
UNWARNED_ENTRIES = {
    entry.name: entry
    for entry in (
        DeprecatedName(
            name="policyengine_core.projectors.Projector",
            kind="class",
            replacement="the projections that entities give",
            first_release=None,
            covered_by=None,
        ),
        DeprecatedName(
            name="policyengine_core.model_api.DAY",
            kind="constant",
            replacement='the period string "day"',
            first_release=None,
            covered_by=None,
        ),
    )
}


def test_an_entry_without_first_release_needs_no_warning():
    """An entry without first_release records a name whose use core can't detect.

    Nothing warns about it, so neither agreement test asks for a warning, and
    core's own projectors may subclass such a class.
    """
    record = {**deprecation.deprecated_names(), **UNWARNED_ENTRIES}
    sources = core_sources()
    assert decorator_problems(record) == []
    assert warn_deprecated_problems(record, sources) == []
    assert subclasses_of(deprecated_class_names(record), sources) == []


def test_a_name_that_warns_needs_a_first_release():
    """A name that warns has first_release: next until the release writes it in.

    Without it, the record would say nothing warns, and the removal check
    would refuse the name's removal for ever.
    """
    record = dict(deprecation.deprecated_names())
    retired = record[RETIRED_TAX_SCALES[1]]
    record[retired.name] = retired._replace(first_release=None)
    assert any(
        retired.name in problem and "first_release" in problem
        for problem in decorator_problems(record)
    )
    constant = DeprecatedName(
        name="policyengine_core.example.OLD_CONSTANT",
        kind="constant",
        replacement="policyengine_core.example.NEW_CONSTANT",
        first_release=None,
        covered_by=None,
    )
    assert any(
        constant.name in problem and "first_release" in problem
        for problem in warn_deprecated_problems({constant.name: constant}, WARN_SOURCES)
    )


def test_the_decorator_scan_reads_no_alias():
    """An alias, new = deprecated(...)(old), isn't read: mark the definition."""
    source = (
        "new_name = deprecated(\n"
        '    "Use another.", category=CoreDeprecationWarning\n'
        ")(old_name)\n"
    )
    found: dict[str, ast.Call] = {}
    find_deprecated_definitions(
        ast.parse(source).body, "policyengine_core.example", found
    )
    assert found == {}


def test_the_decorator_scan_reads_a_decorator_applied_by_assignment():
    """A decorator applied as name = deprecated(...)(name) counts as @deprecated."""
    source = (
        "def dump_simulation(): ...\n"
        "\n"
        "\n"
        "dump_simulation = deprecated(\n"
        '    "Use another.", category=CoreDeprecationWarning\n'
        ")(dump_simulation)\n"
    )
    found: dict[str, ast.Call] = {}
    find_deprecated_definitions(
        ast.parse(source).body, "policyengine_core.example", found
    )
    assert list(found) == ["policyengine_core.example.dump_simulation"]
    assert decorator_name(found["policyengine_core.example.dump_simulation"]) == (
        "deprecated"
    )


def test_warn_deprecated_takes_the_message_from_the_record(monkeypatch):
    """warn_deprecated warns with the record's message, at its caller's caller."""
    entry = DeprecatedName(
        name="policyengine_core.example.OLD_CONSTANT",
        kind="constant",
        replacement="policyengine_core.example.NEW_CONSTANT",
        first_release="next",
        covered_by=None,
    )
    record = {**deprecation.deprecated_names(), entry.name: entry}
    monkeypatch.setattr(deprecation, "deprecated_names", lambda: record)

    def read_old_constant() -> int:
        warn_deprecated(entry.name)
        return 1

    call_line = current_line() + 2
    with pytest.warns(CoreDeprecationWarning) as caught:
        read_old_constant()
    assert [str(warning.message) for warning in caught] == [
        deprecation_message(entry.name)
    ]
    assert (caught[0].filename, caught[0].lineno) == (__file__, call_line)
    assert deprecation_message(entry.name) == (
        "policyengine_core.example.OLD_CONSTANT is deprecated and will be removed "
        "in a later release: use policyengine_core.example.NEW_CONSTANT instead."
    )


def test_the_message_of_a_name_with_no_replacement_says_so(monkeypatch):
    """The record writes replacement = "none" for a name that nothing replaces."""
    entry = DeprecatedName(
        name="policyengine_core.example.old_function",
        kind="function",
        replacement=NO_REPLACEMENT,
        first_release="next",
        covered_by=None,
    )
    monkeypatch.setattr(deprecation, "deprecated_names", lambda: {entry.name: entry})

    assert deprecation_message(entry.name) == (
        "policyengine_core.example.old_function is deprecated and will be removed "
        "in a later release. It has no replacement."
    )


def function_of(module: str, call: Callable[[], None]) -> Callable[[], None]:
    """Return a function of ``module``, in a file named after it, that calls ``call``.

    A warning is attributed to the module whose global names the calling
    function reads, and to the file its code was compiled from.
    """
    code = compile("call()", f"{module}.py", "exec")
    return types.FunctionType(code, {"__name__": module, "call": call})


OLD_KEY = DeprecatedName(
    name="old_key",
    kind="parameter key",
    replacement=NO_REPLACEMENT,
    first_release="next",
    covered_by=None,
)


def test_outside_core_points_at_a_caller_outside_core(monkeypatch):
    """The calls core makes, and the imports, before it warns don't count.

    A package whose name only starts with policyengine_core is outside core.
    """
    monkeypatch.setattr(
        deprecation, "deprecated_names", lambda: {OLD_KEY.name: OLD_KEY}
    )
    call: Callable[[], None] = functools.partial(
        warn_deprecated, OLD_KEY.name, outside_core=True
    )
    for module in (
        "policyengine_core.parameters.example",
        "importlib._bootstrap",
        "importlib",
        "policyengine_core",
        "policyengine_core_extension.system",
        "application",
    ):
        call = function_of(module, call)

    with pytest.warns(CoreDeprecationWarning) as caught:
        call()

    assert [
        (str(warning.message), warning.filename, warning.lineno) for warning in caught
    ] == [
        (deprecation_message(OLD_KEY.name), "policyengine_core_extension.system.py", 1)
    ]


class Calculator:
    """Stands for a simulation of a class that a country package extends."""

    def calculate(self, call: Callable[[], None]) -> None:
        """Call ``call`` from a method, outside core."""
        call()


def test_the_methods_of_an_object_are_no_callers_outside_core(monkeypatch):
    """Those of another object of its class are."""
    monkeypatch.setattr(
        deprecation, "deprecated_names", lambda: {OLD_KEY.name: OLD_KEY}
    )
    calculator, another = Calculator(), Calculator()
    warn = functools.partial(
        warn_deprecated, OLD_KEY.name, outside_core=True, methods_of=calculator
    )
    in_core = function_of("policyengine_core.simulations.example", warn)

    for called, filename in ((calculator, "application.py"), (another, __file__)):
        call = function_of("application", functools.partial(called.calculate, in_core))
        with pytest.warns(CoreDeprecationWarning) as caught:
            call()
        assert [warning.filename for warning in caught] == [filename]


def test_warn_deprecated_refuses_a_name_the_record_lacks():
    with pytest.raises(KeyError, match=r"policyengine_core\.not_recorded"):
        warn_deprecated("policyengine_core.not_recorded")


def test_core_code_that_uses_a_deprecated_name_fails_the_tests():
    """pytest.ini makes a CoreDeprecationWarning that core's own code causes an error.

    A warning is attributed to the module whose global names the calling
    function reads. Called as if from a module of policyengine_core, the
    deprecated function raises; called from a test module, it only warns.
    """
    from_core = types.FunctionType(
        call_old_function.__code__,
        {**call_old_function.__globals__, "__name__": "policyengine_core.example"},
    )
    from_tests = types.FunctionType(
        call_old_function.__code__,
        {**call_old_function.__globals__, "__name__": "tests.example"},
    )
    with pytest.raises(CoreDeprecationWarning, match="example_name is deprecated"):
        from_core()
    with warnings.catch_warnings(record=True) as caught:
        assert from_tests() == 1
    assert [warning.category for warning in caught] == [CoreDeprecationWarning]


RECORD_ENTRY = (
    "[[deprecated_name]]\n"
    'name = "policyengine_core.example.old"\n'
    'kind = "function"\n'
    'first_release = "3.50.0"\n'
    'replacement = "policyengine_core.example.new"\n'
)
SECOND_ENTRY = RECORD_ENTRY.replace(".old", ".older")


@pytest.mark.parametrize(
    ("second_entry", "problem"),
    [
        pytest.param(RECORD_ENTRY, "more than once", id="duplicate"),
        pytest.param(
            SECOND_ENTRY.replace('"function"', '"variable"'), "kind", id="unknown-kind"
        ),
        pytest.param(
            SECOND_ENTRY.replace('"3.50.0"', '"soon"'),
            "first_release",
            id="unknown-release",
        ),
        pytest.param(
            SECOND_ENTRY + 'covered_by = "policyengine_core.example.missing"\n',
            "covered_by",
            id="covered-by-a-missing-entry",
        ),
        pytest.param(
            SECOND_ENTRY.replace("replacement", "instead"),
            "replacement",
            id="no-replacement",
        ),
        pytest.param(
            SECOND_ENTRY + 'removed_in = "4.0.0"\n', "removed_in", id="unknown-key"
        ),
    ],
)
def test_the_record_refuses_a_malformed_entry(second_entry, problem):
    with pytest.raises(ValueError, match=problem):
        read_record(f"{RECORD_ENTRY}\n{second_entry}")


THIRD_ENTRY = RECORD_ENTRY.replace(".old", ".oldest")


def covered(entry: str, covered_by: str) -> str:
    """Return ``entry`` with covered_by = policyengine_core.example.<covered_by>."""
    return f'{entry}covered_by = "policyengine_core.example.{covered_by}"\n'


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            f"{covered(RECORD_ENTRY, 'older')}\n{covered(SECOND_ENTRY, 'old')}",
            id="each-other",
        ),
        pytest.param(
            f"{RECORD_ENTRY}\n{covered(SECOND_ENTRY, 'old')}\n"
            f"{covered(THIRD_ENTRY, 'older')}",
            id="chain",
        ),
    ],
)
def test_the_record_refuses_a_covered_by_that_has_one_of_its_own(text):
    """covered_by names the entry whose own warning reaches the users."""
    with pytest.raises(ValueError, match="covered_by of its own"):
        read_record(text)


def test_an_entry_without_first_release_cant_have_covered_by():
    """An entry whose users another entry's warning reaches has a first_release.

    Without it, the removal check would refuse the name's removal for ever.
    """
    unwarned = SECOND_ENTRY.replace('first_release = "3.50.0"\n', "")
    with pytest.raises(ValueError, match="but no first_release"):
        read_record(f"{RECORD_ENTRY}\n{covered(unwarned, 'old')}")


def test_a_warning_entry_cant_be_covered_by_one_that_doesnt_warn():
    unwarned = SECOND_ENTRY.replace('first_release = "3.50.0"\n', "")
    with pytest.raises(ValueError, match="no first_release"):
        read_record(f"{covered(RECORD_ENTRY, 'older')}\n{unwarned}")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            '[deprecated_name]\nname = "policyengine_core.example.old"\n',
            id="one-table",
        ),
        pytest.param(
            'deprecated_name = ["policyengine_core.example.old"]\n', id="names"
        ),
    ],
)
def test_the_record_refuses_deprecated_name_that_isnt_an_array_of_tables(text):
    with pytest.raises(ValueError, match=r"\[\[deprecated_name\]\]"):
        read_record(text)


@pytest.mark.parametrize("written", ['"next"', "'next'"])
def test_with_first_release_fills_next_in_either_quotes(written):
    text = SECOND_ENTRY.replace('"3.50.0"', written)
    assert with_first_release(text, "3.51.0") == SECOND_ENTRY.replace(
        '"3.50.0"', '"3.51.0"'
    )


def test_with_first_release_refuses_a_next_it_cant_rewrite():
    """The release fails, rather than leave an entry that says next after it."""
    text = SECOND_ENTRY.replace('"3.50.0"', '"""next"""')
    with pytest.raises(ValueError, match=r"policyengine_core\.example\.older"):
        with_first_release(text, "3.51.0")


def test_the_release_can_fill_every_unreleased_entry_of_the_record():
    filled = read_record(
        with_first_release(RECORD_FILE.read_text(encoding="utf-8"), "9.9.9")
    )
    unreleased = [
        entry.name for entry in filled.values() if entry.first_release == UNRELEASED
    ]
    assert unreleased == []


def test_the_record_reads_released_unreleased_and_covered_entries():
    text = (
        f"{RECORD_ENTRY}\n"
        "[[deprecated_name]]\n"
        'name = "policyengine_core.example.Old.attribute"\n'
        'kind = "attribute"\n'
        'first_release = "next"\n'
        'replacement = "policyengine_core.example.Old.new_attribute"\n'
        'covered_by = "policyengine_core.example.old"\n'
        "\n"
        "[[deprecated_name]]\n"
        'name = "policyengine_core.example.private_path"\n'
        'kind = "module"\n'
        'replacement = "policyengine_core.example"\n'
    )
    record = read_record(text)
    assert [
        (entry.name, entry.first_release, entry.covered_by) for entry in record.values()
    ] == [
        ("policyengine_core.example.old", "3.50.0", None),
        (
            "policyengine_core.example.Old.attribute",
            "next",
            "policyengine_core.example.old",
        ),
        ("policyengine_core.example.private_path", None, None),
    ]


def test_a_record_name_matches_the_snapshot_by_its_public_path():
    """A module's name matches as itself, and a class member as Class.member."""
    snapshot = {
        "modules": {
            "policyengine_core": ["Simulation", "old_function"],
            "policyengine_core.model_api": ["where"],
        },
        "classes": {"Simulation": ["calculate", "derivative"]},
    }
    names = {
        "policyengine_core.old_function": "policyengine_core.old_function",
        "policyengine_core.Simulation.derivative": "Simulation.derivative",
        "policyengine_core.model_api.where": "policyengine_core.model_api.where",
        # Not public: another path to the class, a name no public module has,
        # and a member the class doesn't have.
        "policyengine_core.simulations.Simulation.derivative": None,
        "policyengine_core.taxscales.AbstractTaxScale": None,
        "policyengine_core.Simulation.calculate_add": None,
    }
    assert {name: public_form(name, snapshot) for name in names} == names
    assert still_public(names, snapshot) == [
        "policyengine_core.Simulation.derivative",
        "policyengine_core.model_api.where",
        "policyengine_core.old_function",
    ]


def test_core_deprecation_warning_is_importable_from_the_top_level():
    top_level = importlib.import_module("policyengine_core")
    assert top_level.CoreDeprecationWarning is CoreDeprecationWarning


def test_both_public_modules_export_core_deprecation_warning():
    """The top-level package and policyengine_core.country_api list it in __all__."""
    for module_name in ("policyengine_core", "policyengine_core.country_api"):
        module = importlib.import_module(module_name)
        assert "CoreDeprecationWarning" in module.__all__, module_name
        assert module.CoreDeprecationWarning is CoreDeprecationWarning, module_name


def read_snapshot() -> dict:
    """Return the snapshot of public names, public_names.json."""
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_snapshot_lists_the_recorded_names_that_are_still_public():
    """The snapshot's deprecated key lists the record's names that are still public."""
    snapshot = read_snapshot()
    record = deprecation.deprecated_names()
    assert snapshot["deprecated"] == still_public(record, snapshot), (
        "The snapshot's deprecated key differs from the record: run "
        "make public-names and commit public_names.json."
    )


def test_the_collector_lists_the_recorded_names_that_are_still_public(monkeypatch):
    """The snapshot's collector writes ``deprecated`` from the record.

    It lists, as the record writes them, a module's name and a class's member
    that a public module still holds, and leaves out a name that no public
    module holds.
    """
    record = {
        "policyengine_core.Simulation": None,
        "policyengine_core.Simulation.calculate": None,
        "policyengine_core.taxscales.AbstractTaxScale": None,
    }
    monkeypatch.setattr(deprecation, "deprecated_names", lambda: record)

    collected = public_names.collect(("policyengine_core",))

    assert collected["deprecated"] == [
        "policyengine_core.Simulation",
        "policyengine_core.Simulation.calculate",
    ]


def public_objects(snapshot: dict) -> dict[int, str]:
    """Return the identity of each public module name's object, and that name.

    Classes' members are included as <module>.<Class>.<member>, read without
    calling descriptors. The snapshot also lists attributes the class itself
    doesn't hold: those its methods set on ``self``, which only its instances
    hold, and those its body only annotates. Those are left out.
    """
    found = {}
    not_on_the_class = object()
    for module_name, names in snapshot["modules"].items():
        module = importlib.import_module(module_name)
        for name in names:
            value = getattr(module, name)
            found.setdefault(id(value), f"{module_name}.{name}")
            if isinstance(value, type):
                for member in snapshot["classes"].get(name, []):
                    attribute = inspect.getattr_static(value, member, not_on_the_class)
                    if attribute is not not_on_the_class:
                        found.setdefault(
                            id(attribute), f"{module_name}.{name}.{member}"
                        )
    return found


def test_recorded_public_names_use_their_public_path():
    """A recorded name that a public module reaches is named by its public path.

    The removal check matches names as text, so an entry under another path
    would leave the name's removal without an entry.
    """
    snapshot = read_snapshot()
    public = public_objects(snapshot)
    problems = []
    for name, entry in deprecation.deprecated_names().items():
        # A constant's value may be shared by unrelated names, so only
        # functions, classes and their members are matched by identity.
        if entry.kind not in DECORATED_KINDS:
            continue
        reached_as = public.get(id(resolve(name)))
        if reached_as is not None and public_form(name, snapshot) is None:
            problems.append(f"{name} is public as {reached_as}: name it so")
    assert problems == []
