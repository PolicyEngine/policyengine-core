"""The core-code quality guard: what core's own code may not decide by, or return.

Core runs every country's model, so what differs between countries comes from
the country packages, and what differs between classes from the classes
themselves. The guard reads each tracked module under ``policyengine_core``
with ``ast``, apart from the two example packages core ships
(``country_template`` and ``extension_template``), and enforces three rules:

- ``core.quality.no-country-names`` (``country_names``): no comparison,
  membership test, ``match`` case, ``startswith`` or ``endswith`` call, or
  dictionary key holds the name of a country with a PolicyEngine package, its
  code or its package's name. Any other text may, such as a help text.
- ``core.quality.no-class-name-tests`` (``class_name_tests``): nothing is
  compared with a class's ``__name__`` or ``__qualname__``, or with text made
  from one, looked for in such text, or matched with it by ``match``,
  ``startswith`` or ``endswith``.
- ``core.quality.no-returned-exceptions`` (``returned_exceptions``): no
  function returns an exception, unless its return type is an exception class,
  as for a function that builds the error its caller raises.

A plain name stands for what the module or function that binds it assigns to
it, so ``kind = type(value).__name__`` followed by ``kind == "Enum"`` is a
class-name test. The guard follows no attribute, argument or call further than
that, and doesn't see a value looked up by a class's name, as in
``handlers[type(value).__name__]``: a tax-benefit system finds its variables by
the names of their classes.

While the class-name rule is ratcheted, its baseline file lists the tolerated
tests, one ``<module>:<function>`` per occurrence. A test the baseline doesn't
list fails, and so does a listed one that is gone, so the baseline only shrinks.

The rules: docs/engineering/skills/rules-registry.md#cores-own-code.
"""

from __future__ import annotations

import ast
import builtins
import functools
import re
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.baseline import baseline_lines
from policyengine_core.tools._rules.load import load_registry
from policyengine_core.tools._rules.model import Violation
from scripts.rules.locked_installs import tracked_files

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_NAME = "core-code"
COUNTRY_RULE = "core.quality.no-country-names"
CLASS_NAME_RULE = "core.quality.no-class-name-tests"
EXCEPTION_RULE = "core.quality.no-returned-exceptions"
GUIDE = "docs/engineering/skills/rules-registry.md#cores-own-code"

PACKAGE = "policyengine_core/"
EXAMPLE_PACKAGES = (f"{PACKAGE}country_template/", f"{PACKAGE}extension_template/")
MODULE_LEVEL = "<module>"

# The countries with a PolicyEngine package: their packages' endings, their
# codes and their names, in lowercase with underscores.
COUNTRY_NAMES = frozenset(
    {
        *("au", "aus", "australia"),
        *("ca", "can", "canada"),
        *("gb", "gbr", "uk", "united_kingdom", "great_britain"),
        *("il", "isr", "israel"),
        *("it", "ita", "italy"),
        *("ng", "nga", "nigeria"),
        *("nz", "nzl", "new_zealand"),
        *("us", "usa", "united_states"),
    }
)
# policyengine_uk, policyengine_us.variables, policyengine_us_data and so on.
_COUNTRY_PACKAGE = re.compile(
    rf"(?<![a-z0-9])policyengine_(?:{'|'.join(sorted(COUNTRY_NAMES))})(?![a-z0-9])"
)
_COMPARISONS = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)
_TEXT_TESTS = frozenset({"startswith", "endswith"})
_KEY_METHODS = frozenset({"get", "pop", "setdefault"})
_COLLECTIONS = frozenset({"frozenset", "list", "set", "sorted", "tuple"})
_CLASS_NAMES = frozenset({"__name__", "__qualname__"})
# Annotations of what has a __name__ and isn't a class.
_NOT_CLASSES = frozenset(
    {"BuiltinFunctionType", "Callable", "FunctionType", "MethodType", "ModuleType"}
)
_BUILTIN_EXCEPTIONS = frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
)

# What the three checks look at.
_CHECKED_NODES = (
    ast.Call,
    ast.Compare,
    ast.Dict,
    ast.DictComp,
    ast.Match,
    ast.MatchMapping,
    ast.MatchValue,
    ast.Return,
    ast.Subscript,
)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
Scope = ast.Module | FunctionNode | ast.ClassDef | ast.Lambda


@dataclass(frozen=True)
class Finding:
    """A piece of code that breaks one of the three rules."""

    path: str
    line: int
    # The function or class that holds it, such as Population.__call__.
    name: str
    code: str

    @property
    def entry(self) -> str:
        """The finding as a baseline entry: ``<module>:<function>``."""
        module = self.path.removesuffix(".py").removesuffix("/__init__")
        return f"{module.replace('/', '.')}:{self.name}"


@dataclass(frozen=True)
class Place:
    """A node of a module, with the functions and classes around it."""

    node: ast.AST
    name: str
    scopes: tuple[Scope, ...]


@dataclass(frozen=True)
class Binding:
    """What one function or module binds a name to."""

    values: list[ast.expr]
    annotations: list[ast.expr]


class SourceModule:
    """A parsed module, whose names the checks follow to what is assigned to them."""

    def __init__(self, path: str, text: str) -> None:
        """Parse ``text`` as the module ``path``; raise SyntaxError if it can't."""
        self.path = path
        self.tree = ast.parse(text.removeprefix("\ufeff"), filename=path)
        self._bindings: dict[Scope, dict[str, Binding]] = {}

    @functools.cached_property
    def places(self) -> list[Place]:
        """The nodes the checks look at, in the order of the source."""
        found = []
        waiting: list[tuple[ast.AST, str, tuple[Scope, ...]]] = [
            (self.tree, "", (self.tree,))
        ]
        while waiting:
            node, name, scopes = waiting.pop()
            if isinstance(node, _CHECKED_NODES):
                found.append(Place(node, name, scopes))
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                name = f"{name}.{node.name}" if name else node.name
                scopes = (*scopes, node)
            elif isinstance(node, ast.Lambda):
                scopes = (*scopes, node)
            children = [(child, name, scopes) for child in ast.iter_child_nodes(node)]
            waiting.extend(reversed(children))
        return found

    def binding(self, name: ast.Name, scopes: tuple[Scope, ...]) -> Binding:
        """Return what the innermost of ``scopes`` that binds ``name`` binds it to."""
        for scope in reversed(scopes):
            if scope not in self._bindings:
                self._bindings[scope] = _bindings(scope)
            binding = self._bindings[scope].get(name.id)
            if binding is not None:
                return binding
        return Binding([], [])

    def finding(self, place: Place, node: ast.expr | ast.stmt | ast.pattern) -> Finding:
        """Return ``node``, at ``place``, as a finding."""
        code = textwrap.shorten(ast.unparse(node), width=90, placeholder=" ...")
        return Finding(self.path, node.lineno, place.name or MODULE_LEVEL, code)


def _own_nodes(scope: Scope) -> Iterator[ast.AST]:
    """Yield a scope's nodes, without those of the functions and classes in it."""
    waiting: list[ast.AST] = [scope]
    while waiting:
        node = waiting.pop()
        yield node
        if node is scope or not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            waiting.extend(reversed(list(ast.iter_child_nodes(node))))


def _assigned(node: ast.AST) -> Iterator[tuple[str, ast.expr | None, ast.expr | None]]:
    """Yield each name that ``node`` assigns to, with the value and the annotation."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        yield node.id, None, None
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                yield target.id, node.value, None
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        yield node.target.id, node.value, node.annotation
    elif isinstance(node, ast.NamedExpr):
        yield node.target.id, node.value, None


def _received(node: ast.AST) -> Iterator[tuple[str, ast.expr | None, ast.expr | None]]:
    """Yield, as ``_assigned`` does, a parameter, a caught exception or an import."""
    if isinstance(node, ast.arg):
        yield node.arg, None, node.annotation
    elif isinstance(node, ast.ExceptHandler) and node.name is not None:
        # The caught exception, written as a call that makes one.
        yield node.name, ast.Call(ast.Name("Exception", ast.Load()), [], []), None
    elif isinstance(node, ast.Import):
        for alias in node.names:
            name = alias.asname or alias.name.split(".")[0]
            yield name, None, ast.Name("ModuleType", ast.Load())


def _bindings(scope: Scope) -> dict[str, Binding]:
    """Return what each name that ``scope`` binds is bound to, as far as it shows."""
    bound: dict[str, Binding] = {}
    for node in _own_nodes(scope):
        for name, value, annotation in (*_assigned(node), *_received(node)):
            binding = bound.setdefault(name, Binding([], []))
            if value is not None:
                binding.values.append(value)
            if annotation is not None:
                binding.annotations.append(annotation)
    return bound


def _last_name(node: ast.AST) -> str | None:
    """Return ``name`` for ``name`` and for ``a.b.name``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _alternatives(node: ast.expr) -> list[ast.expr]:
    """Return the expressions whose value ``node`` may take, itself left out."""
    if isinstance(node, ast.IfExp):
        return [node.body, node.orelse]
    if isinstance(node, ast.BoolOp):
        return node.values
    if isinstance(node, (ast.NamedExpr, ast.Starred, ast.Await)):
        return [node.value]
    return []


def _collected(node: ast.expr) -> list[ast.expr]:
    """Return the expressions of the elements a collection is written with."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return node.elts
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return [node.elt]
    if isinstance(node, ast.BinOp):
        return [node.left, node.right]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _COLLECTIONS
    ):
        return node.args[:1]
    return []


class _Texts:
    """The texts an expression at one place may hold: literals and class names."""

    def __init__(self, module: SourceModule, place: Place) -> None:
        self._module = module
        self._scopes = place.scopes

    def literals(self, node: ast.expr) -> list[str]:
        """Return the literal texts ``node`` is, or is a collection of."""
        found: list[str] = []
        waiting, followed = [node], set()
        while waiting:
            current = waiting.pop(0)
            if isinstance(current, ast.Constant):
                if isinstance(current.value, str):
                    found.append(current.value)
            elif isinstance(current, ast.Name):
                if current.id not in followed:
                    followed.add(current.id)
                    waiting.extend(self._module.binding(current, self._scopes).values)
            else:
                waiting.extend([*_alternatives(current), *_collected(current)])
        return found

    def is_class(self, node: ast.expr) -> bool:
        """Whether ``node`` is a class for certain."""
        if isinstance(node, ast.Call):
            return _last_name(node.func) == "type" and len(node.args) == 1
        if isinstance(node, ast.Attribute):
            return node.attr == "__class__"
        if not isinstance(node, ast.Name):
            return False
        binding = self._module.binding(node, self._scopes)
        return (
            node.id == "cls"
            or bool(self._annotated(binding) & {"type", "Type"})
            or any(
                self.is_class(value)
                for value in binding.values
                if not isinstance(value, ast.Name)
            )
        )

    @staticmethod
    def _annotated(binding: Binding) -> set[str | None]:
        """Return the outer names of a binding's annotations: type for type[Enum]."""
        return {
            _last_name(node.value if isinstance(node, ast.Subscript) else node)
            for node in binding.annotations
        }

    def _may_be_class(self, node: ast.expr) -> bool:
        """Whether nothing says that ``node`` is a module or a function."""
        if not isinstance(node, ast.Name):
            return True
        return not (
            self._annotated(self._module.binding(node, self._scopes)) & _NOT_CLASSES
        )

    def is_class_name(self, node: ast.expr) -> bool:
        """Whether ``node`` is a class's name, or text or a collection made from one."""
        waiting, followed = [node], set()
        while waiting:
            current = waiting.pop()
            if self._reads_class_name(current):
                return True
            if isinstance(current, ast.Name):
                if current.id not in followed:
                    followed.add(current.id)
                    waiting.extend(self._module.binding(current, self._scopes).values)
            elif isinstance(current, ast.JoinedStr):
                waiting.extend(
                    part.value
                    for part in current.values
                    if isinstance(part, ast.FormattedValue)
                )
            elif isinstance(current, ast.Subscript):
                waiting.append(current.value)
            elif isinstance(current, ast.Call) and isinstance(
                current.func, ast.Attribute
            ):
                # A method of the text, such as lower().
                waiting.append(current.func.value)
            elif isinstance(current, ast.Call) and _last_name(current.func) == "str":
                waiting.extend(current.args[:1])
            else:
                waiting.extend([*_alternatives(current), *_collected(current)])
        return False

    def _reads_class_name(self, node: ast.expr) -> bool:
        """Whether ``node`` reads a class's name from the class.

        ``value.__name__`` does unless ``value`` is known to be a module or a
        function. ``getattr(value, "__name__")``, which code uses on what may
        have no name, does only when ``value`` is certain to be a class.
        """
        if isinstance(node, ast.Attribute):
            return node.attr in _CLASS_NAMES and self._may_be_class(node.value)
        return (
            isinstance(node, ast.Call)
            and _last_name(node.func) == "getattr"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in _CLASS_NAMES
            and self.is_class(node.args[0])
        )


def _compared(node: ast.Compare) -> Iterator[tuple[ast.expr, ast.cmpop, ast.expr]]:
    """Yield each pair a comparison compares by equality or membership."""
    lefts = [node.left, *node.comparators[:-1]]
    for left, operator, right in zip(lefts, node.ops, node.comparators, strict=True):
        if isinstance(operator, _COMPARISONS):
            yield left, operator, right


def _method_call(node: ast.AST, names: frozenset[str]) -> ast.Call | None:
    """Return ``node`` if it calls a method that ``names`` holds."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in names
    ):
        return node
    return None


def names_country(text: str) -> bool:
    """Whether ``text`` is a country's name or code, or names its package."""
    plain = re.sub(r"[\s-]+", "_", text.strip().lower())
    return plain in COUNTRY_NAMES or _COUNTRY_PACKAGE.search(plain) is not None


def _deciding_expressions(node: ast.AST) -> list[ast.expr]:
    """Return the expressions of ``node`` that something is decided or found by."""
    if isinstance(node, ast.Compare):
        return [
            operand for left, _, right in _compared(node) for operand in (left, right)
        ]
    if isinstance(node, (ast.Dict, ast.MatchMapping)):
        return [key for key in node.keys if key is not None]
    if isinstance(node, ast.DictComp):
        return [node.key]
    if isinstance(node, ast.Subscript):
        return [node.slice]
    if isinstance(node, ast.MatchValue):
        return [node.value]
    call = _method_call(node, _TEXT_TESTS | _KEY_METHODS)
    return call.args[:1] if call is not None else []


def country_names(module: SourceModule) -> list[Finding]:
    """Return the code that compares with, or looks up, a country's name."""
    found = []
    for place in module.places:
        node = place.node
        texts = _Texts(module, place)
        named = any(
            names_country(text)
            for expression in _deciding_expressions(node)
            for text in texts.literals(expression)
        )
        if isinstance(node, ast.Call) and _last_name(node.func) == "dict":
            named = any(names_country(keyword.arg or "") for keyword in node.keywords)
        if named and isinstance(node, (ast.expr, ast.pattern)):
            found.append(module.finding(place, node))
    return found


def _tests_class_name(node: ast.AST, texts: _Texts) -> bool:
    """Whether ``node`` compares, searches or matches a class's name.

    A class's name looked for in a collection counts when the collection is
    written with literal texts. In any other, such as a system's variables, it
    is a key.
    """
    if isinstance(node, ast.Compare):
        return any(
            texts.is_class_name(right)
            or (
                texts.is_class_name(left)
                and (
                    isinstance(operator, (ast.Eq, ast.NotEq))
                    or bool(texts.literals(right))
                )
            )
            for left, operator, right in _compared(node)
        )
    if isinstance(node, ast.Match):
        return texts.is_class_name(node.subject)
    call = _method_call(node, _TEXT_TESTS)
    return (
        call is not None
        and isinstance(call.func, ast.Attribute)
        and texts.is_class_name(call.func.value)
    )


def class_name_tests(module: SourceModule) -> list[Finding]:
    """Return the code that decides by the name of a class."""
    found = []
    for place in module.places:
        node = place.node
        if _tests_class_name(node, _Texts(module, place)):
            shown = node.subject if isinstance(node, ast.Match) else node
            if isinstance(shown, ast.expr):
                found.append(module.finding(place, shown))
    return found


def _exception_classes(module: SourceModule) -> frozenset[str]:
    """Return the module's own classes that extend an exception class."""
    own: set[str] = set()
    for node in ast.walk(module.tree):
        if isinstance(node, ast.ClassDef) and any(
            _is_exception_class(base, own) for base in node.bases
        ):
            own.add(node.name)
    return frozenset(own)


def _is_exception_class(node: ast.expr, own: Iterable[str]) -> bool:
    """Whether ``node`` names an exception class: a built-in, one's own or an Error."""
    name = _last_name(node)
    return name is not None and (
        name in _BUILTIN_EXCEPTIONS
        or name in own
        or name.endswith(("Error", "Exception"))
    )


def _declares_exception(annotation: ast.expr | None, own: frozenset[str]) -> bool:
    """Whether a return type is an exception class, or one or None."""
    if annotation is None:
        return False
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return False
    members, waiting = [], [annotation]
    while waiting:
        member = waiting.pop()
        if isinstance(member, ast.BinOp) and isinstance(member.op, ast.BitOr):
            waiting.extend([member.left, member.right])
        elif isinstance(member, ast.Subscript) and _last_name(member.value) in {
            "Optional",
            "Union",
        }:
            inner = member.slice
            waiting.extend(inner.elts if isinstance(inner, ast.Tuple) else [inner])
        elif not (isinstance(member, ast.Constant) and member.value is None):
            members.append(member)
    return bool(members) and all(_is_exception_class(member, own) for member in members)


def _is_exception(
    module: SourceModule, place: Place, node: ast.expr, own: frozenset[str]
) -> bool:
    """Whether ``node`` may be an exception that the function makes or catches."""
    waiting, followed = [node], set()
    while waiting:
        current = waiting.pop()
        if isinstance(current, ast.Call) and _is_exception_class(current.func, own):
            return True
        if isinstance(current, ast.Name):
            if current.id not in followed:
                followed.add(current.id)
                waiting.extend(module.binding(current, place.scopes).values)
        else:
            waiting.extend(_alternatives(current))
    return False


def returned_exceptions(module: SourceModule) -> list[Finding]:
    """Return the ``return`` statements that hand back an exception."""
    own = _exception_classes(module)
    found = []
    for place in module.places:
        node = place.node
        if not (isinstance(node, ast.Return) and node.value is not None):
            continue
        function = place.scopes[-1]
        declared = function.returns if isinstance(function, FunctionNode) else None
        if not _declares_exception(declared, own) and _is_exception(
            module, place, node.value, own
        ):
            found.append(module.finding(place, node))
    return found


def _describe(finding: Finding, problem: str) -> str:
    return f"{finding.path}:{finding.line}: `{finding.code}` {problem}"


def _country_violation(finding: Finding) -> Violation:
    return Violation(
        COUNTRY_RULE,
        GUARD_NAME,
        _describe(finding, "decides by a country's name"),
        "let the country package say what differs, through an attribute, a method "
        f"or an argument that core reads from it ({GUIDE})",
    )


def _class_name_violation(finding: Finding) -> Violation:
    return Violation(
        CLASS_NAME_RULE,
        GUARD_NAME,
        _describe(finding, f"decides by a class's name, in {finding.entry}"),
        "use isinstance, or an attribute or a method that each class defines, and "
        "annotate a parameter that is a module or a function as ModuleType or "
        f"Callable ({GUIDE})",
    )


def _exception_violation(finding: Finding) -> Violation:
    return Violation(
        EXCEPTION_RULE,
        GUARD_NAME,
        _describe(finding, "returns an exception instead of raising it"),
        "raise it, or, in a function that builds the error for its caller to raise, "
        f"declare the return type, such as `-> ValueError` ({GUIDE})",
    )


def compare_class_name_tests(
    found: Iterable[Finding], baseline: Iterable[str], baseline_file: str | None
) -> list[Violation]:
    """Report class-name tests the baseline doesn't list, and listed ones now gone.

    Each baseline entry tolerates one class-name test in its function.
    """
    allowed = Counter(baseline)
    present: Counter[str] = Counter()
    violations = []
    for finding in found:
        present[finding.entry] += 1
        if present[finding.entry] > allowed[finding.entry]:
            violations.append(_class_name_violation(finding))
    for entry in sorted(allowed):
        violations.extend(
            Violation(
                CLASS_NAME_RULE,
                GUARD_NAME,
                f"baseline entry no longer applies: {entry}",
                f"remove it from {baseline_file} and lower the rule's baseline count",
            )
            for _ in range(allowed[entry] - present[entry])
        )
    return violations


def core_sources(root: Path) -> list[str]:
    """Return core's tracked modules, without its two example packages."""
    return sorted(
        path
        for path in tracked_files(root)
        if path.startswith(PACKAGE)
        and path.endswith(".py")
        and not path.startswith(EXAMPLE_PACKAGES)
    )


def run_check(root: Path = REPO_ROOT) -> list[Violation]:
    """Check core's modules under ``root``, with the baseline its registry names."""
    registry, violations = load_registry(root)
    if registry is None:
        return violations
    violations = []
    class_names = []
    for path in core_sources(root):
        text = (root / path).read_text(encoding="utf-8")
        try:
            module = SourceModule(path, text)
        except SyntaxError:
            violations.append(
                Violation(
                    None,
                    GUARD_NAME,
                    f"{path} doesn't parse, so its code can't be checked",
                    "fix the syntax error (ruff check reports it)",
                )
            )
            continue
        violations.extend(map(_country_violation, country_names(module)))
        violations.extend(map(_exception_violation, returned_exceptions(module)))
        class_names.extend(class_name_tests(module))
    rule = registry.rule(CLASS_NAME_RULE)
    baseline_file = rule.baseline.file if rule and rule.baseline else None
    listed = []
    if baseline_file is not None and (root / baseline_file).is_file():
        listed = baseline_lines((root / baseline_file).read_text(encoding="utf-8"))
    return [
        *violations,
        *compare_class_name_tests(class_names, listed, baseline_file),
    ]


def check() -> list[str]:
    """Adapter for scripts/run_quality_guards.py."""
    return [str(violation) for violation in run_check(REPO_ROOT)]
