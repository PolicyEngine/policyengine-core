"""Read Python files into scopes, importing and running none of them.

Each file is parsed with ``ast``. What is kept of it is what the check follows: the
names that each module, class and function binds, its imports, and the expressions
that use a member of an object. The rest of the syntax tree is let go, because a
country package has thousands of files.
"""

from __future__ import annotations

import ast
import sys
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.files import PACKAGE_FILE, SourceError
from policyengine_core.tools._usage_check.returns import returns_nothing
from policyengine_core.tools._usage_check.watched import Watched, can_have_an_entry

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

CORE_PACKAGE = "policyengine_core"
# The expressions whose meaning ``Sources`` can follow.
FOLLOWED = (
    ast.Attribute,
    ast.BoolOp,
    ast.Call,
    ast.IfExp,
    ast.Lambda,
    ast.Name,
    ast.NamedExpr,
)
# The expressions that make a new object, never one of core's.
LITERALS = (
    ast.Constant,
    ast.Dict,
    ast.DictComp,
    ast.GeneratorExp,
    ast.JoinedStr,
    ast.List,
    ast.ListComp,
    ast.Set,
    ast.SetComp,
    ast.Tuple,
)


# The functions that make a collection of another's elements.
COLLECTIONS = frozenset({"frozenset", "list", "set", "sorted", "tuple"})


def is_private(name: str) -> bool:
    """Whether a name starts with an underscore and isn't a ``__special__`` one."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


# --- what a name is bound to ------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImportedName:
    """A name bound by an import: a module, or ``name`` from that module."""

    module: str
    name: str | None = None


@dataclass(frozen=True, slots=True)
class Parameter:
    """A name bound by a function's signature."""

    name: str
    position: int | None
    annotation: ast.expr | None = None
    default: ast.expr | None = None
    # What a method's first parameter is, whatever it is called: "self" for an
    # instance and "cls" for the class.
    receiver: str | None = None


@dataclass(frozen=True, slots=True)
class Annotated:
    """A variable that an annotation gives a type."""

    annotation: ast.expr


@dataclass(frozen=True, slots=True)
class ElementOf:
    """A name bound to each of a value's elements in turn, such as a loop's."""

    values: ast.expr
    # Where the loop gives the name one part of each element, such as the first of
    # each pair, the part's position.
    position: int | None = None


@dataclass(frozen=True, slots=True)
class Literal:
    """A name bound to a new number, string, list or other literal."""


@dataclass(frozen=True, slots=True)
class Unknown:
    """A name bound in a way that isn't followed."""


@dataclass(frozen=True, slots=True)
class BoundIn:
    """A name of an outer scope that a ``global`` or ``nonlocal`` function binds."""

    function: Scope
    binding: Binding


@dataclass(frozen=True, slots=True)
class MemberUse:
    """An expression that reads, sets or deletes one member of an object."""

    expression: ast.expr
    holder: ast.expr
    # The member's name, or the expression that gives it: getattr(holder, name).
    member: str | ast.expr
    changes: bool

    @property
    def is_on_super(self) -> bool:
        """Whether the object is ``super()``."""
        return _is_super(self.holder)


class Kind(Enum):
    """What a scope belongs to."""

    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    # A lambda or a comprehension.
    EXPRESSION = "expression"


@dataclass(eq=False, slots=True)
class Scope:
    """A module, class, function, lambda or comprehension, and the names it binds."""

    module: Module
    kind: Kind
    # The dotted name of the class or function, such as ``Simulation.clone``. A
    # lambda or a comprehension has the name of what holds it, and a module none.
    name: str
    outer: Scope | None = None
    bases: list[ast.expr] = field(default_factory=list)
    bindings: dict[str, list[Binding]] = field(default_factory=dict)
    inner: list[Scope] = field(default_factory=list)
    uses: list[MemberUse] = field(default_factory=list)
    imports: list[ast.Import | ast.ImportFrom] = field(default_factory=list)
    # The names that a class body annotates without giving them a value.
    declared: list[str] = field(default_factory=list)
    # What the name of a class based on another of the same name stood for before it,
    # as in ``class Simulation(Simulation)``.
    replaced: list[Binding] = field(default_factory=list)
    # The names that a ``global`` or ``nonlocal`` statement hands to an outer scope:
    # the module's, or None for a function's that is known once the file is read.
    handed_out: dict[str, Scope | None] = field(default_factory=dict)
    # Whether it is a function that never returns a value.
    returns_nothing: bool = False

    def bind(self, name: str, binding: Binding) -> None:
        """Record one more thing that the scope binds a name to."""
        scope = self
        if name in self.handed_out:
            outside, binding = self.handed_out[name], BoundIn(self, binding)
            if outside is None:
                self.module.nonlocals.append((name, binding))
                return
            scope = outside
        scope.bindings.setdefault(name, []).append(binding)

    def open(self, kind: Kind, name: str = "", bases: Iterable[ast.expr] = ()) -> Scope:
        """Return a new scope inside this one."""
        dotted_name = ".".join(filter(None, [self.name, name]))
        inner = Scope(self.module, kind, dotted_name, self, list(bases))
        self.inner.append(inner)
        return inner

    def walk(self) -> Iterator[Scope]:
        """Yield the scope and every scope inside it."""
        yield self
        for scope in self.inner:
            yield from scope.walk()

    def lookup(self, name: str) -> tuple[list[Binding], Scope] | None:
        """Return what a name used here is bound to, and the scope that binds it."""
        searched: Scope | None = self
        while searched is not None:
            searched = searched.handed_out.get(name) or searched
            # A class's names aren't visible in its methods.
            visible = searched is self or searched.kind is not Kind.CLASS
            if visible and name in searched.bindings:
                return searched.bindings[name], searched
            searched = searched.outer
        return None

    @property
    def class_around(self) -> Scope | None:
        """The class whose method holds the scope."""
        searched: Scope | None = self
        while searched is not None:
            if searched.outer is not None and searched.outer.kind is Kind.CLASS:
                return searched.outer
            searched = searched.outer
        return None


Binding = (
    ast.expr
    | Scope
    | ImportedName
    | Parameter
    | Annotated
    | ElementOf
    | Literal
    | BoundIn
    | Unknown
)


@dataclass(eq=False, slots=True)
class Module:
    """One file, once it is read."""

    # Its full name, as an import names it.
    name: str
    # Its path as the command prints it.
    path: str
    is_package: bool
    watched: Watched = field(default_factory=Watched)
    star_imports: list[str] = field(default_factory=list)
    # What the list it last assigned to ``__all__`` holds.
    listed_names: list[ast.expr] = field(default_factory=list)
    # The names that imports bind.
    imported: set[str] = field(default_factory=set)
    # Those of them that come from core.
    imported_from_core: set[str] = field(default_factory=set)
    # In a file with a star import, the names that it can give, each with the scope
    # that reads it: every name after a star import from core, and otherwise only the
    # watched ones.
    reads: list[tuple[str, Scope]] = field(default_factory=list)
    # The calls that can have an entry, each with the scope that holds it.
    watched_calls: list[tuple[ast.Call, Scope]] = field(default_factory=list)
    # What ``nonlocal`` names are bound to, until the file is read.
    nonlocals: list[tuple[str, BoundIn]] = field(default_factory=list)
    # The calls of functions that the module defines, by the function's name, each
    # with the scope that holds it.
    calls: dict[str, list[tuple[ast.Call, Scope]]] = field(default_factory=dict)
    scope: Scope = field(init=False)

    def __post_init__(self) -> None:
        """Give the module its own scope."""
        self.scope = Scope(self, Kind.MODULE, "")

    def absolute(self, module: str | None, level: int) -> str:
        """Return the full name of the module that an import in this file names."""
        if not level:
            return module or ""
        dropped = level - 1 if self.is_package else level
        parts = self.name.split(".")
        return ".".join([*parts[: len(parts) - dropped], *filter(None, [module])])


# --- reading a file ---------------------------------------------------------


def read_module(
    name: str, file: Path, printed_path: str, watched: Watched | None = None
) -> Module:
    """Parse a file and return its scopes."""
    try:
        with warnings.catch_warnings():
            # An invalid escape sequence in a string warns while the file is parsed.
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(file.read_bytes(), filename=printed_path)
    except (OSError, SyntaxError, ValueError, RecursionError) as error:
        message = f"can't read {printed_path}: {error}"
        raise SourceError(message) from error
    is_package = file.name == PACKAGE_FILE
    module = Module(name, printed_path, is_package, watched or Watched())
    waiting: _Nodes = [(tree, module.scope)]
    while waiting:
        node, scope = waiting.pop()
        read = _READERS.get(type(node), _children)
        waiting.extend(reversed(read(node, scope)))
    for outer_name, binding in module.nonlocals:
        _bind_outside(outer_name, binding)
    # Only calls of the module's own functions tell what a parameter is.
    own_functions = {
        scope.name.rpartition(".")[2]
        for scope in module.scope.walk()
        if scope.kind is Kind.FUNCTION
    }
    module.calls = {
        name: calls for name, calls in module.calls.items() if name in own_functions
    }
    return module


# Syntax nodes still to read, each with the scope that it is in.
_Nodes = list[tuple[ast.AST, Scope]]


def _in(scope: Scope, nodes: Iterable[ast.AST | None]) -> _Nodes:
    return [(node, scope) for node in nodes if node is not None]


def _children(node: ast.AST, scope: Scope) -> _Nodes:
    return _in(scope, ast.iter_child_nodes(node))


def _read_class(node: ast.ClassDef, scope: Scope) -> _Nodes:
    outer = _with_type_parameters(node, scope)
    inner = outer.open(Kind.CLASS, node.name, node.bases)
    if any(isinstance(base, ast.Name) and base.id == node.name for base in node.bases):
        inner.replaced = scope.bindings.pop(node.name, [])
    scope.bind(node.name, inner)
    outside = _in(outer, [*node.bases, *node.keywords])
    return _in(scope, node.decorator_list) + outside + _in(inner, node.body)


def _read_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef, scope: Scope
) -> _Nodes:
    inner = scope.open(Kind.FUNCTION, node.name)
    scope.bind(node.name, inner)
    inner.returns_nothing = returns_nothing(node)
    receiver = _receiver(node) if scope.kind is Kind.CLASS else None
    outside = [*_bind_parameters(inner, node.args, receiver), node.returns]
    signature = _with_type_parameters(node, scope)
    if signature is not scope:
        inner.bindings = {**signature.bindings, **inner.bindings}
    return (
        _in(scope, node.decorator_list)
        + _in(signature, outside)
        + _in(inner, node.body)
    )


def _with_type_parameters(node: ast.AST, scope: Scope) -> Scope:
    """Return a scope with ``Item`` of ``def first[Item](items)``, or the same one."""
    names = [each.name for each in getattr(node, "type_params", ())]
    inner = scope.open(Kind.EXPRESSION) if names else scope
    for name in names:
        inner.bind(name, Unknown())
    return inner


def _read_type_alias(node: ast.TypeAlias, scope: Scope) -> _Nodes:
    _bind_target(scope, node.name, _bound(node.value))
    return _in(_with_type_parameters(node, scope), [node.value])


def _read_lambda(node: ast.Lambda, scope: Scope) -> _Nodes:
    inner = scope.open(Kind.EXPRESSION)
    outside = _bind_parameters(inner, node.args, None)
    return _in(scope, outside) + _in(inner, [node.body])


def _receiver(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Say what a method's first parameter is: an instance, the class or neither.

    A variable's formula is given a population first, and doesn't call it ``self``.
    """
    first = next(iter(node.args.posonlyargs + node.args.args), None)
    is_formula = node.name == "formula" or node.name.startswith("formula_")
    if is_formula and first is not None and first.arg != "self":
        return None
    decorators = {
        decorator.id
        for decorator in node.decorator_list
        if isinstance(decorator, ast.Name)
    }
    if "staticmethod" in decorators:
        return None
    class_methods = {"__new__", "__init_subclass__", "__class_getitem__"}
    is_class_method = "classmethod" in decorators or node.name in class_methods
    return "cls" if is_class_method else "self"


def _bind_parameters(
    scope: Scope, arguments: ast.arguments, receiver: str | None
) -> list[ast.expr | None]:
    """Bind a function's parameters, and return its annotations and defaults."""
    by_position = arguments.posonlyargs + arguments.args
    required = len(by_position) - len(arguments.defaults)
    defaults = [*[None] * required, *arguments.defaults]
    for position, (each, default) in enumerate(zip(by_position, defaults, strict=True)):
        first = receiver if position == 0 else None
        parameter = Parameter(each.arg, position, each.annotation, default, first)
        scope.bind(each.arg, parameter)
    for each, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True):
        scope.bind(each.arg, Parameter(each.arg, None, each.annotation, default))
    extra = [each for each in (arguments.vararg, arguments.kwarg) if each is not None]
    for each in extra:
        scope.bind(each.arg, Unknown())
    annotated = [*by_position, *arguments.kwonlyargs, *extra]
    return [
        *(each.annotation for each in annotated),
        *arguments.defaults,
        *arguments.kw_defaults,
    ]


def _read_comprehension(
    node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp, scope: Scope
) -> _Nodes:
    inner = scope.open(Kind.EXPRESSION)
    for generator in node.generators:
        _bind_target(inner, generator.target, _elements_of(generator.iter))
    return _children(node, inner)


def _read_import(node: ast.Import, scope: Scope) -> _Nodes:
    scope.imports.append(node)
    for alias in node.names:
        top = alias.name.partition(".")[0]
        module = alias.name if alias.asname else top
        _bind_import(scope, alias.asname or top, ImportedName(module))
    return []


def _read_import_from(node: ast.ImportFrom, scope: Scope) -> _Nodes:
    scope.imports.append(node)
    module = scope.module.absolute(node.module, node.level)
    for alias in node.names:
        if alias.name == "*":
            scope.module.star_imports.append(module)
        else:
            name = alias.asname or alias.name
            _bind_import(scope, name, ImportedName(module, alias.name))
    return []


def _bind_import(scope: Scope, name: str, source: ImportedName) -> None:
    scope.bind(name, source)
    scope.module.imported.add(name)
    if source.module.partition(".")[0] == CORE_PACKAGE:
        scope.module.imported_from_core.add(name)


def _read_name(node: ast.Name, scope: Scope) -> _Nodes:
    if isinstance(node.ctx, ast.Load):
        scope.module.reads.append((node.id, scope))
    return []


def _read_global(node: ast.Global, scope: Scope) -> _Nodes:
    if scope is not scope.module.scope:
        scope.handed_out.update(dict.fromkeys(node.names, scope.module.scope))
    return []


def _read_nonlocal(node: ast.Nonlocal, scope: Scope) -> _Nodes:
    scope.handed_out.update(dict.fromkeys(node.names))
    return []


def _bind_outside(name: str, binding: BoundIn) -> None:
    """Bind a ``nonlocal`` name in the nearest outer function that binds it too."""
    scope = binding.function.outer
    while scope is not None:
        if scope.kind is Kind.FUNCTION and name in scope.bindings:
            scope.bindings[name].append(binding)
            return
        scope = scope.outer


def _read_assignment(node: ast.Assign, scope: Scope) -> _Nodes:
    for target in node.targets:
        if isinstance(target, ast.Name) and target.id == "__all__":
            scope.module.listed_names = elements(node.value)
        _bind_target(scope, target, _bound(node.value), node.value)
    return _children(node, scope)


def _read_annotated(node: ast.AnnAssign, scope: Scope) -> _Nodes:
    if isinstance(node.target, ast.Name):
        if node.value is not None:
            if node.target.id == "__all__":
                scope.module.listed_names = elements(node.value)
            scope.bind(node.target.id, _bound(node.value))
        if scope.kind is Kind.CLASS:
            scope.declared.append(node.target.id)
        else:
            scope.bind(node.target.id, Annotated(node.annotation))
    return _children(node, scope)


def _read_walrus(node: ast.NamedExpr, scope: Scope) -> _Nodes:
    holder = scope
    while holder.kind is Kind.EXPRESSION and holder.outer is not None:
        holder = holder.outer
    _bind_target(holder, node.target, _bound(node.value))
    return _children(node, scope)


def _read_loop(node: ast.For | ast.AsyncFor, scope: Scope) -> _Nodes:
    _bind_target(scope, node.target, _elements_of(node.iter))
    return _children(node, scope)


def _read_unfollowed(
    node: ast.AugAssign | ast.withitem | ast.ExceptHandler | ast.pattern, scope: Scope
) -> _Nodes:
    """Bind a name to something that isn't followed."""
    match node:
        case ast.AugAssign(target=target) | ast.withitem(optional_vars=target):
            _bind_target(scope, target, Unknown())
        case (
            ast.ExceptHandler(name=str() as name)
            | ast.MatchAs(name=str() as name)
            | ast.MatchStar(name=str() as name)
            | ast.MatchMapping(rest=str() as name)
        ):
            scope.bind(name, Unknown())
    return _children(node, scope)


def _bound(value: ast.expr) -> Binding:
    """Return what to keep of a value that a name is bound to."""
    match value:
        case ast.Constant(value=str() as text) if is_private(text):
            return value
    if isinstance(value, FOLLOWED) or _holds_followed(value):
        return value
    return Literal() if is_literal(value) else Unknown()


def is_literal(value: ast.expr) -> bool:
    """Whether a value is a literal other than ``None``.

    A name that is given ``None`` stands for something else at another time.
    """
    is_none = isinstance(value, ast.Constant) and value.value is None
    return isinstance(value, LITERALS) and not is_none


def _elements_of(values: ast.expr) -> Binding:
    keeps = (
        isinstance(values, ast.Name)
        or owner_of_pairs(values) is not None
        or _holds_followed(values)
    )
    return ElementOf(values) if keeps else Unknown()


def _holds_followed(value: ast.expr) -> bool:
    """Whether a list or its like holds a private name's text, or a name to follow."""
    held = [*elements(value), *(value.values if isinstance(value, ast.Dict) else [])]
    parts = (each.value if isinstance(each, ast.Starred) else each for each in held)
    return any(not isinstance(_bound(each), (Literal, Unknown)) for each in parts)


def elements(value: ast.expr) -> list[ast.expr]:
    """Return what a loop over a list, tuple, set or dictionary goes through.

    ``frozenset(names)`` and ``names.keys()`` are ``(*names,)``.
    """
    match value:
        case ast.Tuple(elts=parts) | ast.List(elts=parts) | ast.Set(elts=parts):
            return parts
        case ast.Dict(keys=keys):
            return [key for key in keys if key is not None]
        case ast.Call(func=ast.Name(id=name), args=[inner]) if name in COLLECTIONS:
            return [ast.Starred(inner, ast.Load())]
        case ast.Call(func=ast.Attribute(value=inner, attr="keys"), args=[]):
            return [ast.Starred(inner, ast.Load())]
    return []


def alternatives(value: Binding) -> list[Binding]:
    """Return each value that ``one if condition else other`` or ``one or other`` gives.

    Any other value is its only one.
    """
    match value:
        case ast.IfExp(body=first, orelse=second):
            parts = [first, second]
        case ast.BoolOp(values=parts):
            pass
        case _:
            return [value]
    return [each for part in parts for each in alternatives(part)]


def owner_of_pairs(value: ast.expr) -> ast.expr | None:
    """Return the dictionary of ``dictionary.items()``."""
    match value:
        case ast.Call(func=ast.Attribute(value=dictionary, attr="items"), args=[]):
            return dictionary
    return None


def pairs(dictionary: ast.Dict) -> list[ast.expr]:
    """Return what a loop over a dictionary's ``items()`` goes through."""
    return [
        ast.Tuple([key, value], ast.Load())
        for key, value in zip(dictionary.keys, dictionary.values, strict=True)
        if key is not None
    ]


def _bind_target(
    scope: Scope,
    target: ast.expr | None,
    binding: Binding,
    value: ast.expr | None = None,
) -> None:
    """Bind the names of an assignment's target."""
    match target:
        case ast.Name(id=name):
            scope.bind(name, binding)
        case ast.Starred(value=inner):
            _bind_target(scope, inner, Unknown())
        case ast.Tuple(elts=targets) | ast.List(elts=targets):
            for position, each in enumerate(targets):
                _bind_target(scope, each, _part(binding, value, position, targets))


def _part(
    binding: Binding, value: ast.expr | None, position: int, targets: list[ast.expr]
) -> Binding:
    """Return what one name of several is bound to, as in ``first, second = value``."""
    if any(isinstance(each, ast.Starred) for each in targets):
        return Unknown()
    if isinstance(binding, ElementOf) and binding.position is None:
        return ElementOf(binding.values, position)
    values = value.elts if isinstance(value, (ast.Tuple, ast.List)) else []
    return _bound(values[position]) if len(values) == len(targets) else Unknown()


# --- uses of an object's members --------------------------------------------


def _read_attribute(node: ast.Attribute, scope: Scope) -> _Nodes:
    if isinstance(node.value, ast.Name) and node.value.id == "__all__":
        # ``__all__.extend(names)`` changes the list.
        scope.module.scope.bind(node.value.id, Unknown())
    changes = not isinstance(node.ctx, ast.Load)
    scope.uses.append(MemberUse(node, node.value, node.attr, changes))
    return _in(scope, [node.value])


def _read_call(node: ast.Call, scope: Scope) -> _Nodes:
    if can_have_an_entry(node, scope.module):
        scope.module.watched_calls.append((node, scope))
    match node:
        case ast.Call(args=[ast.Constant(value=str() as text), *_]) if text.startswith(
            f"{CORE_PACKAGE}."
        ) and _is_patch(node.func):
            owner, _, member = text.rpartition(".")
            scope.uses.append(MemberUse(node, _dotted(owner), member, changes=True))
        case ast.Call(
            func=ast.Attribute(
                value=holder,
                attr="__setattr__" | "__delattr__" | "__getattribute__" as method,
            ),
            args=[member] | [member, _],
        ) if not (isinstance(holder, ast.Name) and holder.id == "object"):
            changes = method != "__getattribute__"
            scope.uses.append(MemberUse(node, holder, member, changes))
        case ast.Call(
            func=ast.Attribute(
                value=mapping, attr="get" | "pop" | "setdefault" as method
            ),
            args=[member, *_],
        ) if holder := _owner_of_dictionary(mapping):
            use = MemberUse(node, holder, member, changes=method != "get")
            scope.uses.append(use)
        case ast.Call(func=function, args=[holder, member, *_]) if (
            called := _function_on_member(function)
        ):
            changes = called not in {"getattr", "hasattr", "__getattribute__"}
            scope.uses.append(MemberUse(node, holder, member, changes))
        case ast.Call(func=ast.Name(id=name)):
            scope.module.calls.setdefault(name, []).append((node, scope))
    return _children(node, scope)


def _function_on_member(function: ast.expr) -> str | None:
    """Return the name of a function that takes an object and a member's name.

    ``getattr`` and its like, ``object.__setattr__``, pytest's
    ``monkeypatch.setattr`` and ``unittest.mock``'s ``patch.object``.
    """
    match function:
        case ast.Name(id="getattr" | "hasattr" | "setattr" | "delattr" as name):
            return name
        case ast.Attribute(attr="setattr" | "delattr" as name):
            return name
        case ast.Attribute(
            value=ast.Name(id="object"),
            attr="__getattribute__" | "__setattr__" | "__delattr__" as name,
        ):
            return name
        case ast.Attribute(
            value=ast.Name(id="patch") | ast.Attribute(attr="patch"),
            attr="object" as name,
        ):
            return name
    return None


def _dotted(text: str) -> ast.expr:
    """Return the expression that a dotted name as text stands for."""
    first, *names = text.split(".")
    expression: ast.expr = ast.Name(first, ast.Load())
    for name in names:
        expression = ast.Attribute(expression, name, ast.Load())
    return expression


def _is_patch(function: ast.expr) -> bool:
    """Whether a function replaces what a dotted name as text stands for."""
    match function:
        case ast.Name(id="patch") | ast.Attribute(attr="patch" | "setattr" | "delattr"):
            return True
    return False


def _read_subscript(node: ast.Subscript, scope: Scope) -> _Nodes:
    if holder := _owner_of_dictionary(node.value):
        changes = not isinstance(node.ctx, ast.Load)
        scope.uses.append(MemberUse(node, holder, node.slice, changes))
    return _children(node, scope)


def _read_comparison(node: ast.Compare, scope: Scope) -> _Nodes:
    match node:
        case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[mapping]) if (
            holder := _owner_of_dictionary(mapping)
        ):
            scope.uses.append(MemberUse(node, holder, node.left, changes=False))
    return _children(node, scope)


def _owner_of_dictionary(node: ast.expr) -> ast.expr | None:
    """Return the object of ``holder.__dict__`` or ``vars(holder)``."""
    match node:
        case ast.Attribute(value=holder, attr="__dict__"):
            return holder
        case ast.Call(func=ast.Name(id="vars"), args=[holder]):
            return holder
    return None


def _is_super(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and node.func.id == "super"
    )


_READERS: dict[type[ast.AST], Callable[..., _Nodes]] = {
    ast.AnnAssign: _read_annotated,
    ast.Assign: _read_assignment,
    ast.AsyncFor: _read_loop,
    ast.AsyncFunctionDef: _read_function,
    ast.Attribute: _read_attribute,
    ast.AugAssign: _read_unfollowed,
    ast.Call: _read_call,
    ast.ClassDef: _read_class,
    ast.Compare: _read_comparison,
    ast.DictComp: _read_comprehension,
    ast.ExceptHandler: _read_unfollowed,
    ast.For: _read_loop,
    ast.FunctionDef: _read_function,
    ast.GeneratorExp: _read_comprehension,
    ast.Global: _read_global,
    ast.Import: _read_import,
    ast.ImportFrom: _read_import_from,
    ast.Lambda: _read_lambda,
    ast.ListComp: _read_comprehension,
    ast.MatchAs: _read_unfollowed,
    ast.MatchMapping: _read_unfollowed,
    ast.MatchStar: _read_unfollowed,
    ast.Name: _read_name,
    ast.NamedExpr: _read_walrus,
    ast.Nonlocal: _read_nonlocal,
    ast.SetComp: _read_comprehension,
    ast.Subscript: _read_subscript,
    ast.withitem: _read_unfollowed,
}
if sys.version_info >= (3, 12):
    _READERS[ast.TypeAlias] = _read_type_alias
