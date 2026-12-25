"""Read a country package's Python files and resolve the names in them.

Nothing here imports the package: each file is parsed with ``ast``, and a name is
followed through assignments, imports and re-exports in the source text. A file is
parsed the first time something needs it.
"""

from __future__ import annotations

import ast
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
SYSTEM_CLASS = "CountryTaxBenefitSystem"
# What core's model_api passes on from other libraries under a name of its own. A
# formula file gets them through ``from <package>.model_api import *``.
PASSED_ON_BY_MODEL_API = {
    "Any": "typing.Any",
    "Callable": "collections.abc.Callable",
    "Dict": "typing.Dict",
    "List": "typing.List",
    "Sequence": "collections.abc.Sequence",
    "Union": "typing.Union",
    "clip": "numpy.clip",
    "np": "numpy",
    "pd": "pandas",
}
_PACKAGE_FILE = "__init__.py"
_TESTS_FOLDER = "tests"
_FORMULA_NAME = re.compile(r"formula(_\d{4}(_\d{1,2}){0,2})?")


class PackageError(Exception):
    """The folder isn't a Python package, or one of its files doesn't parse."""


@dataclass(frozen=True)
class ImportedName:
    """A name bound by an import: a module, or ``name`` from that module."""

    module: str
    name: str | None = None

    @property
    def dotted_name(self) -> str:
        """The module and the name, whatever the importing file calls it."""
        return self.module if self.name is None else f"{self.module}.{self.name}"


@dataclass(frozen=True)
class Parameter:
    """A name bound by a function's signature."""

    name: str
    position: int
    annotation: ast.expr | None = None


@dataclass(frozen=True)
class Element:
    """A name bound to a part of a value: a loop's variable, or an unpacked tuple's."""

    of: ast.expr


@dataclass(eq=False)
class Import:
    """One import of one name, with the scope whose code it is in."""

    scope: Scope
    imported: ImportedName
    bound_name: str


@dataclass(eq=False)
class Scope:
    """A module, class or function, with what it binds each of its names to."""

    module: Module
    node: ast.Module | ast.ClassDef | FunctionNode
    outer: Scope | None
    dotted_name: str
    values: dict[str, list[Value]] = field(default_factory=dict)
    inner: list[Scope] = field(default_factory=list)
    imports: list[Import] = field(default_factory=list)
    module_names: set[str] = field(default_factory=set)

    @cached_property
    def nodes(self) -> list[ast.AST]:
        """The syntax nodes that belong to this scope and to none inside it."""
        inner = {id(scope.node) for scope in self.inner}
        body = self.node.body
        waiting: list[ast.AST] = []
        waiting.extend([body] if isinstance(body, ast.expr) else reversed(body))
        found: list[ast.AST] = []
        while waiting:
            node = waiting.pop()
            if id(node) in inner:
                waiting.extend(_evaluated_outside(node))
                continue
            found.append(node)
            waiting.extend(reversed(list(ast.iter_child_nodes(node))))
        return found

    @cached_property
    def parents(self) -> dict[int, ast.AST]:
        """The node around each of the scope's nodes, by the inner node's ``id``."""
        return {
            id(child): node
            for node in self.nodes
            for child in ast.iter_child_nodes(node)
        }

    @property
    def is_function(self) -> bool:
        """Whether the scope is a function or a lambda."""
        return isinstance(self.node, FunctionNode)

    @property
    def is_class(self) -> bool:
        """Whether the scope is a class."""
        return isinstance(self.node, ast.ClassDef)

    @property
    def parameter_names(self) -> list[str]:
        """The function's parameters that a call can fill by position."""
        if not isinstance(self.node, FunctionNode):
            return []
        arguments = self.node.args
        return [argument.arg for argument in arguments.posonlyargs + arguments.args]

    @property
    def takes_arguments(self) -> bool:
        """Whether the function has any parameter at all."""
        if not isinstance(self.node, FunctionNode):
            return False
        arguments = self.node.args
        return bool(
            self.parameter_names
            or arguments.kwonlyargs
            or arguments.vararg
            or arguments.kwarg
        )

    def bind(self, name: str, value: Value) -> None:
        """Record one more value that the scope gives a name."""
        scope = self
        if name in self.module_names:
            scope = self.module.scope
        scope.values.setdefault(name, []).append(value)

    def functions_inside(self) -> Iterator[Scope]:
        """Yield the functions defined in this scope, but not in a class in it."""
        for scope in self.inner:
            if scope.is_function:
                yield scope
                yield from scope.functions_inside()

    def visible(self, name: str) -> tuple[Scope, list[Value]] | None:
        """Return the scope whose name this is, by Python's rules, and its values."""
        scope: Scope | None = self
        while scope is not None:
            if name in scope.values and (scope is self or not scope.is_class):
                return scope, scope.values[name]
            scope = scope.outer
        return None


# What a scope can bind a name to.
Value = ast.expr | Scope | ImportedName | Parameter | Element


@dataclass(eq=False)
class Module:
    """One Python file of the package."""

    name: str
    path: str
    is_package: bool
    scope: Scope = field(init=False)
    star_imports: list[str] = field(default_factory=list)
    # Names imported under ``if TYPE_CHECKING``: only annotations can use them.
    for_type_checkers: dict[str, ImportedName] = field(default_factory=dict)
    formula_values: list[tuple[ast.expr, Scope]] = field(default_factory=list)

    def absolute(self, module: str | None, level: int) -> str:
        """Return the dotted name of a module as an import statement here names it."""
        if level == 0:
            return module or ""
        parts = self.name.split(".")
        kept = parts[: len(parts) - level + (1 if self.is_package else 0)]
        return ".".join([*kept, module] if module else kept)


def is_formula_name(name: str) -> bool:
    """Whether a variable class runs the method with this name as a formula."""
    return _FORMULA_NAME.fullmatch(name) is not None


def _evaluated_outside(node: ast.AST) -> list[ast.AST]:
    """Return the parts of a definition that the code around it evaluates."""
    parts: list[ast.AST] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        parts.extend(node.decorator_list)
    if isinstance(node, ast.ClassDef):
        parts.extend([*node.bases, *node.keywords])
    if isinstance(node, FunctionNode):
        parts.extend(node.args.defaults)
        parts.extend(default for default in node.args.kw_defaults if default)
    return list(reversed(parts))


def _is_type_checking(test: ast.expr) -> bool:
    name = test.attr if isinstance(test, ast.Attribute) else getattr(test, "id", None)
    return name == "TYPE_CHECKING"


class _ModuleReader(ast.NodeVisitor):
    """Fill a module's scopes from its syntax tree."""

    def __init__(self, module: Module, tree: ast.Module) -> None:
        self.module = module
        module.scope = Scope(module, tree, None, "")
        self.scope = module.scope
        for statement in tree.body:
            self.visit(statement)

    def _inside(self, node: ast.ClassDef | FunctionNode, name: str | None) -> Scope:
        outer = self.scope
        dotted_name = outer.dotted_name
        if name is not None:
            dotted_name = f"{dotted_name}.{name}" if dotted_name else name
        scope = Scope(self.module, node, outer, dotted_name)
        outer.inner.append(scope)
        return scope

    def _read_body(self, scope: Scope, body: list[ast.stmt] | list[ast.expr]) -> None:
        outer, self.scope = self.scope, scope
        for node in body:
            self.visit(node)
        self.scope = outer

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for part in [*node.decorator_list, *node.bases, *node.keywords]:
            self.visit(part)
        scope = self._inside(node, node.name)
        self.scope.bind(node.name, scope)
        self._read_body(scope, node.body)

    def _read_function(self, node: FunctionNode, scope: Scope) -> None:
        arguments = node.args
        for default in [*arguments.defaults, *arguments.kw_defaults]:
            if default is not None:
                self.visit(default)
        named = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
        for position, argument in enumerate(named):
            parameter = Parameter(argument.arg, position, argument.annotation)
            scope.bind(argument.arg, parameter)
        for argument in (arguments.vararg, arguments.kwarg):
            if argument is not None:
                scope.bind(argument.arg, Parameter(argument.arg, -1))

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        scope = self._inside(node, node.name)
        self.scope.bind(node.name, scope)
        self._read_function(node, scope)
        for child in ast.walk(node):
            if isinstance(child, ast.Global):
                scope.module_names.update(child.names)
        self._read_body(scope, node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        scope = self._inside(node, None)
        self._read_function(node, scope)
        self._read_body(scope, [node.body])

    def visit_If(self, node: ast.If) -> None:
        """Set apart the imports that only a type checker runs."""
        if _is_type_checking(node.test):
            for statement in node.body:
                self.module.for_type_checkers.update(self._names_imported(statement))
            for statement in node.orelse:
                self.visit(statement)
        else:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for bound_name, imported in self._names_imported(node):
            if bound_name == "*":
                self.module.star_imports.append(imported.module)
            else:
                self.scope.bind(bound_name, imported)
                self.scope.imports.append(Import(self.scope, imported, bound_name))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.visit_Import(node)

    def _names_imported(self, node: ast.AST) -> Iterator[tuple[str, ImportedName]]:
        """Yield each name that an import statement binds, and what it's bound to."""
        if isinstance(node, ast.ImportFrom):
            source = self.module.absolute(node.module, node.level)
            for alias in node.names:
                yield alias.asname or alias.name, ImportedName(source, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name if alias.asname else alias.name.split(".")[0]
                yield alias.asname or name, ImportedName(name)

    def _bind_target(self, target: ast.expr, value: Value) -> None:
        if isinstance(target, ast.Name):
            self.scope.bind(target.id, value)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            whole = value.of if isinstance(value, Element) else value
            for position, part in enumerate(target.elts):
                if (
                    isinstance(value, (ast.Tuple, ast.List))
                    and len(value.elts) == len(target.elts)
                    and not isinstance(value.elts[position], ast.Starred)
                ):
                    self._bind_target(part, value.elts[position])
                elif isinstance(whole, ast.expr):
                    self._bind_target(part, Element(whole))

    def _formula_value(self, name: str | None, value: ast.expr) -> None:
        if name is not None and is_formula_name(name):
            self.module.formula_values.append((value, self.scope))

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._bind_target(target, node.value)
            if isinstance(target, ast.Name) and self.scope.is_class:
                self._formula_value(target.id, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._bind_target(node.target, node.value)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._bind_target(node.target, node.value)
        self.generic_visit(node)

    def visit_For(self, node: ast.For | ast.AsyncFor | ast.comprehension) -> None:
        self._bind_target(node.target, Element(node.iter))
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.visit_For(node)

    def visit_withitem(self, node: ast.withitem) -> None:
        if node.optional_vars is not None:
            self._bind_target(node.optional_vars, node.context_expr)
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values, strict=True):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                self._formula_value(key.value, value)
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        self._formula_value(node.arg, node.value)
        self.generic_visit(node)


@dataclass(frozen=True)
class Place:
    """An expression, or a name bound by a signature or a loop, and where it is."""

    value: ast.expr | Parameter | Element
    scope: Scope


# What an expression leads to: a class or function of the package, one of its
# modules, the dotted name of something outside it, or an expression that is
# neither a name nor a member of a module or class.
Origin = Scope | Module | str | Place


class Package:
    """The Python files of one country package, without its tests."""

    def __init__(self, folder: Path, path: str, import_name: str) -> None:
        self.import_name = import_name
        self._files = {
            _module_name(import_name, file.relative_to(folder)): file
            for file in sorted(folder.rglob("*.py"))
            # An editor's lock file can be a link that leads to no file.
            if _TESTS_FOLDER not in file.relative_to(folder).parts and file.is_file()
        }
        self._folder = folder
        self._path = path
        self._modules: dict[str, Module] = {}
        self._origins: dict[tuple[int, str], tuple[Origin, ...]] = {}

    def modules_that_mention(self, *words: str) -> Iterator[Module]:
        """Yield the modules whose text has one of these words."""
        for name, file in self._files.items():
            text = file.read_bytes()
            if any(word.encode() in text for word in words):
                yield self._read(name, text)

    def module(self, name: str) -> Module | None:
        """Return one module of the package, or None for a module outside it."""
        if name not in self._files:
            return None
        return self._modules.get(name) or self._read(
            name, self._files[name].read_bytes()
        )

    def _read(self, name: str, text: bytes) -> Module:
        if name not in self._modules:
            file = self._files[name]
            path = f"{self._path}/{file.relative_to(self._folder).as_posix()}"
            module = Module(name, path, file.name == _PACKAGE_FILE)
            try:
                _ModuleReader(module, ast.parse(text))
            except (SyntaxError, ValueError) as error:
                message = f"{path} doesn't parse: {error}"
                raise PackageError(message) from error
            except RecursionError as error:
                message = f"{path} is nested past Python's recursion limit"
                raise PackageError(message) from error
            self._modules[name] = module
        return self._modules[name]

    def member(self, module: Module, name: str) -> tuple[Origin, ...]:
        """Return what a name of a module leads to, through its star imports too."""
        key = (id(module.scope), name)
        if key not in self._origins:
            self._origins[key] = ()
            if name in module.scope.values:
                found = self._follow(module.scope.values[name], module.scope)
            else:
                found = self._member_elsewhere(module, name)
            self._origins[key] = tuple(dict.fromkeys(found))
        return self._origins[key]

    def _member_elsewhere(self, module: Module, name: str) -> Iterable[Origin]:
        source = self.star_import_of(module, name)
        if source is not None:
            return self.member(source, name)
        submodule = self.module(f"{module.name}.{name}")
        return [] if submodule is None else [submodule]

    def star_import_of(self, module: Module, name: str) -> Module | None:
        """Return the module that gives a name through ``from ... import *``, if any."""
        for source in reversed(module.star_imports):
            passed_on = self.module(source)
            if passed_on is not None and self.member(passed_on, name):
                return passed_on
        return None

    def _imported(self, imported: ImportedName) -> Iterable[Origin]:
        module = self.module(imported.module)
        if module is None:
            return [imported.dotted_name]
        return [module] if imported.name is None else self.member(module, imported.name)

    def _follow(self, values: Iterable[Value], scope: Scope) -> Iterator[Origin]:
        for value in values:
            if isinstance(value, Scope):
                yield value
            elif isinstance(value, ImportedName):
                yield from self._imported(value)
            elif isinstance(value, ast.expr):
                yield from self.origins(value, scope)
            else:
                yield Place(value, scope)

    def origins(self, expression: ast.expr, scope: Scope) -> tuple[Origin, ...]:
        """Follow a name, or a member of a module or class, to what it stands for."""
        if isinstance(expression, ast.Name):
            return self._origins_of_name(expression.id, scope)
        if isinstance(expression, ast.Attribute):
            found: list[Origin] = []
            for owner in self.origins(expression.value, scope):
                if isinstance(owner, Module):
                    found.extend(self.member(owner, expression.attr))
                elif (
                    isinstance(owner, Scope)
                    and owner.is_class
                    and expression.attr in owner.values
                ):
                    found.extend(self._bound_in(owner, expression.attr))
                elif isinstance(owner, str):
                    found.append(f"{owner}.{expression.attr}")
                else:
                    found.append(Place(expression, scope))
            return tuple(dict.fromkeys(found))
        if isinstance(expression, ast.Lambda):
            return tuple(inner for inner in scope.inner if inner.node is expression)
        return (Place(expression, scope),)

    def origins_of_annotation(
        self, annotation: ast.expr, scope: Scope
    ) -> tuple[Origin, ...]:
        """Follow an annotation, also through imports that only type checkers run."""
        if isinstance(annotation, ast.Name) and scope.visible(annotation.id) is None:
            imported = scope.module.for_type_checkers.get(annotation.id)
            if imported is not None:
                return tuple(self._imported(imported))
        return self.origins(annotation, scope)

    def _origins_of_name(self, name: str, scope: Scope) -> tuple[Origin, ...]:
        visible = scope.visible(name)
        if visible is None:
            source = self.star_import_of(scope.module, name)
            if source is None:
                return (PASSED_ON_BY_MODEL_API.get(name, name),)
            return self.member(source, name)
        owner, _ = visible
        if owner is scope.module.scope:
            return self.member(scope.module, name)
        return self._bound_in(owner, name)

    def _bound_in(self, owner: Scope, name: str) -> tuple[Origin, ...]:
        """Return what a function's or a class's own name leads to."""
        key = (id(owner), name)
        if key not in self._origins:
            # A value can use the name itself: formula = replaced_class.formula.
            self._origins[key] = ()
            found = self._follow(owner.values[name], owner)
            self._origins[key] = tuple(dict.fromkeys(found))
        return self._origins[key]

    def functions(self, expression: ast.expr, scope: Scope) -> list[Scope]:
        """Return the package's functions that an expression names."""
        return [
            origin
            for origin in self.origins(expression, scope)
            if isinstance(origin, Scope) and origin.is_function
        ]


def _module_name(import_name: str, file: Path) -> str:
    parts = file.with_suffix("").parts
    if file.name == _PACKAGE_FILE:
        parts = parts[:-1]
    return ".".join([import_name, *parts])


def load_package(
    folder: Path, path: str | None = None, import_name: str | None = None
) -> Package:
    """Return the package in a folder, without importing it.

    ``path`` is what each finding's path starts with, and ``import_name`` what the
    package's own import statements call it. Both are read from the folders around it
    when left out; the base branch's copy of a package has none, so it's given them.
    """
    if not folder.is_dir():
        message = f"{folder} isn't a folder"
        raise PackageError(message)
    if import_name is None:
        import_name = package_import_name(folder)
    return Package(folder, path or folder.name, import_name)


def package_import_name(folder: Path) -> str:
    """Return the dotted name that a folder is imported by."""
    folder = folder.resolve()
    names = [folder.name]
    while (folder.parent / _PACKAGE_FILE).is_file():
        folder = folder.parent
        names.insert(0, folder.name)
    return ".".join(names)


class OwnSystem:
    """The names that hold the package's own system, which importing it builds.

    A module that assigns ``CountryTaxBenefitSystem()`` outside any function holds the
    package's unreformed system. Its other names count too, except a class, which the
    rule on branches covers, and a function that takes arguments. Any module that
    imports one of these names, or assigns a part of one, passes it on.
    """

    def __init__(self, package: Package) -> None:
        self._package = package
        self._modules = {
            module.scope
            for module in package.modules_that_mention(SYSTEM_CLASS)
            if any(
                _builds_system(value)
                for values in module.scope.values.values()
                for value in values
            )
        }

    def holds(self, origin: Origin) -> bool:
        """Whether a name that leads to ``origin`` leads to the package's own system."""
        return self._holds(origin, set())

    def _holds(self, origin: Origin, followed: set[Origin]) -> bool:
        if origin in followed:
            return False
        followed.add(origin)
        if isinstance(origin, Scope):
            return (
                origin.is_function
                and origin.outer in self._modules
                and not origin.takes_arguments
            )
        if not isinstance(origin, Place) or origin.scope.outer is not None:
            return False
        if origin.scope in self._modules:
            return True
        root = origin.value
        while isinstance(root, (ast.Attribute, ast.Subscript, ast.Call)):
            root = root.func if isinstance(root, ast.Call) else root.value
        return isinstance(root, ast.Name) and any(
            self._holds(source, followed)
            for source in self._package.origins(root, origin.scope)
        )

    def holds_import(self, imported: ImportedName) -> bool:
        """Whether an import gives a name that holds the package's own system."""
        module = self._package.module(imported.module)
        if module is None or imported.name is None:
            return False
        return any(map(self.holds, self._package.member(module, imported.name)))


def _builds_system(value: Value) -> bool:
    if not isinstance(value, ast.Call):
        return False
    name = getattr(value.func, "attr", None) or getattr(value.func, "id", None)
    return name == SYSTEM_CLASS


def own_system_names(package: Package) -> OwnSystem:
    """Return the names under which the package holds its own system."""
    return OwnSystem(package)


@dataclass(eq=False)
class CallSite:
    """One call of a function of the package, and the scope whose code calls it."""

    call: ast.Call
    scope: Scope


@dataclass(eq=False)
class FormulaFunction:
    """A formula, or a function of the package that a formula reaches by name."""

    scope: Scope
    is_formula: bool
    call_sites: list[CallSite] = field(default_factory=list)


@contextmanager
def naming_the_function(scope: Scope) -> Iterator[None]:
    """Say which function's names lead further than Python's recursion limit."""
    try:
        yield
    except RecursionError as error:
        message = (
            f"{scope.module.path}: following the names in {scope.dotted_name} passes "
            "Python's recursion limit"
        )
        raise PackageError(message) from error


class FormulaCode:
    """Every function that runs when the package's formulas run."""

    def __init__(self, package: Package) -> None:
        self.package = package
        self.own_system = own_system_names(package)
        self.functions: dict[Scope, FormulaFunction] = {}
        self.formula_modules: dict[Module, None] = {}
        self._waiting: list[Scope] = []
        self._followed: set[ast.expr] = set()
        for module in package.modules_that_mention("formula"):
            for formula in self._formulas(module):
                self._reach(formula, is_formula=True)
                self.formula_modules[formula.module] = None
        while self._waiting:
            scope = self._waiting.pop()
            with naming_the_function(scope):
                self._read(scope)

    def _formulas(self, module: Module) -> Iterator[Scope]:
        waiting = [module.scope]
        while waiting:
            scope = waiting.pop()
            waiting.extend(scope.inner)
            for inner in scope.inner:
                name = getattr(inner.node, "name", "")
                if scope.is_class and inner.is_function and is_formula_name(name):
                    yield inner
        for value, scope in module.formula_values:
            yield from self._formulas_made_by(value, scope)

    def _formulas_made_by(self, value: ast.expr, scope: Scope) -> Iterator[Scope]:
        """Yield the function that a value is, or the one that its call returns."""
        if isinstance(value, ast.Call):
            if value in self._followed:
                return
            self._followed.add(value)
            for maker in self.package.functions(value.func, scope):
                for node in maker.nodes:
                    if isinstance(node, ast.Return) and node.value is not None:
                        yield from self._formulas_made_by(node.value, maker)
        else:
            yield from self.package.functions(value, scope)

    def _reach(self, scope: Scope, *, is_formula: bool = False) -> FormulaFunction:
        function = self.functions.get(scope)
        if function is None:
            function = FormulaFunction(scope, is_formula)
            self.functions[scope] = function
            self._waiting.append(scope)
        function.is_formula = function.is_formula or is_formula
        return function

    def _read(self, scope: Scope) -> None:
        for inner in scope.inner:
            if inner.is_function:
                self._reach(inner)
        for node in scope.nodes:
            if isinstance(node, ast.Call):
                for called in self._formula_helpers(node.func, scope):
                    self._reach(called).call_sites.append(CallSite(node, scope))
            elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(
                node.ctx, ast.Load
            ):
                self._read_name(node, scope)

    def _read_name(self, expression: ast.expr, scope: Scope) -> None:
        """Reach the functions that a name stands for, or that its value holds.

        A module can keep its helpers in a dictionary, or one with some of its
        arguments filled in. A function that the module calls for the value itself
        runs when the module is imported, not in a formula.
        """
        for named in self._formula_helpers(expression, scope):
            self._reach(named)
        for origin in self.package.origins(expression, scope):
            if (
                isinstance(origin, Place)
                and origin.scope.outer is None
                and isinstance(origin.value, ast.expr)
                and origin.value not in self._followed
                and not self.own_system.holds(origin)
            ):
                self._followed.add(origin.value)
                parts = list(ast.walk(origin.value))
                called = {part.func for part in parts if isinstance(part, ast.Call)}
                for part in parts:
                    if (
                        isinstance(part, (ast.Name, ast.Attribute, ast.Lambda))
                        and part not in called
                    ):
                        self._read_name(part, origin.scope)

    def _formula_helpers(self, expression: ast.expr, scope: Scope) -> Iterator[Scope]:
        """Yield the functions named, but not one that returns the package's system."""
        for function in self.package.functions(expression, scope):
            if not self.own_system.holds(function):
                yield function


def formula_code(package: Package) -> FormulaCode:
    """Return each formula of the package and each function that one reaches."""
    return FormulaCode(package)
