"""Write the snapshot of core's public names: make public-names.

The snapshot, ``policyengine_core/_public_names/public_names.json``, lists the
names a country package or an application can reach through core's public
modules (``PUBLIC_MODULES`` in ``policyengine_core/_public_names``), so a pull
request that adds, removes or renames one shows it in its diff. It has four
keys:

- ``modules``: for each public module, its names: its ``__all__``, which
  every public module must declare.
- ``classes``: for each class among those names that core defines, keyed by
  its name, its public members: methods, properties, class attributes,
  annotated attributes and the attributes its methods set on ``self`` (or a
  class method on ``cls``), inherited ones included. Members come from every
  base class defined in ``policyengine_core``, private bases included, and
  from no other: a member Python or another library defines, such as
  ``Enum.name``, is left out, so the file is the same on every Python
  version. The members marked ``@internal`` are left out too.
- ``core_internal``: for each of those classes that has some, its members
  marked ``@internal`` (``policyengine_core/_public_names/internal.py``),
  inherited ones included. They are for core's own use, so they aren't
  public.
- ``deprecated``: the names in the record of deprecated names
  (``policyengine_core/_public_names/deprecated_names.toml``) that the two
  other keys still list, as the record writes them, sorted
  (``recorded_names_still_public``). A pull request that deprecates a
  public name, or removes one, changes it.

A name that starts with an underscore is never public, so special methods
such as ``__call__`` are left out too. Names only, without signatures.
``tests/core/test_public_names.py`` fails when the file and the code differ
(rule core.quality.public-names-snapshot).

Usage, from the root of the checkout:

    python -m scripts.public_names            # write the file
    python -m scripts.public_names --print    # print the names as JSON

Run as a module from the checkout's root, it puts the checkout first on
sys.path, so it reads this checkout's core rather than another copy the
environment has installed. It stops when it runs from any other folder, or
when this script or the core it imported lives outside that folder, as they
can when PYTHONSAFEPATH keeps the working directory off sys.path.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import policyengine_core
from policyengine_core._public_names import PUBLIC_MODULES, PUBLIC_NAMES_FILE

if TYPE_CHECKING:
    import types
    from collections.abc import Mapping

CORE_PACKAGE = "policyengine_core"
REGENERATE_COMMAND = "make public-names"
# The checkout this script is in, whose core it must read.
CHECKOUT = Path(__file__).resolve().parents[1]


def in_package(module_name: str | None, package: str = CORE_PACKAGE) -> bool:
    """Say whether a module name is ``package`` or one of its submodules."""
    if not module_name:
        return False
    return module_name == package or module_name.startswith(f"{package}.")


def module_names(module: types.ModuleType) -> list[str]:
    """Return a public module's names: its ``__all__``, sorted.

    Raise ``ValueError`` for a module that doesn't declare ``__all__``: a
    public module lists the names it exports there, so that a name it only
    imports for its own use isn't public.
    """
    declared = getattr(module, "__all__", None)
    if declared is None:
        message = (
            f"{module.__name__} must declare __all__, since it is a public module."
        )
        raise ValueError(message)
    return sorted(set(declared))


def _class_node(cls: type) -> ast.ClassDef | None:
    """Return the parsed body of ``cls``, or None when its source can't be read.

    A class made at run time, such as with ``type()``, has no source.
    """
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent(source))
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            return node
    return None


def _first_parameter(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Return the name of a method's first parameter (``self`` or ``cls``).

    None for a static method, which has neither.
    """
    for decorator in function.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "staticmethod":
            return None
    parameters = function.args.posonlyargs + function.args.args
    return parameters[0].arg if parameters else None


def _assigned_targets(node: ast.AST) -> list[ast.expr]:
    """Return what an assignment, loop or ``with`` statement assigns to."""
    if isinstance(node, ast.Assign):
        return list(node.targets)
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
        return [node.target]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [item.optional_vars for item in node.items if item.optional_vars]
    return []


def _setattr_name(node: ast.AST, owner: str) -> str | None:
    """Return the name a ``setattr(owner, "<name>", ...)`` call sets, if it is one."""
    match node:
        case ast.Call(
            func=ast.Name(id="setattr"),
            args=[ast.Name(id=target), ast.Constant(value=str() as name), *_],
        ) if target == owner:
            return name
    return None


def _owner_attributes(node: ast.AST, owner: str) -> list[str]:
    """Return the names of the ``owner.<name>`` attributes a node sets."""
    set_by_call = _setattr_name(node, owner)
    if set_by_call is not None:
        return [set_by_call]
    names = []
    pending = _assigned_targets(node)
    while pending:
        target = pending.pop()
        if isinstance(target, (ast.Tuple, ast.List)):
            pending.extend(target.elts)
        elif isinstance(target, ast.Starred):
            pending.append(target.value)
        elif (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == owner
        ):
            names.append(target.attr)
    return names


def _names_in_source(cls: type) -> set[str]:
    """Return the names ``cls``'s own source declares beyond its ``__dict__``.

    The attributes its methods set on ``self``, or a class method on ``cls``,
    and the names its body annotates. The source is read rather than the
    class's ``__annotations__``, which Python 3.14 no longer keeps in the
    class's ``__dict__``.
    """
    class_node = _class_node(cls)
    if class_node is None:
        return set()
    names: set[str] = set()
    for statement in class_node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            names.add(statement.target.id)
        if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        owner = _first_parameter(statement)
        if owner is None:
            continue
        for node in ast.walk(statement):
            names.update(_owner_attributes(node, owner))
    return names


def class_members(cls: type, package: str = CORE_PACKAGE) -> list[str]:
    """Return a class's public members, sorted.

    Its methods, properties, class attributes and annotated attributes, and
    the attributes its methods set on ``self``, from every class in its
    method resolution order that ``package`` defines, private ones included,
    and from no other. Names that start with an underscore are left out.
    """
    names: set[str] = set()
    for base in cls.__mro__:
        if in_package(base.__module__, package):
            names.update(vars(base))
            names.update(_names_in_source(base))
    return sorted(name for name in names if not name.startswith("_"))


def split_members(
    classes: Mapping[str, type], package: str = CORE_PACKAGE
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return the classes' public members, and those marked ``@internal``.

    Each is keyed by the class's name. Every class has an entry in the first, and
    a class with a marked member has one in the second. Python finds a member in
    the first class that has it, so a method that replaces a marked one has the
    mark only if it carries it too. The marker's module is imported here, as
    ``recorded_names_still_public`` imports the record's.
    """
    marker = importlib.import_module("policyengine_core._public_names.internal")
    public: dict[str, list[str]] = {}
    core_internal: dict[str, list[str]] = {}
    for class_name, cls in sorted(classes.items()):
        members = class_members(cls, package)
        marked = [
            name
            for name in members
            if marker.is_internal(inspect.getattr_static(cls, name, None))
        ]
        public[class_name] = [name for name in members if name not in marked]
        if marked:
            core_internal[class_name] = marked
    return public, core_internal


def refuse_marks_on_public_names(
    public: Mapping[str, list[str]], core_internal: Mapping[str, list[str]]
) -> None:
    """Raise ``ValueError`` if a marked member's name is another class's public one.

    ``check-usage`` can't always tell which class an object has, and then goes by
    the member's name, so another package's use of the public one could be
    reported as a use of the marked one.
    """
    for class_name, marked in core_internal.items():
        for name in marked:
            holders = [f"{each}.{name}" for each in public if name in public[each]]
            if holders:
                message = (
                    f"{class_name}.{name} is marked @internal, but "
                    f"{', '.join(holders)} is public. Rename the marked one, or mark "
                    "both."
                )
                raise ValueError(message)


def recorded_names_still_public(public: dict) -> list[str]:
    """Return the names of the record of deprecated names that ``public`` holds.

    ``public`` holds a snapshot's ``modules`` and ``classes``. The record's
    modules are imported here, when the names are collected, rather than when
    the script loads, so that main can first say when the process imported
    another copy of core: one older than the record lacks them.
    """
    deprecation = importlib.import_module("policyengine_core._public_names.deprecation")
    deprecated_names = importlib.import_module(
        "policyengine_core._public_names.deprecated_names"
    )
    return deprecated_names.still_public(deprecation.deprecated_names(), public)


def collect(modules: tuple[str, ...] = PUBLIC_MODULES) -> dict:
    """Import the public modules and return their names and their classes' members.

    A class two modules hold under one name is listed once. Two different
    classes under one name stop the collection, since the file keys classes
    by name, and so does a member marked ``@internal`` whose name another class
    has as a public one. ``deprecated`` lists the recorded deprecated names that
    the collected public names still hold.
    """
    module_entries: dict[str, list[str]] = {}
    classes: dict[str, type] = {}
    for module_name in modules:
        module = importlib.import_module(module_name)
        names = module_names(module)
        module_entries[module_name] = names
        for name in names:
            value = getattr(module, name)
            if not (isinstance(value, type) and in_package(value.__module__)):
                continue
            known = classes.setdefault(name, value)
            if known is not value:
                message = (
                    f"{module_name}.{name} is {value.__module__}."
                    f"{value.__qualname__}, but another public module's {name} "
                    f"is {known.__module__}.{known.__qualname__}."
                )
                raise ValueError(message)
    members, core_internal = split_members(classes)
    refuse_marks_on_public_names(members, core_internal)
    public = {"modules": module_entries, "classes": members}
    return {
        **public,
        "core_internal": core_internal,
        "deprecated": recorded_names_still_public(public),
    }


def to_text(names: dict) -> str:
    """Return the snapshot's text: sorted JSON, two-space indents, a final newline."""
    return json.dumps(names, indent=2, sort_keys=True) + "\n"


def write(path: Path = PUBLIC_NAMES_FILE) -> None:
    """Write the public names of the code as it is now to ``path``."""
    path.write_text(to_text(collect()), encoding="utf-8", newline="\n")


def _entry_differences(kind: str, recorded: dict, current: dict) -> list[str]:
    """Return a line for each module or class, or name in one, that differs."""
    lines = []
    for owner in sorted(set(recorded) | set(current)):
        if owner not in recorded:
            lines.append(f"added {kind}: {owner}")
            continue
        if owner not in current:
            lines.append(f"removed {kind}: {owner}")
            continue
        before = set(recorded[owner])
        after = set(current[owner])
        lines.extend(f"added: {owner}.{name}" for name in sorted(after - before))
        lines.extend(f"removed: {owner}.{name}" for name in sorted(before - after))
    return lines


def _listed_differences(kind: str, before: set[str], after: set[str]) -> list[str]:
    """Return a line for each name of a kind that only one of the snapshots lists."""
    return [
        *(f"added {kind}: {name}" for name in sorted(after - before)),
        *(f"removed {kind}: {name}" for name in sorted(before - after)),
    ]


def _member_names(classes: Mapping[str, list[str]]) -> set[str]:
    """Return each class's members as ``<class>.<member>``."""
    return {f"{owner}.{name}" for owner, names in classes.items() for name in names}


def differences(recorded: dict, current: dict) -> list[str]:
    """Return one line for each public name the two snapshots don't share.

    A module's name is written ``<module>.<name>`` and a class's member
    ``<class>.<member>``, after ``added:`` or ``removed:``. A whole module or
    class that one snapshot lacks is one ``added module:``, ``added class:``,
    ``removed module:`` or ``removed class:`` line. A member that only one
    snapshot's ``core_internal`` lists, or a recorded deprecated name that only
    one's ``deprecated`` does, is an ``added core-internal:``, ``removed
    core-internal:``, ``added deprecated:`` or ``removed deprecated:`` line.
    """
    return (
        _entry_differences(
            "module", recorded.get("modules", {}), current.get("modules", {})
        )
        + _entry_differences(
            "class", recorded.get("classes", {}), current.get("classes", {})
        )
        + _listed_differences(
            "core-internal",
            _member_names(recorded.get("core_internal", {})),
            _member_names(current.get("core_internal", {})),
        )
        + _listed_differences(
            "deprecated",
            set(recorded.get("deprecated", [])),
            set(current.get("deprecated", [])),
        )
    )


def checkout_problem() -> str | None:
    """Say why this process can't collect its checkout's names, or None.

    It must run from the root of the checkout that holds this script, and
    must have imported that checkout's core. Run from another folder, or with
    PYTHONSAFEPATH set, it can import both this script and core from another
    copy the environment has installed.
    """
    advice = (
        "Run python -m scripts.public_names from the checkout's root, without "
        f"PYTHONSAFEPATH set, or {REGENERATE_COMMAND}."
    )
    working_directory = Path.cwd().resolve()
    if working_directory != CHECKOUT:
        return (
            f"This process runs from {working_directory}, not from {CHECKOUT}, "
            "the checkout this script is in, so its names may describe other "
            f"code. {advice}"
        )
    imported = Path(policyengine_core.__file__).resolve().parent
    expected = CHECKOUT / CORE_PACKAGE
    if imported != expected:
        return (
            f"This process imported core from {imported}, not from {expected} "
            "in this script's checkout, so its names would describe other "
            f"code. {advice}"
        )
    return None


def main(arguments: list[str]) -> int:
    """Write the snapshot, or print the names with --print.

    Return 2 without collecting when ``checkout_problem`` finds a problem.
    """
    parser = argparse.ArgumentParser(
        description="Write the snapshot of core's public names."
    )
    parser.add_argument(
        "--print",
        action="store_true",
        dest="print_names",
        help="print the names as JSON instead of writing the file",
    )
    options = parser.parse_args(arguments)
    problem = checkout_problem()
    if problem is not None:
        print(problem, file=sys.stderr)
        return 2
    if options.print_names:
        sys.stdout.write(to_text(collect()))
        return 0
    write()
    print(f"Wrote {PUBLIC_NAMES_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
