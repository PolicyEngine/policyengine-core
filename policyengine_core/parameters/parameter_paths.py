"""Old parameter paths a country package declares, and the paths it removed.

A country's system class lists each renamed parameter's old path in
``parameter_aliases``, with its current path, and each path that is gone in
``removed_parameters``, with a message. ``TaxBenefitSystem`` puts both on the
top node of its tree, as ``ParameterAliases``. No node is added to the tree, so
nothing that walks it meets an old or a removed path.

Every look-up tries the tree first, and asks the declarations only for a name
the tree does not have. They are kept by the current path's text, never with
the parameter it leads to, so each tree and each copy of one finds its own.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, Self

from policyengine_core import parameters, tracers
from policyengine_core.errors import ParameterNotFoundError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from policyengine_core.parameters.at_instant_like import AtInstantLike
    from policyengine_core.parameters.parameter_node import ParameterNode

# What a path leads to: a node, a parameter, a scale or one of its brackets.
# Which one is known only once the path is read.
PathTarget = Any

# A path as a parameter's own ``name`` writes it: names joined by dots, and each
# bracket by its place from the start of its scale.
_WRITTEN_PART = r"[^.\[\]]+(\[(0|[1-9][0-9]*)\])?"
_WRITTEN_PATH = re.compile(rf"{_WRITTEN_PART}(\.{_WRITTEN_PART})*")

# What a look-up of one name raises when the tree has nothing there.
_NOT_THERE = (AttributeError, IndexError, KeyError, TypeError, ValueError)


class DeclaresParameterPaths(Protocol):
    """What this module reads of a ``TaxBenefitSystem``.

    ``taxbenefitsystems`` imports this package, so its class isn't imported here.
    """

    parameters: ParameterNode | None
    parameter_aliases: Mapping[str, str]
    removed_parameters: Mapping[str, str]


class RemovedParameterError(ParameterNotFoundError, ValueError):
    """Raised for a path its country removed, with the country's message.

    ``get_child`` and ``get_parameter`` raise ``ValueError`` for a path that is
    not in the tree, and an attribute read raises ``AttributeError``. This is
    both, so code that catches either catches it.
    """

    def __init__(self, name: str, message: str) -> None:
        """Store the removed path ``name`` and the country's ``message``."""
        AttributeError.__init__(
            self, f"The parameter {name} has been removed. {message}"
        )
        self.name = name
        self.message = message
        self.instant_str = None
        self.variable_name = None

    def __reduce__(self) -> tuple[type[Self], tuple[str | None, str]]:
        """Copy or pickle the error by its path and message.

        By default an exception is rebuilt from its text alone.
        """
        return type(self), (self.name, self.message)


class ParameterAliases:
    """The old and removed paths declared for one parameter tree.

    It holds text only and is never changed, so copies of a tree share it.
    """

    def __init__(self, aliases: Mapping[str, str], removed: Mapping[str, str]) -> None:
        """Store the declarations.

        :param aliases: Each old path, with the current path it stands for. That
            can be a parameter, a scale, a value of a scale's bracket, or a
            folder, whose descendants the old path reaches too.
        :param removed: Each removed path, with the message its error gives. A
            removed path can be a folder that still has children, which are read
            as before. ``get_child`` and ``get_parameter`` then raise for the
            path itself, and so does an attribute the folder doesn't have, such
            as ``update``.
        """
        self.aliases = dict(aliases)
        self.removed = dict(removed)
        self._folders = {
            path.rpartition(".")[0] for path in (*self.aliases, *self.removed)
        } | self.removed.keys()

    def has_names_in(self, folder: str) -> bool:
        """Return whether a name missing from ``folder`` can be declared here."""
        return folder in self._folders

    def names_in(self, folder: str) -> Iterator[str]:
        """Return the old names declared directly in ``folder``."""
        for path in self.aliases:
            parent, _, name = path.rpartition(".")
            if parent == folder:
                yield name

    def current_path(self, folder: str, name: str) -> str | None:
        """Return the current path of the name ``name`` missing from ``folder``.

        ``None`` when nothing is declared for it. Raises
        ``RemovedParameterError`` when it, or ``folder`` itself, was removed.
        """
        path = _join(folder, name)
        current = self.aliases.get(path)
        if current is None:
            for removed in (path, folder):
                if removed in self.removed:
                    raise RemovedParameterError(removed, self.removed[removed])
        return current

    def check(self, root: ParameterNode) -> None:
        """Raise ``ValueError`` naming every declaration that can't work in ``root``."""
        problems = [
            *(
                problem
                for old, current in self.aliases.items()
                for problem in self._alias_problems(root, old, current)
            ),
            *(
                problem
                for path in self.removed
                for problem in self._removed_path_problems(root, path)
            ),
        ]
        if problems:
            message = "The declared parameter paths don't fit the parameters:\n"
            raise ValueError(message + "\n".join(f"- {text}" for text in problems))

    def _alias_problems(
        self, root: ParameterNode, old: str, current: str
    ) -> Iterator[str]:
        """Return what is wrong with the alias ``old`` of ``current``."""
        if old in self.removed:
            yield f"{old} is declared both as an old path and as removed."
        if find_in_tree(root, old) is not None:
            yield f"The old path {old} is in the parameters."
        else:
            yield from self._place_problems(root, f"The old path {old}", old)
        target = f"The old path {old} stands for {current}, which"
        above = current.split(".")[:-1]
        if current in self.aliases:
            yield f"{target} is itself an old path. Give the current path."
        elif any(
            ".".join(above[:length]) in self.aliases
            for length in range(1, len(above) + 1)
        ):
            yield f"{target} is itself below an old path. Give the current path."
        elif current in self.removed:
            yield f"{target} is declared removed."
        elif find_in_tree(root, current) is None:
            yield f"{target} isn't in the parameters."
        elif not _WRITTEN_PATH.fullmatch(current):
            yield (
                f"{target} isn't written as the parameter's own name is. Give a "
                "bracket by its place, counted from 0, as in rates[1].threshold."
            )

    def _removed_path_problems(self, root: ParameterNode, path: str) -> Iterator[str]:
        """Return what is wrong with the removed path ``path``."""
        found = find_in_tree(root, path)
        if found is None or _is_folder(found):
            yield from self._place_problems(root, f"The removed path {path}", path)
        else:
            yield f"{path} is declared removed, but it is still in the parameters."

    def _place_problems(
        self, root: ParameterNode, label: str, path: str
    ) -> Iterator[str]:
        """Return why no read could reach the declared ``path`` of ``root``.

        An attribute read of a path starts in its folder, so that has to exist. It
        may be empty.
        """
        folder, _, name = path.rpartition(".")
        copied_tree = _copy_above(root, path)
        current_folder = self._current_folder(folder)
        if "" in path.split("."):
            yield f"{label} has an empty name in it."
        elif "[" in path:
            yield (
                f"{label} names a scale's bracket. A bracket, or a value of one, "
                "can't be an old or removed path."
            )
        elif copied_tree is not None:
            yield (
                f"{label} is in {copied_tree}, a copy of the parameters that has the "
                f"declared paths itself. Declare the path without {copied_tree}."
            )
        elif current_folder and _is_folder(find_in_tree(root, current_folder)):
            yield (
                f"{label} is in the folder {folder}, which the system declares as an "
                f"old path. Declare {current_folder}.{name} instead."
            )
        elif folder and not _is_folder(find_in_tree(root, folder)):
            yield (
                f"{label} is in the folder {folder}, which isn't a folder of the "
                "parameters. Keep the folder, with a README, or declare the folder's "
                "own path."
            )

    def _current_folder(self, folder: str) -> str | None:
        """Return the current path of ``folder``, if it is an old path or below one."""
        parts = folder.split(".")
        for length in range(len(parts), 0, -1):
            current = self.aliases.get(".".join(parts[:length]))
            if current is not None:
                return ".".join([current, *parts[length:]])
        return None


def _copy_above(root: ParameterNode, path: str) -> str | None:
    """Return the path of the copy of the tree, kept in ``root``, that has ``path``.

    ``None`` when ``path`` is not in such a copy.
    """
    parts = path.split(".")
    for length in range(1, len(parts)):
        above = ".".join(parts[:length])
        if _declared_on(find_in_tree(root, above)) is not None:
            return above
    return None


def _is_folder(node: object) -> bool:
    """Return whether ``node`` has named children, and is not a scale's bracket."""
    return isinstance(node, parameters.ParameterNode) and not isinstance(
        node, parameters.ParameterScaleBracket
    )


def _is_undated(node: object) -> bool:
    """Return whether ``node`` is in the tree itself, not in it at an instant."""
    return isinstance(node, parameters.AtInstantLike)


def _join(folder: str, name: str) -> str:
    return f"{folder}.{name}" if folder else name


def find_in_tree(root: ParameterNode, path: str) -> PathTarget | None:
    """Return the node at ``path`` in the tree itself, or ``None``.

    The declarations aren't asked, so a removed folder that is still there is found.
    """
    node: PathTarget = root
    try:
        for part in path.split("."):
            name, _, index = part.partition("[")
            node = node.children[name]
            if index:
                node = node.brackets[int(index.removesuffix("]"))]
    except _NOT_THERE:
        return None
    return node


class _Declared(NamedTuple):
    """The declarations that a look-up of an old name goes by."""

    root: ParameterNode
    """The top node of the tree they were declared for."""
    aliases: ParameterAliases
    root_path: str = ""
    """The path of ``root`` from where the look-up started. A copy of a tree kept
    in another, as policyengine-uk's current-law parameters are, has declarations
    of its own, and its old paths reach its own parameters."""


def _declared_on(node: PathTarget) -> ParameterAliases | None:
    """Return the declarations that ``node`` itself holds."""
    return getattr(node, "__dict__", {}).get("parameter_aliases")


def _declared_above(node: PathTarget | None) -> _Declared | None:
    """Return the declarations on ``node`` or the nearest node above it.

    ``node`` can be a traced formula's view of one. The view would record what
    is read through it, so the node inside it is used. ``None`` for anything
    else, such as a node at an instant, whose traced view records reads too.
    """
    if isinstance(node, tracers.TracingParameterNode):
        node = node.parameter_node
    if not _is_undated(node):
        return None
    seen = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        aliases = _declared_on(node)
        if aliases is not None:
            return _Declared(node, aliases)
        node = getattr(node, "parent", None)
    return None


def _find_declared(
    declared: _Declared | None, folder: object, name: str
) -> tuple[PathTarget, str] | None:
    """Return what the old name ``name`` of ``folder`` stands for, and its path.

    That is its path from the top of the tree it was declared for. ``None`` when
    it is not an old name, or its current path has since left the tree. Raises
    ``RemovedParameterError`` for a removed one.
    """
    if declared is None or "." in name:
        return None
    folder_path = getattr(folder, "name", None) or ""
    current = declared.aliases.current_path(folder_path, name)
    if current is None:
        return None
    found = find_in_tree(declared.root, current)
    return None if found is None else (found, current)


def find_old_name(folder: ParameterNode, name: str) -> PathTarget | None:
    """Return the parameter or node that ``name``, missing from ``folder``, stands for.

    ``None`` when nothing is declared for it. Raises ``RemovedParameterError``
    when it, or ``folder`` itself, was removed.
    """
    # A node that a copy or a pickle is still filling in has no name yet.
    if "name" not in folder.__dict__:
        return None
    found = _find_declared(_declared_above(folder), folder, name)
    return None if found is None else found[0]


def _current_path_below(
    declared: _Declared, node: PathTarget, path_part: str
) -> str | None:
    """Return the path that ``path_part``, an old name in ``node``, stands for.

    It keeps the index that ``path_part`` ends in, as in ``rates[2]``. ``None``
    when ``node`` has a child of that name, or nothing is declared for it.
    """
    children = getattr(node, "children", None)
    name, bracket, index = path_part.partition("[")
    if children is None or name in children:
        return None
    found = _find_declared(declared, node, name)
    return None if found is None else f"{found[1]}{bracket}{index}"


def _as_read_from(start: object, node: PathTarget) -> PathTarget:
    """Return ``node`` as a formula that reads it from ``start`` gets it."""
    if isinstance(start, tracers.TracingParameterNode):
        return tracers.TracingParameterNode(node, start.tracer, start.branch_name)
    return node


def _child(node: PathTarget, path_part: str) -> PathTarget:
    """Return ``node``'s child ``path_part``, such as ``main`` or ``rates[2]``."""
    if "[" not in path_part:
        return node.children[path_part]
    try:
        name, index = path_part.split("[")
        position = int(index[:-1])
        return node.children[name].brackets[position]
    except Exception as error:
        msg = "Invalid bracket syntax (should be e.g. tax.brackets[3].rate"
        raise ValueError(msg) from error


def find_descendant(start: ParameterNode, path: str) -> tuple[PathTarget, str]:
    """Return the descendant of ``start`` at ``path``, and the path it has now.

    ``path`` can be or start with an old path. The second value is ``path`` with
    the old path replaced, for a ``start`` at the top of its tree. Raises
    ``ValueError`` when nothing is there, and ``RemovedParameterError`` when the
    country removed it.

    ``start`` can be a traced formula's view of a node. A parameter reached by
    an old path is then returned as such a view, which records its reads.
    """
    # From ``start``, not from each folder: a shallow copy of a tree's top node
    # shares its folders, whose ``parent`` is the original.
    declared = _declared_above(start)
    node: PathTarget = start
    node_path = ""
    by_old_path = False
    # The parts still to read, each with the part of ``path`` it stands for.
    remaining = [(part, part) for part in path.split(".")]
    while remaining:
        path_part, given_part = remaining.pop(0)
        if declared is not None:
            current = _current_path_below(declared, node, path_part)
            if current is not None:
                # Go on from the top of the tree, by the current path. That can
                # lead into a copy of the tree, which has its own declarations.
                by_old_path = True
                node, node_path = declared.root, declared.root_path
                remaining[:0] = [(part, given_part) for part in current.split(".")]
                continue
        try:
            node = _child(node, path_part)
        except Exception as error:
            # The part's name without its index, if it has just one.
            if given_part.count("[") == 1:
                given_part = given_part.split("[")[0]
            msg = f"Could not find the parameter {path} (failed at {given_part})."
            raise ValueError(msg) from error
        node_path = _join(node_path, path_part)
        aliases = _declared_on(node)
        if aliases is not None:
            declared = _Declared(node, aliases, node_path)
    removed = {} if declared is None else declared.aliases.removed
    if removed and _is_folder(node) and node.name in removed:
        # A removed parameter whose path is now a folder.
        raise RemovedParameterError(node.name, removed[node.name])
    return (_as_read_from(start, node) if by_old_path else node), node_path


def resolve_parameter_path(system: DeclaresParameterPaths, path: str) -> str:
    """Return the current path of ``path`` in ``system``'s parameters.

    That is ``path`` with an old path the country declares replaced by the
    current one, as in a parameter below a renamed folder. A path with nothing
    to replace is returned as given, and so is one that is not in the
    parameters. Raises ``RemovedParameterError``, with the country's message,
    for a path the country removed.
    """
    if system.parameters is None:
        return path
    try:
        return find_descendant(system.parameters, path)[1]
    except RemovedParameterError:
        raise
    except ValueError:
        return path


def declare_parameter_paths(
    system: DeclaresParameterPaths, tree: ParameterNode | None
) -> None:
    """Put the paths that ``system`` declares, if any, on its parameters ``tree``.

    A tree that has declared paths keeps them. Whatever can put another tree in the
    system's place calls this, since only the tree that was loaded has them.
    """
    if tree is None or tree.parameter_aliases is not None:
        return
    if system.parameter_aliases or system.removed_parameters:
        tree.parameter_aliases = ParameterAliases(
            system.parameter_aliases, system.removed_parameters
        )


def check_parameter_paths(system: DeclaresParameterPaths) -> None:
    """Raise ``ValueError`` if ``system``'s parameters don't fit its declared paths.

    The error names every entry of ``parameter_aliases`` and
    ``removed_parameters`` that can't work. ``build_parameters`` checks the tree
    it builds from ``parameters_dir``. A system that calls ``load_parameters``
    itself calls this once its parameters are complete, since a later step can
    add a parameter that an old path stands for.
    """
    tree = system.parameters
    if tree is None:
        return
    if tree.parameter_aliases is not None:
        tree.parameter_aliases.check(tree)
    elif system.parameter_aliases or system.removed_parameters:
        msg = (
            "The system declares old or removed parameter paths, but its parameters "
            "don't have them. Load the parameters with load_parameters."
        )
        raise ValueError(msg)


def current_path_for(node: AtInstantLike, path: str) -> str:
    """Return ``path``'s current path in the tree that ``node`` is in.

    A path that is not there, or was removed, is returned as given, for the
    caller's own look-up to report.
    """
    declared = _declared_above(node)
    if declared is None:
        return path
    try:
        return find_descendant(declared.root, path)[1]
    except ValueError:
        return path


class OldNamesAtInstant:
    """The old and removed names of one folder, read at one instant.

    A node at instant asks it for a name it does not have. The value is read
    through the current parameter each time and not kept here: the parameter's own
    tree, which can be a copy kept in the folder's, says when it is out of date.

    A deep copy or a pickle takes the values the old names have then, and no
    parameter nodes, as it does for the node's children.
    """

    def __init__(
        self, folder: ParameterNode, aliases: ParameterAliases, instant: str
    ) -> None:
        """Read the names declared in ``folder`` at ``instant``."""
        self._folder: ParameterNode | None = folder
        self._folder_path = folder.name or ""
        self._aliases = aliases
        self._instant = instant
        # In a copy, each old name's current path and value, and the names of
        # the folder's children, with a value at the instant or without.
        self._copied: dict[str, tuple[str, Any]] = {}
        self._child_names: frozenset[str] = frozenset()

    @classmethod
    def of(cls, folder: ParameterNode, instant: str) -> OldNamesAtInstant | None:
        """Return the names declared in ``folder``, or ``None`` if it has none.

        Most folders have none, and their nodes at instant then hold nothing
        that would keep the parameter tree in memory.
        """
        declared = _declared_above(folder)
        if declared is None or not declared.aliases.has_names_in(folder.name or ""):
            return None
        return cls(folder, declared.aliases, instant)

    def read(self, name: str) -> tuple[str, Any] | None:
        """Return the current path of the old name ``name``, and its value.

        The value is ``None`` if the parameter has none at the instant. ``None``
        is returned for a name that is not an old one, and
        ``RemovedParameterError`` raised for a removed one.
        """
        # A key can be a string enum's member, whose ``str()`` is not its text.
        name = str.__str__(name)
        if self._folder is None:
            if name not in self._copied and name not in self._child_names:
                self._aliases.current_path(self._folder_path, name)
            return self._copied.get(name)
        if name in self._folder.children:
            # Added since at an old path: it is read in the old path's place.
            return None
        found = _find_declared(_declared_above(self._folder), self._folder, name)
        if found is None:
            return None
        parameter, current_path = found
        return current_path, parameter.get_at_instant(self._instant)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state of a copy: every old name's value, and no tree.

        An old name whose value can't be read, as at an instant that is not a
        date, is left out, so that the rest can be copied.
        """
        if self._folder is None:
            return dict(self.__dict__)
        copied = {}
        for name in self._aliases.names_in(self._folder_path):
            try:
                found = self.read(name)
            except ValueError:
                continue
            if found is not None:
                copied[name] = found
        return {
            **self.__dict__,
            "_folder": None,
            "_copied": copied,
            "_child_names": frozenset(self._folder.children),
        }
