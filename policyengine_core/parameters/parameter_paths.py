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

from typing import TYPE_CHECKING, Any, NamedTuple, Self

from policyengine_core import parameters
from policyengine_core.errors import ParameterNotFoundError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from policyengine_core.parameters.at_instant_like import AtInstantLike
    from policyengine_core.parameters.parameter_node import ParameterNode
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

# What a path leads to: a node, a parameter, a scale or one of its brackets.
# Which one is known only once the path is read.
PathTarget = Any

# What a look-up of one name raises when the tree has nothing there.
_NOT_THERE = (AttributeError, IndexError, KeyError, TypeError, ValueError)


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
        if _find(root, old) is not None:
            yield f"The old path {old} is in the parameters."
        else:
            yield from _place_problems(root, f"The old path {old}", old)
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
        elif _find(root, current) is None:
            yield f"{target} isn't in the parameters."

    def _removed_path_problems(self, root: ParameterNode, path: str) -> Iterator[str]:
        """Return what is wrong with the removed path ``path``."""
        found = _find(root, path)
        if found is None:
            yield from _place_problems(root, f"The removed path {path}", path)
        elif not _is_folder(found):
            yield f"{path} is declared removed, but it is still in the parameters."


def _place_problems(root: ParameterNode, label: str, path: str) -> Iterator[str]:
    """Return why no read could reach the declared ``path``, missing from ``root``.

    An attribute read of a path starts in its folder, so that has to exist. It
    may be empty.
    """
    folder = path.rpartition(".")[0]
    if path.endswith("]"):
        yield f"{label} ends in a bracket, which has no name of its own."
    elif folder and not _is_folder(_find(root, folder)):
        yield (
            f"{label} is in the folder {folder}, which isn't a folder of the "
            "parameters. Keep the folder, with a README, or declare the folder's "
            "own path."
        )


def _is_folder(node: object) -> bool:
    """Return whether ``node`` has named children, and is not a scale's bracket."""
    return isinstance(node, parameters.ParameterNode) and not isinstance(
        node, parameters.ParameterScaleBracket
    )


def _join(folder: str, name: str) -> str:
    return f"{folder}.{name}" if folder else name


def _find(root: ParameterNode, path: str) -> PathTarget | None:
    """Return the node at ``path`` in the tree itself, or ``None``."""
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
    """Return the declarations on ``node`` or the nearest node above it."""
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

    ``None`` when it is not an old name, or its current path has since left the
    tree. Raises ``RemovedParameterError`` for a removed one.
    """
    if declared is None or "." in name:
        return None
    folder_path = getattr(folder, "name", None) or ""
    current = declared.aliases.current_path(folder_path, name)
    if current is None:
        return None
    found = _find(declared.root, current)
    return None if found is None else (found, _join(declared.root_path, current))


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


def _child(
    declared: _Declared | None,
    node: PathTarget,
    node_path: str,
    name: str,
) -> tuple[PathTarget, str]:
    """Return ``node``'s child ``name``, or what that old name stands for.

    With it comes the path it has now.
    """
    try:
        return node.children[name], _join(node_path, name)
    except KeyError:
        old_name = _find_declared(declared, node, name)
        if old_name is None:
            raise
        return old_name


def _bracket(
    declared: _Declared | None,
    node: PathTarget,
    node_path: str,
    path_part: str,
) -> tuple[PathTarget, str]:
    """Return what ``path_part``, such as ``rates[2]``, leads to from ``node``.

    With it comes the path it has now.
    """
    try:
        name, index = path_part.split("[")
        position = int(index[:-1])
        scale, scale_path = _child(declared, node, node_path, name)
        return scale.brackets[position], f"{scale_path}[{index}"
    except RemovedParameterError:
        raise
    except Exception as error:
        msg = "Invalid bracket syntax (should be e.g. tax.brackets[3].rate"
        raise ValueError(msg) from error


def find_descendant(start: ParameterNode, path: str) -> tuple[PathTarget, str]:
    """Return the descendant of ``start`` at ``path``, and the path it has now.

    ``path`` can be or start with an old path. The second value is ``path`` with
    the old path replaced, for a ``start`` at the top of its tree. Raises
    ``ValueError`` when nothing is there, and ``RemovedParameterError`` when the
    country removed it.
    """
    # From ``start``, not from each folder: a shallow copy of a tree's top node
    # shares its folders, whose ``parent`` is the original.
    declared = _declared_above(start)
    node: PathTarget = start
    node_path = ""
    for path_part in path.split("."):
        step = _bracket if "[" in path_part else _child
        try:
            node, node_path = step(declared, node, node_path, path_part)
        except RemovedParameterError:
            raise
        except Exception as error:
            # The part's name without its index, if it has just one.
            name = path_part.split("[")[0] if path_part.count("[") == 1 else path_part
            msg = f"Could not find the parameter {path} (failed at {name})."
            raise ValueError(msg) from error
        aliases = _declared_on(node)
        if aliases is not None:
            declared = _Declared(node, aliases, node_path)
    removed = {} if declared is None else declared.aliases.removed
    if removed and _is_folder(node) and node.name in removed:
        # A removed parameter whose path is now a folder.
        raise RemovedParameterError(node.name, removed[node.name])
    return node, node_path


def resolve_parameter_path(system: TaxBenefitSystem, path: str) -> str:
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


def check_parameter_paths(system: TaxBenefitSystem) -> None:
    """Raise ``ValueError`` if ``system``'s parameters don't fit its declared paths.

    The error names every entry of ``parameter_aliases`` and
    ``removed_parameters`` that can't work. ``TaxBenefitSystem`` checks the tree
    it builds from ``parameters_dir``. A system that calls ``load_parameters``
    itself calls this after its last build step, since a step can add a
    parameter that an old path stands for.
    """
    tree = system.parameters
    if tree is not None and tree.parameter_aliases is not None:
        tree.parameter_aliases.check(tree)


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
    through the current parameter each time and not kept: a change to that
    parameter clears the nodes at instant above it, which the old name's folder
    need not be.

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
        # In a copy, each old name's current path and value.
        self._copied: dict[str, tuple[str, Any]] = {}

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
            if name in self._copied:
                return self._copied[name]
            self._aliases.current_path(self._folder_path, name)
            return None
        if name in self._folder.children:
            # Added since at an old path: it is read in the old path's place.
            return None
        found = _find_declared(_declared_above(self._folder), self._folder, name)
        if found is None:
            return None
        parameter, current_path = found
        return current_path, parameter.get_at_instant(self._instant)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state of a copy: every old name's value, and no tree."""
        copied = self._copied
        if self._folder is not None:
            read = {
                name: self.read(name)
                for name in self._aliases.names_in(self._folder_path)
            }
            copied = {name: found for name, found in read.items() if found is not None}
        return {**self.__dict__, "_folder": None, "_copied": copied}
