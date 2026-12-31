"""The ``ParameterNode`` class: a node of the parameter tree, with named children."""

import copy
import functools
import os
import typing
from collections.abc import Iterable
from pathlib import Path
from typing import Any, List, SupportsIndex, Type, Union

from policyengine_core import _calculation_counts, _text_helpers, commons, parameters
from policyengine_core._public_names.deprecation import warn_deprecated
from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.data_structures import Reference
from policyengine_core.periods.instant_ import Instant
from policyengine_core.tracers import TracingParameterNodeAtInstant

from ._reform_record import RECORDS_REFORM, drop_reform_values
from ._tree_state import TreeState, hand_state_down, raise_tree_version, tree_state
from .at_instant_like import AtInstantLike
from .config import COMMON_KEYS, FILE_EXTENSIONS
from .helpers import (
    _compose_name,
    _load_yaml_file,
    _parse_child,
    _validate_parameter,
    load_parameter_file,
)
from .parameter import Parameter
from .parameter_node_at_instant import (
    ParameterNodeAtInstant,
    record_tree_version,
    recorded_tree_version,
)
from .parameter_paths import (
    ParameterAliases,
    PathTarget,
    find_descendant,
    find_old_name,
)

EXCLUDED_PARAMETER_CHILD_NAMES = ["reference", "__pycache__"]

LAW_TREE = "_law_tree"
"""The attribute, on the top node of a reformed tree, that holds the tree the
reform's changes were applied to a clone of."""

_BASELINE_COPY = "_baseline_copy"
"""The attribute that holds the copy ``ParameterNode.baseline`` made."""

# Attributes every ParameterNode sets on itself. A child with one of these
# names stays reachable through ``children`` and at-instant lookups, but is not
# set as an attribute, so it cannot replace the node's own state (for example a
# child named ``parent`` replacing the link to the holding node).
NODE_OWN_ATTRIBUTE_NAMES = frozenset(
    {
        "name",
        "children",
        "description",
        "documentation",
        "file_path",
        "metadata",
        "trace",
        "tracer",
        "branch_name",
        "_at_instant_cache",
        "parent",
        "modified",
        LAW_TREE,
        _BASELINE_COPY,
        RECORDS_REFORM,
    }
)


@functools.cache
def _names_blocked_as_child_attributes(node_class: type) -> frozenset:
    # The node's own attributes, plus the methods and class attributes of its
    # classes (including subclasses such as ParameterScaleBracket). Metaclass
    # attributes such as ABCMeta.register or type.mro are not included: they
    # are not reachable from an instance. Computed once per class.
    names = set(NODE_OWN_ATTRIBUTE_NAMES)
    for klass in node_class.__mro__:
        names.update(klass.__dict__)
    return frozenset(names)


def _can_expose_child_as_attribute(node: "ParameterNode", child_name: str) -> bool:
    return child_name not in _names_blocked_as_child_attributes(type(node))


def _check_child_type(child: object) -> None:
    if not (isinstance(child, (ParameterNode, Parameter, parameters.ParameterScale))):
        msg = (
            "child must be of type ParameterNode, Parameter, or Scale. "
            f"Instead got {type(child)}"
        )
        raise TypeError(msg)


def change_counting_nodes(parameters: object) -> tuple:
    """Return the nodes whose ``_change_count`` counts the changes under ``parameters``.

    A node's ``_change_count`` is the version of its tree, which every change to
    the tree raises, so the node at the top of the ``parent`` links counts every
    change made below it. For each child of ``parameters`` this follows
    its ``parent`` links to the top, and returns each node reached once, in
    the order of the children. That is normally just ``parameters``. But a
    shallow copy of a tree's top node (policyengine-us makes one for each
    traced simulation) shares the original's children, whose ``parent`` is
    still the original, while a child added through the copy has the copy as
    its parent. Empty when ``parameters`` has no children (or is not a
    parameter node): such a tree holds no parameter values.
    """
    children = getattr(parameters, "children", None)
    if not children:
        return ()
    counting_nodes = []
    for child in children.values():
        node = child
        visited = set()
        while getattr(node, "parent", None) is not None and id(node) not in visited:
            visited.add(id(node))
            node = node.parent
        if not any(node is counting_node for counting_node in counting_nodes):
            counting_nodes.append(node)
    return tuple(counting_nodes)


class _AtInstantCache(dict):
    """A parameter node's nodes at instant, by instant.

    Only reading the parameter node fills it. A deep copy or a pickle of it is
    empty, because a copied tree reads its own parameters. A pickle holds a
    plain ``dict``, which earlier versions of core can load, and which
    ``_get_at_instant`` replaces by one of these before it adds to it.
    """

    __slots__ = ("last_version",)

    def __init__(self, nodes: dict | None = None) -> None:
        super().__init__(nodes or {})
        # The tree's version when a node was last added.
        self.last_version: int | None = None

    def __reduce_ex__(self, protocol: SupportsIndex) -> tuple[type[dict], tuple]:
        return (dict, ())

    def __deepcopy__(self, memo: dict) -> "_AtInstantCache":
        copied = type(self)()
        memo[id(self)] = copied
        return copied

    def add(
        self, instant: Instant, node: ParameterNodeAtInstant, state: TreeState
    ) -> None:
        """Keep ``node``, and drop the nodes from before the tree last changed."""
        if self.last_version != state.version:
            # Taken in one step, as another thread can add to the dictionary.
            for held_instant, held_node in dict.copy(self).items():
                if not _is_current(held_node, state):
                    self.pop(held_instant, None)
            self.last_version = state.version
        self[instant] = node


def _is_current(node_at_instant: object, state: TreeState) -> bool:
    """Whether a cached node was made since the tree of ``state`` last changed."""
    return recorded_tree_version(node_at_instant) == (state, state.version)


def _may_still_be_current(held: object, state: TreeState) -> bool:
    """Whether what a country's own cache holds can still be given to a reader.

    Such a cache decides itself when to empty itself. It can hold nodes that
    record reads, and views core didn't make.
    """
    node_at_instant = held
    if isinstance(held, TracingParameterNodeAtInstant):
        node_at_instant = held.__dict__.get("parameter_node_at_instant")
    made_from = recorded_tree_version(node_at_instant)
    return made_from is None or made_from == (state, state.version)


def copy_without_reform(root: "ParameterNode") -> "ParameterNode":
    """Return a copy of a tree's law, without the changes a reform made to it."""
    law = root.__dict__.get(LAW_TREE, root).clone()
    law.__dict__.pop(RECORDS_REFORM, None)
    for descendant in law.get_descendants():
        if isinstance(descendant, Parameter):
            drop_reform_values(descendant)
    return law


def _is_parameter_directory(directory_name: str) -> bool:
    """Whether a subdirectory of a parameter directory can hold parameters.

    Importing a parameter directory as a regular Python package can write
    ``__pycache__`` into it, so loading that folder would make the tree depend
    on whether bytecode has been written. Hidden directories, such as
    ``.ipynb_checkpoints``, hold tool state rather than parameters.
    """
    return directory_name != "__pycache__" and not directory_name.startswith(".")


def holds_instant(parameter_node: "ParameterNode", instant: Instant) -> bool:
    """Whether reading ``parameter_node`` at a date gives a node it already holds."""
    held = vars(parameter_node)["_at_instant_cache"].get(str(instant))
    return _is_current(held, tree_state(parameter_node))


class ParameterNode(AtInstantLike):
    """A node in the legislation `parameter tree <https://openfisca.org/doc/coding-the-legislation/legislation_parameters.html>`_."""

    _allowed_keys: typing.Iterable[str] | None = (
        None  # By default, no restriction on the keys
    )

    parent: "ParameterNode" = None
    """The parent of the node, or None if the node is the root of the tree."""

    parameter_aliases: ParameterAliases | None = None
    """The old and removed paths the country declares, on the top node of a tree
    (see ``parameter_paths``). ``children`` holds none of them, and ``clone``
    carries them to the copy, where an old path reaches the copy's parameter."""

    def __init__(
        self,
        name: str = "",
        directory_path: str | None = None,
        data: dict | None = None,
        file_path: str | None = None,
    ) -> None:
        """Instantiate a ParameterNode either from a dict or from a directory.

        From a dict, using `data`, or from a directory containing YAML files, using
        `directory_path`.

        :param str name: Name of the node, eg "taxes.some_tax".
        :param str directory_path: Directory containing YAML files describing the node.
        :param dict data: Object representing the parameter node. It usually has been
            extracted from a YAML file.
        :param str file_path: YAML file from which the `data` has been extracted from.


        Instantiate a ParameterNode from a dict:

        >>> node = ParameterNode('basic_income', data = {
            'amount': {
              'values': {
                "2015-01-01": {'value': 550},
                "2016-01-01": {'value': 600}
                }
              },
            'min_age': {
              'values': {
                "2015-01-01": {'value': 25},
                "2016-01-01": {'value': 18}
                }
              },
            })

        Instantiate a ParameterNode from a directory containing YAML parameter files:

        >>> node = ParameterNode(
        ...     'benefits',
        ...     directory_path='/path/to/country_package/parameters/benefits',
        ... )
        """
        self.name: str = name
        self.children: dict[
            str,
            ParameterNode | Parameter | parameters.ParameterScale,
        ] = {}
        self.description: str = None
        self.documentation: str = None
        self.file_path: str | None = None
        self.metadata: dict = {}
        self.trace: bool = False
        self.tracer = None
        self.branch_name = None
        # By date, ``YYYY-MM-DD``. A country's own cache can hold nodes that
        # record reads.
        self._at_instant_cache: dict[Any, Any] = _AtInstantCache()
        self.parent = None

        if directory_path:
            self._load_directory(name, directory_path)
        else:
            self._load_data(name, data, file_path)

        self.modified: bool = False

    def _load_directory(self, name: str, directory_path: str) -> None:
        """Read the node from a directory: its files, then its subdirectories."""
        self.file_path = directory_path
        for entry_name in sorted(
            entry.name for entry in Path(directory_path).iterdir()
        ):
            child_path = os.path.join(directory_path, entry_name)  # noqa: PTH118  # stored as each child's file_path
            child_file = Path(child_path)
            if child_file.is_file():
                self._load_directory_file(name, entry_name, child_path)
            elif child_file.is_dir():
                self._load_subdirectory(name, child_path)

    def _load_directory_file(self, name: str, file_name: str, file_path: str) -> None:
        """Read one file of the node's directory.

        A README sets the label and description, an index file the node's
        own description, documentation and metadata, and any other YAML
        file a child. Other files are skipped.
        """
        child_name, ext = os.path.splitext(file_name)  # noqa: PTH122  # splits names such as '..yaml' as os.path.splitext does, which Path.stem and Path.suffix don't before Python 3.14

        # We ignore non-YAML files
        if child_name.upper() == "README":
            self._read_readme(file_path)

        if ext not in FILE_EXTENSIONS:
            return

        if child_name == "index":
            self._read_index(file_path)
        elif child_name not in EXCLUDED_PARAMETER_CHILD_NAMES:
            child_name_expanded = _compose_name(name, child_name)
            child = load_parameter_file(file_path, child_name_expanded)
            self.add_child(child_name, child)

    def _read_readme(self, readme_path: str) -> None:
        """Set the label and description in the metadata from a README."""
        metadata = {}

        with Path(readme_path).open() as readme_file:
            # Get the header as the label (making sure to remove the
            # leading hash), and the rest as the description
            lines = readme_file.readlines()
            metadata["label"] = lines[0].replace("# ", "").strip()
            metadata["description"] = "".join(lines[1:]).strip()

        self.metadata.update(metadata)

    def _read_index(self, index_path: str) -> None:
        """Set the description, documentation and metadata from an index file."""
        index_data = _load_yaml_file(index_path) or {}
        _validate_parameter(self, index_data, allowed_keys=COMMON_KEYS)
        self.description = index_data.get("description")
        self.documentation = index_data.get("documentation")
        self.metadata.update(index_data.get("metadata", {}))

    def _load_subdirectory(self, name: str, subdirectory_path: str) -> None:
        """Add a subdirectory that can hold parameters as a child node."""
        child_name = Path(subdirectory_path).name
        if not _is_parameter_directory(child_name):
            return
        child_name_expanded = _compose_name(name, child_name)
        child = ParameterNode(child_name_expanded, directory_path=subdirectory_path)
        self.add_child(child_name, child)

    def _load_data(self, name: str, data: dict | None, file_path: str | None) -> None:
        """Read the node from a dictionary, such as one loaded from a YAML file."""
        self.file_path = file_path
        _validate_parameter(self, data, data_type=dict, allowed_keys=self._allowed_keys)
        self.description = data.get("description")
        self.documentation = data.get("documentation")
        self.metadata.update(data.get("metadata", {}))
        for key, child_data in data.items():
            if key in COMMON_KEYS or key in EXCLUDED_PARAMETER_CHILD_NAMES:
                continue  # do not treat reserved keys as subparameters.

            child_name = str(key)
            child_name_expanded = _compose_name(name, child_name)
            child = _parse_child(child_name_expanded, child_data, file_path)
            self.add_child(child_name, child)

    def merge(self, other: "ParameterNode") -> None:
        """Merge another ParameterNode into the current node.

        Each child of ``other`` is added with ``add_child``, which raises
        ``ValueError`` for a name the current node already has a child with; the
        children added before it stay.
        """
        for child_name, child in other.children.items():
            self.add_child(child_name, child)

    def add_child(self, name: str, child: Union["ParameterNode", Parameter]) -> None:
        """Add a new child to the node.

        :param name: Name of the child that must be used to access that child. Should
            not contain anything that could interfere with the operator `.` (dot). The
            child is also set as an attribute of the node, unless the name matches one
            of the node's own attributes (such as ``parent`` or ``children``) or a
            method or class attribute of its class; it then stays reachable through
            ``children`` and at-instant lookups.
        :param child: The new child, an instance of :class:`.ParameterScale` or
            :class:`.Parameter` or :class:`.ParameterNode`.
        """
        if name in self.children:
            msg = f"{self.name} has already a child named {name}"
            raise ValueError(msg)
        _check_child_type(child)
        self._link_child(name, child)
        # Nodes at instant cached here and above were built without the child.
        raise_tree_version(self)

    def _replace_child(
        self,
        name: str,
        child: Union["ParameterNode", Parameter, "parameters.ParameterScale"],
    ) -> None:
        """Replace an existing child and link the replacement to this node.

        Internal: homogenization uses it to replace a placeholder Parameter
        with the ParameterNode it builds for a further breakdown level.

        The tree's version is raised, so nodes cached from it are made again.
        The previous child is left as it is, and nodes are not marked as
        modified. The tree is left unchanged when an argument is rejected.

        :param name: Name of the existing child.
        :param child: The replacement, an instance of :class:`.ParameterScale`,
            :class:`.Parameter` or :class:`.ParameterNode`. It must not be this node or
            one of its ancestors.
        """
        # Check every argument before changing anything, so a rejected call
        # leaves the tree as it was.
        if name not in self.children:
            msg = f"{self.name} has no child named {name} to replace"
            raise KeyError(msg)
        if not isinstance(name, str):
            msg = f"Child names must be strings. {self.name} got {name!r}"
            raise TypeError(msg)
        _check_child_type(child)
        node_or_ancestor = self
        while node_or_ancestor is not None:
            if node_or_ancestor is child:
                msg = (
                    f"{self.name} cannot hold itself or one of its "
                    f"ancestors ({child.name}) as a "
                    "child"
                )
                raise ValueError(msg)
            node_or_ancestor = getattr(node_or_ancestor, "parent", None)

        self._link_child(name, child)
        # Cached nodes at instant still hold the previous child's values.
        raise_tree_version(self)

    def _link_child(self, name: str, child) -> None:
        # Store the child, expose it as an attribute when its name does not
        # collide with one of the node's own attributes or methods, and link it
        # upward so Parameter.update can mark its ancestors.
        self.children[name] = child
        if _can_expose_child_as_attribute(self, name):
            setattr(self, name, child)
        child.parent = self

    def __getattr__(self, key: str) -> PathTarget:
        """Return the parameter or node that ``key``, an old name, stands for.

        Python calls this only for a name that is not an attribute. Raises
        ``RemovedParameterError``, an ``AttributeError``, for a name the country
        removed, and in a removed folder for any name it doesn't have.
        """
        # The state is looked up on every write, and a tree nothing has read has none.
        if key != "_tree_state" and not key.startswith("__"):
            found = find_old_name(self, key)
            if found is not None:
                return found
        # Raises the error Python gives for a missing attribute.
        return super().__getattribute__(key)

    def __repr__(self) -> str:
        """Return each child's name, followed by its indented representation.

        The children come in order of name.
        """
        return os.linesep.join(
            [
                os.linesep.join(["{}:", "{}"]).format(
                    name, _text_helpers.indent(repr(value))
                )
                for name, value in sorted(self.children.items())
            ]
        )

    def get_descendants(self) -> Iterable[Union["ParameterNode", Parameter]]:
        """Return a generator of every parameter and node under this `ParameterNode`.

        Each child comes before its own descendants, recursively. Old paths that
        the country declares are not children, so they are left out.
        """
        for child in self.children.values():
            yield child
            yield from child.get_descendants()

    @_timed_step(counted_tree=_returned_tree)
    def clone(self) -> "ParameterNode":
        """Copy this node and everything below it.

        The copy has no parent: it is the top node of a tree of its own, with
        its own version and nothing cached, so a change made in it leaves the
        tree this node is in as it is. Cloning the node holding this one sets
        the parent of the copy it makes.
        """
        clone = commons.empty_clone(self)
        clone.__dict__ = self.__dict__.copy()
        clone.__dict__.pop(_BASELINE_COPY, None)
        clone.parent = None

        # Own dict, shared values: see ParameterAtInstant.clone.
        clone.metadata = copy.copy(self.metadata)
        clone.children = {key: child.clone() for key, child in self.children.items()}
        for child_key, child in clone.children.items():
            if _can_expose_child_as_attribute(clone, child_key):
                setattr(clone, child_key, child)
            child.parent = clone
        clone._at_instant_cache = _AtInstantCache()

        return clone

    def __getstate__(self) -> dict | tuple[dict, dict]:
        """Return the state to deep copy or pickle, with nothing cached in it."""
        state = super().__getstate__()
        attributes = state[0] if isinstance(state, tuple) else state
        attributes.pop(_BASELINE_COPY, None)
        if type(attributes.get("_at_instant_cache")) is dict:
            attributes["_at_instant_cache"] = {}
        return state

    @property
    def baseline(
        self,
    ) -> "ParameterNode | Parameter | parameters.ParameterScale":
        """The law's parameters, without a reform's changes. Deprecated.

        A child named ``baseline``, which a country package can add, comes
        first, then what a country package assigned here. Without either, the
        top node of a tree makes a copy of its law the first time this is read,
        and keeps it. Where a reform is applied to a system that is built
        already, the copy leaves out what ``Parameter.update`` changed and keeps
        what the reform changed directly. Read the parameters of the current-law
        system instead.
        """
        child = self.children.get("baseline")
        if child is not None:
            return child
        if "baseline" in self.__dict__:
            return self.__dict__["baseline"]
        law = self._law_without_reform(stacklevel=3)
        if law is None:
            message = f"{type(self).__name__!r} object has no attribute 'baseline'"
            raise AttributeError(message, name="baseline", obj=self)
        return law

    @baseline.setter
    def baseline(
        self, value: "ParameterNode | Parameter | parameters.ParameterScale"
    ) -> None:
        """Set what ``baseline`` gives, as a country's code that copies a tree does."""
        vars(self)["baseline"] = value

    def _law_without_reform(self, stacklevel: int) -> "ParameterNode | None":
        """Return the copy of the law that core makes, with a warning.

        ``None`` for a node that isn't the top one, which never had a copy.
        """
        if self.parent is not None:
            return None
        warn_deprecated(
            "policyengine_core.ParameterNode.baseline", stacklevel=stacklevel
        )
        if _BASELINE_COPY not in self.__dict__:
            vars(self)[_BASELINE_COPY] = copy_without_reform(self)
        return self.__dict__[_BASELINE_COPY]

    def _get_at_instant(
        self, instant: Instant
    ) -> ParameterNodeAtInstant | TracingParameterNodeAtInstant:
        state = tree_state(self)
        cache = self._at_instant_cache
        is_core_cache = type(cache) in (dict, _AtInstantCache)
        if is_core_cache:
            held = cache.get(instant)
            is_held = _is_current(held, state)
        else:
            # A country's own cache can empty itself when asked with ``in``.
            held = None
            if instant in cache:
                held = cache[instant]
            is_held = held is not None and _may_still_be_current(held, state)
        if _calculation_counts.calculation_count_state.open_blocks:
            _calculation_counts.count_parameter_cache(
                _calculation_counts.PARAMETER_NODE_AT_DATE, hit=is_held
            )
        if held is not None and is_held:
            return self._recording(held) if is_core_cache else held
        # Read before the children are, so that a change made meanwhile counts.
        version = state.version
        hand_state_down(self.children.values(), self)
        node_at_instant = ParameterNodeAtInstant(self.name, self, instant)
        # Only the top node gives the law. The others would keep the tree in memory.
        read_law = self._law_without_reform if self.parent is None else None
        record_tree_version(node_at_instant, state, version, read_law)
        # Building the node can read code that replaces this node's cache, so
        # store into the cache the node holds now.
        cache = self._at_instant_cache
        if type(cache) is dict:
            # A plain ``dict`` set from outside core (policyengine-us's path
            # copies set one) changes as this node is read, so copying it
            # while another thread reads could fail. It is replaced, with its
            # entries, rather than written to.
            cache = self._at_instant_cache = _AtInstantCache(cache)
        if type(cache) is _AtInstantCache:
            cache.add(instant, node_at_instant, state)
            return self._recording(node_at_instant)
        cache[instant] = at_instant = self._recording(node_at_instant)
        return at_instant

    def _recording(
        self, node_at_instant: ParameterNodeAtInstant
    ) -> ParameterNodeAtInstant | TracingParameterNodeAtInstant:
        """Return the node for one read: one that records reads, when traced."""
        if not self.trace:
            return node_at_instant
        return TracingParameterNodeAtInstant(
            node_at_instant, self.tracer, self.branch_name
        )

    def attach_to_parent(self, parent: "ParameterNode") -> None:
        """Set ``parent`` as this node's parent, without adding it to its children."""
        self.parent = parent

    def clear_parent_cache(self) -> None:
        """Raise the version of the tree, so that its cached nodes are made again."""
        raise_tree_version(self)

    def get_child(self, path: str) -> "ParameterNode":
        """Return the descendant at ``path``, such as ``tax.brackets[3].rate``.

        An old path that the country declares gives the parameter's current one.
        Raises ``ValueError`` when no descendant has that path, or when a bracket
        index is malformed, and ``RemovedParameterError``, a ``ValueError`` with
        the country's message, for a path that the country removed.
        """
        for path_part in path.split("."):
            if "[" in path_part and not path_part.endswith("]"):
                message = f"Missing closing bracket in parameter path '{path}'."
                raise ValueError(message)
        return find_descendant(self, path)[0]
