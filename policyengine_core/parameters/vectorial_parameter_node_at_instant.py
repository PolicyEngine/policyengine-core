"""The ``VectorialParameterNodeAtInstant`` class: a parameter node indexed by arrays.

It holds a node's values at an instant in a NumPy record array, so that an array of
keys selects one child's value for each element.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NoReturn, cast

import numpy as np
from numpy.typing import ArrayLike

from policyengine_core import parameters
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.errors import ParameterNotFoundError
from policyengine_core.parameters import helpers

if TYPE_CHECKING:
    from policyengine_core.parameters.parameter_node import ParameterNode


def _build_enum_lut(
    enum: type[Enum],
    name_to_child_idx: Mapping[str, int],
    sentinel: int,
    *,
    stringify_names: bool = False,
) -> np.ndarray:
    """Build a lookup table mapping enum int codes to child indices."""
    enum_items = list(enum)
    max_code = max(item.index for item in enum_items) + 1
    lut = np.full(max_code, sentinel, dtype=np.intp)
    for item in enum_items:
        name = str(item.name) if stringify_names else item.name
        child_idx = name_to_child_idx.get(name)
        if child_idx is not None:
            lut[item.index] = child_idx
    return lut


def _unify_structured_dtypes(values) -> tuple[np.dtype, list[str], list[np.ndarray]]:
    """Compute a unified dtype across structured arrays, and cast all values to it.

    The arrays may have different fields. The unified dtype has all of them, as
    floats, and a field an array lacks is zero in its cast.

    Returns (unified_dtype, all_fields, casted_values).
    """
    all_fields = []
    seen = set()
    for val in values:
        for field in val.dtype.names:
            if field not in seen:
                all_fields.append(field)
                seen.add(field)

    unified_dtype = np.dtype([(f, "<f8") for f in all_fields])

    casted_values = []
    for val in values:
        casted = np.zeros(len(val), dtype=unified_dtype)
        for field in val.dtype.names:
            casted[field] = val[field]
        casted_values.append(casted)

    return unified_dtype, all_fields, casted_values


def _nan_records(size: int, dtype: np.dtype) -> np.ndarray:
    """Return ``size`` records of the structured ``dtype``, every field NaN."""
    default = np.zeros(size, dtype=dtype)
    for field in dtype.names or ():
        default[field] = np.nan
    return default


def _string_key_indices(
    key: np.ndarray, name_to_child_idx: dict, sentinel: int
) -> np.ndarray:
    """Return the child index each key names, or ``sentinel`` for none.

    The keys are compared as strings.
    """
    string_key = key if np.issubdtype(key.dtype, np.str_) else key.astype("str")
    # Vectorised dict lookup using numpy unique + scatter
    unique_keys, inverse = np.unique(string_key, return_inverse=True)
    unique_indices = np.array(
        [name_to_child_idx.get(unique_key, sentinel) for unique_key in unique_keys],
        dtype=np.intp,
    )
    return unique_indices[inverse]


def _gathered_values(values: list, idx: np.ndarray, size: int) -> np.ndarray:
    """Return, for each key, the value of the child its index names.

    ``values`` holds one array per child, and the last index stands for no
    child: it gives NaN.
    """
    is_structured = (
        len(values) > 0 and hasattr(values[0].dtype, "names") and values[0].dtype.names
    )
    if is_structured:
        return _gathered_records(values, idx, size)
    # Non-structured: values are either scalars (1-elem arrays)
    # or N-element vectors (after prior vectorial indexing).
    if values:
        return _gathered_numbers(values, idx)
    return np.full(size, np.nan)


def _gathered_records(values: list, idx: np.ndarray, size: int) -> np.ndarray:
    """Gather values that are records, by how many rows they have."""
    dtypes_match = all(value.dtype == values[0].dtype for value in values)
    row_count = len(values[0])

    if row_count == 0:
        # An earlier selection left no rows. Broadcast the key
        # over them as the leaf path does: no rows, or an error
        # for a key of two or more.
        np.broadcast_shapes(np.shape(idx), (0,))
        if dtypes_match:
            return values[0][:0]
        return np.zeros(0, dtype=_unify_structured_dtypes(values)[0])
    if row_count == 1:
        return _gathered_single_records(values, idx, dtypes_match=dtypes_match)
    # N-element structured arrays: check if fields are
    # simple scalars (fast path) or nested records
    # (fall back to numpy.select).
    first_field = values[0].dtype.names[0]
    field_dtype = values[0][first_field].dtype
    is_nested = hasattr(field_dtype, "names") and field_dtype.names is not None
    if is_nested:
        return _selected_nested_records(values, idx, dtypes_match=dtypes_match)
    return _gathered_flat_records(values, idx, size, dtypes_match=dtypes_match)


def _gathered_single_records(
    values: list, idx: np.ndarray, *, dtypes_match: bool
) -> np.ndarray:
    """Gather records of one row each: simple concat + index."""
    if not dtypes_match:
        unified_dtype, _, values_cast = _unify_structured_dtypes(values)
        default = _nan_records(1, unified_dtype)
        stacked = np.concatenate([*values_cast, default])
        return stacked[idx]
    default = np.full(1, np.nan, dtype=values[0].dtype)
    stacked = np.concatenate([*values, default])
    return stacked[idx]


def _selected_nested_records(
    values: list, idx: np.ndarray, *, dtypes_match: bool
) -> np.ndarray:
    """Select among records of several rows whose fields are records."""
    # Nested structured: fall back to numpy.select
    conditions = [idx == i for i in range(len(values))]
    if not dtypes_match:
        unified_dtype, _, values_cast = _unify_structured_dtypes(values)
        default = _nan_records(len(values[0]), unified_dtype)
        return np.select(conditions, values_cast, default)
    default = np.full_like(values[0], np.nan)
    return np.select(conditions, values, default)


def _gathered_flat_records(
    values: list, idx: np.ndarray, size: int, *, dtypes_match: bool
) -> np.ndarray:
    """Gather records of several rows whose fields are numbers, field by field."""
    # Flat structured: fast per-field indexing
    if not dtypes_match:
        unified_dtype, all_fields, values_unified = _unify_structured_dtypes(values)
        field_names = all_fields
        result_dtype = unified_dtype
    else:
        values_unified = values
        field_names = values[0].dtype.names
        result_dtype = values[0].dtype

    row_count = len(values[0])
    result = np.empty(size, dtype=result_dtype)
    row_positions = np.arange(row_count)
    for field in field_names:
        field_stack = np.empty(
            (len(values_unified) + 1, row_count),
            dtype=np.float64,
        )
        for i, value in enumerate(values_unified):
            field_stack[i] = value[field]
        field_stack[-1] = np.nan
        result[field] = field_stack[idx, row_positions]
    return result


def _gathered_numbers(values: list, idx: np.ndarray) -> np.ndarray:
    """Gather values that are numbers: one per child, or one vector per child."""
    first_value = np.asarray(values[0])
    if first_value.ndim == 0 or first_value.shape[0] == 1:
        # Scalar per child: 1D lookup
        scalar_values = np.empty(len(values) + 1, dtype=np.float64)
        for i, value in enumerate(values):
            scalar_values[i] = float(np.asarray(value).flat[0])
        scalar_values[-1] = np.nan
        return scalar_values[idx]
    # N-element vectors (N may be 0 after an empty
    # selection): stack into (K+1, N) matrix
    row_count = first_value.shape[0]
    stacked = np.empty((len(values) + 1, row_count), dtype=np.float64)
    for i, value in enumerate(values):
        stacked[i] = value
    stacked[-1] = np.nan
    return stacked[idx, np.arange(row_count)]


# The parts of the messages that say why a node cannot be indexed with a
# vector of keys.
_FANCY_INDEXING_REFUSED = "Cannot use fancy indexing on parameter node '{}', as"
_CHILDREN_MUST_BE_HOMOGENEOUS = (
    "To use fancy indexing on parameter node, its children must be homogenous."
)
_FANCY_INDEXING_DOCUMENTATION = "See more at <https://openfisca.org/doc/coding-the-legislation/legislation_parameters#computing-a-parameter-that-depends-on-a-variable-fancy-indexing>."


def _raise_key_inhomogeneity_error(
    vectorised_node: "ParameterNode",
    node_with_key: str,
    node_without_key: str,
    missing_key: str,
) -> NoReturn:
    """Refuse a node whose children do not all have the same keys."""
    message = (
        f"{_FANCY_INDEXING_REFUSED.format(vectorised_node._name)} "
        f"'{node_with_key}.{missing_key}' exists, "
        f"but '{node_without_key}.{missing_key}' doesn't. "
        f"{_CHILDREN_MUST_BE_HOMOGENEOUS} {_FANCY_INDEXING_DOCUMENTATION}"
    )

    raise ValueError(message)


def _raise_type_inhomogeneity_error(
    vectorised_node: "ParameterNode", node_name: str, non_node_name: str
) -> NoReturn:
    """Refuse a node whose children are nodes and values mixed."""
    message = (
        f"{_FANCY_INDEXING_REFUSED.format(vectorised_node._name)} "
        f"'{node_name}' is a node, but '{non_node_name}' is not. "
        f"{_CHILDREN_MUST_BE_HOMOGENEOUS} {_FANCY_INDEXING_DOCUMENTATION}"
    )

    raise ValueError(message)


def _raise_not_implemented(
    vectorised_node: "ParameterNode", node_name: str, node_type: str
) -> NoReturn:
    """Refuse a node with a child of a kind that cannot be vectorised."""
    message = (
        f"{_FANCY_INDEXING_REFUSED.format(vectorised_node._name)} "
        f"'{node_name}' is a '{node_type}', and fancy indexing has not been "
        "implemented yet on this kind of parameters. "
        f"{_FANCY_INDEXING_DOCUMENTATION}"
    )
    raise NotImplementedError(message)


# ``node`` stays unannotated: callers pass a node typed as ``ParameterNode``
# that is a ``ParameterNodeAtInstant`` when the code runs.
def _extract_named_children(node) -> dict[str, Any]:
    """Return the node's children by their full names."""
    return {f"{node._name}.{key}": value for key, value in node._children.items()}


def _check_nodes_homogeneous(
    vectorised_node: "ParameterNode", named_nodes: dict
) -> bool | None:
    # PolicyEngine models skip this check. The upsides:
    # * It cuts runtimes down by about 40%.
    # * Developers no longer get a helpful error message when attempting to use
    #   fancy indexing on a non-homogeneous parameter.
    return True
    """
    Check than several nodes (or parameters, or baremes) have the same
    structure.
    """
    names = list(named_nodes.keys())
    nodes = list(named_nodes.values())
    first_node = nodes[0]
    first_name = names[0]
    if isinstance(first_node, parameters.ParameterNodeAtInstant):
        children = _extract_named_children(first_node)
        for node, name in list(zip(nodes, names, strict=False))[1:]:
            if not isinstance(node, parameters.ParameterNodeAtInstant):
                _raise_type_inhomogeneity_error(vectorised_node, first_name, name)
            first_node_keys = first_node._children.keys()
            node_keys = node._children.keys()
            if first_node_keys != node_keys:
                missing_keys = set(first_node_keys).difference(node_keys)
                if missing_keys:  # If the first_node has a key that node hasn't
                    _raise_key_inhomogeneity_error(
                        vectorised_node, first_name, name, missing_keys.pop()
                    )
                else:  # If If the node has a key that first_node doesn't have
                    missing_key = set(node_keys).difference(first_node_keys).pop()
                    _raise_key_inhomogeneity_error(
                        vectorised_node, name, first_name, missing_key
                    )
            children.update(_extract_named_children(node))
        _check_nodes_homogeneous(vectorised_node, children)
    elif isinstance(first_node, (float, int)):
        for node, name in list(zip(nodes, names, strict=False))[1:]:
            if isinstance(node, (int, float)):
                pass
            elif isinstance(node, parameters.ParameterNodeAtInstant):
                _raise_type_inhomogeneity_error(vectorised_node, name, first_name)
            else:
                _raise_not_implemented(vectorised_node, name, type(node).__name__)

    else:
        _raise_not_implemented(vectorised_node, first_name, type(first_node).__name__)
    return None


# Copying and pickling look these names up on an instance. Answered by the
# vector, they would copy or restore the vector, not the node. Pickle
# protocols 0 and 1 read ``__slots__`` to decide whether the node can be
# pickled at all.
_COPY_PROTOCOL = frozenset(
    {
        "__copy__",
        "__deepcopy__",
        "__getstate__",
        "__setstate__",
        "__reduce__",
        "__reduce_ex__",
        "__getnewargs__",
        "__getnewargs_ex__",
        "__slots__",
    }
)


def _wrapped(wrapper: object, attribute: str, key: str) -> object:
    """Return the object ``wrapper`` delegates the lookup of ``key`` to.

    ``__getattr__`` only runs when normal lookup fails. Two such lookups must
    not reach the wrapped object:

    - the copy and pickle protocol (``__deepcopy__``, ``__setstate__``, ...);
    - any name on an instance ``copy`` or ``pickle`` has created with
      ``__new__`` and not filled in yet. It has no ``attribute``, so reading
      it here would call ``__getattr__`` again, without end.

    Every other name is delegated, special names included: NumPy reads its
    array protocol (``__array_struct__``, ...) from a vectorial node this way.
    """
    if key in _COPY_PROTOCOL:
        raise AttributeError(key)
    try:
        return wrapper.__dict__[attribute]
    except KeyError:
        raise AttributeError(key) from None


class VectorialParameterNodeAtInstant:
    """Parameter node of the legislation at a given instant which has been vectorized.

    Vectorized parameters allow requests such as parameters.housing_benefit[zipcode],
    where zipcode is a vector.
    """

    @staticmethod
    def build_from_node(
        node: "ParameterNode",
    ) -> "VectorialParameterNodeAtInstant":
        """Return a vectorial node holding the values of the node at instant ``node``.

        Each child becomes a field of one record array, in order of name: a value
        as a float, and a child node as a nested record array built the same way.
        Calls ``check_node_vectorisable`` first.
        """
        VectorialParameterNodeAtInstant.check_node_vectorisable(node)
        subnodes_name = sorted(node._children.keys())
        # Recursively vectorize the children of the node
        vectorial_subnodes = tuple(
            [
                (
                    VectorialParameterNodeAtInstant.build_from_node(
                        node[subnode_name]
                    ).vector
                    if isinstance(node[subnode_name], parameters.ParameterNodeAtInstant)
                    else node[subnode_name]
                )
                for subnode_name in subnodes_name
            ]
        )
        # A vectorial node is a wrapper around a numpy recarray
        # We first build the recarray
        recarray = np.array(
            [vectorial_subnodes],
            dtype=[
                (
                    subnode_name,
                    (subnode.dtype if isinstance(subnode, np.recarray) else "float"),
                )
                for (subnode_name, subnode) in zip(
                    subnodes_name, vectorial_subnodes, strict=False
                )
            ],
        )

        return VectorialParameterNodeAtInstant(
            node._name, recarray.view(np.recarray), node._instant_str
        )

    @staticmethod
    def check_node_vectorisable(node: "ParameterNode") -> None:
        """Check that a node can be casted to a vectorial node, for fancy indexing."""
        _check_nodes_homogeneous(node, _extract_named_children(node))

    def __init__(self, name: str, vector: ArrayLike, instant_str: str) -> None:
        """Store the record array ``vector`` with the node's name and instant."""
        self.vector = vector
        self._name = name
        self._instant_str = instant_str

    def __getattr__(self, attribute: str) -> Any:  # noqa: ANN401  # attribute of the wrapped NumPy record array
        """Return the attribute ``attribute`` of the record array.

        A child that is itself a node comes back as a vectorial node with this
        node's name and instant. Names of the copy and pickle protocols raise
        ``AttributeError`` (see ``_wrapped``).
        """
        result = getattr(_wrapped(self, "vector", attribute), attribute)
        if isinstance(result, np.recarray):
            # A child that is itself a node, such as ``node.owner`` when
            # ``owner`` has children. Like ``__getitem__``, keep this node's
            # name and instant.
            return VectorialParameterNodeAtInstant(
                self._name, result, self._instant_str
            )
        return result

    def __getstate__(self) -> dict:
        """Return the instance dictionary, without the cache of enum lookup tables."""
        # ``_enum_lut_cache`` is keyed by ``id(enum)``. In another process that
        # id can belong to a different enum, so copies rebuild the cache.
        state = self.__dict__.copy()
        state.pop("_enum_lut_cache", None)
        return state

    def __getitem__(self, key: str) -> Any:  # noqa: ANN401  # a str key reads through __getattr__
        """Return the child named ``key``, or one child's value per key of an array.

        An array of keys holds child names, or is an ``EnumArray`` or an array of
        enum items, whose names are matched. For each element, the result takes the
        value of the child its key names. Selected children that are nodes give a
        vectorial node of the selected records. An array holding a key that names
        no child raises ``ParameterNotFoundError``. A string key that names no
        child goes to ``__getattr__`` and raises NumPy's plain ``AttributeError``,
        which ``except ParameterNotFoundError`` doesn't catch.
        """
        # If the key is a string, just get the subnode
        if isinstance(key, str):
            return self.__getattr__(key)
        # If the key is a vector, e.g. ['zone_1', 'zone_2', 'zone_1']
        # Convert pandas arrays (e.g., StringArray from pandas 3) to numpy
        # before checking, since StringArray has __array__ but is not hashable
        if hasattr(key, "__array__") and not isinstance(key, np.ndarray):
            key = np.asarray(key)
        if not isinstance(key, np.ndarray):
            return None
        names = self.dtype.names
        # Build name->child-index mapping (cached on instance)
        if not hasattr(self, "_name_to_child_idx"):
            self._name_to_child_idx = {name: i for i, name in enumerate(names)}

        # Convert key to integer indices directly, avoiding
        # expensive intermediate string arrays where possible.
        idx = self._child_indices(key, len(names))

        # Gather values by child index using take on a stacked array.
        values = [self.vector[name] for name in names]
        result = _gathered_values(values, idx, len(key))
        self._raise_for_unknown_keys(key, idx, result, names)

        # If the result is not a leaf, wrap the result in a vectorial node.
        if np.issubdtype(result.dtype, np.record) or np.issubdtype(
            result.dtype, np.void
        ):
            return VectorialParameterNodeAtInstant(
                self._name, result.view(np.recarray), self._instant_str
            )

        return result

    def _child_indices(self, key: np.ndarray, sentinel: int) -> np.ndarray:
        """Return the child index each key names, or ``sentinel`` for none."""
        if isinstance(key, EnumArray):
            # EnumArray: map enum int codes -> child indices via
            # a pre-built lookup table (O(N), no string comparison).
            # As before, an array with no enum fails in ``_build_enum_lut``.
            lut = self._enum_lut(cast("type[Enum]", key.possible_values), sentinel)
            return lut[np.asarray(key)]
        if key.dtype == object and len(key) > 0 and issubclass(type(key[0]), Enum):
            # Object array of Enum instances
            lut = self._enum_lut(type(key[0]), sentinel, stringify_names=True)
            codes = np.array([item.index for item in key], dtype=np.intp)
            return lut[codes]
        # String keys: map via dict lookup
        return _string_key_indices(key, self._name_to_child_idx, sentinel)

    def _enum_lut(
        self,
        enum: type[Enum],
        sentinel: int,
        *,
        stringify_names: bool = False,
    ) -> np.ndarray:
        """Return the lookup table from the enum's codes to child indices.

        The table is built once per enum and cached on the node.
        """
        cache_key = id(enum)
        if not hasattr(self, "_enum_lut_cache"):
            self._enum_lut_cache = {}
        lut = self._enum_lut_cache.get(cache_key)
        if lut is None:
            lut = _build_enum_lut(
                enum, self._name_to_child_idx, sentinel, stringify_names=stringify_names
            )
            self._enum_lut_cache[cache_key] = lut
        return lut

    def _raise_for_unknown_keys(
        self, key: np.ndarray, idx: np.ndarray, result: np.ndarray, names: tuple
    ) -> None:
        """Raise ``ParameterNotFoundError`` if a key names no child."""
        # Check for unexpected keys. A key that names no child points at
        # the NaN sentinel, but the result can hide it: a one-element key
        # broadcast over zero rows selects nothing.
        if helpers.contains_nan(result) or (idx == len(names)).any():
            unexpected_keys = set(
                np.asarray(key, dtype=str)
                if not np.issubdtype(np.asarray(key).dtype, np.str_)
                else key
            ).difference(names)
            if unexpected_keys:
                unexpected_key = unexpected_keys.pop()
                unexpected_name = f"{self._name}.{unexpected_key}"
                raise ParameterNotFoundError(unexpected_name, self._instant_str)
