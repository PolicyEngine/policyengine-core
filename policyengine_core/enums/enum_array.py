"""The ``EnumArray`` class: a NumPy array of the indices of enum items.

``==`` and ``!=`` compare the indices with enum items. Only some operators raise
``TypeError``: ``-array``, the order comparisons, ``array + x``, ``array * x``,
``array & x`` and ``array | x``, and subtraction and ``~`` unless the array holds
booleans. For a boolean array, NumPy itself still raises ``TypeError`` when both
sides of a subtraction are booleans. ``x + array``, ``x * array``, ``/``, ``%``,
``**`` and the other operators raise no error, and an array result is an
``EnumArray``. The array pickles its enum by module and name.
"""

from __future__ import annotations

import importlib
import operator
import typing
from enum import Enum as PythonEnum
from functools import lru_cache
from typing import Any, NoReturn, Optional, Tuple, Type

import numpy as np

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike, NDArray

    from policyengine_core.enums import Enum


def _restore_enum_array(
    array: np.ndarray,
    enum_name: tuple[str, str] | None,
    array_type: type[EnumArray] | None = None,
) -> EnumArray:
    """Rebuild a pickled EnumArray, with its enum if this process can find it.

    ``enum_name`` is the enum's module and qualified name, or ``None`` for an
    array that had no enum.

    Tax-benefit systems load variable files under module names that exist only
    in the process that loaded them, so an enum defined in one cannot be found
    from another process. The array then comes back with ``possible_values``
    unset (``None``), where pickling the enum by reference would fail to
    unpickle the array at all.
    """
    possible_values = None
    if enum_name is not None:
        module_name, qualified_name = enum_name
        try:
            module = importlib.import_module(module_name)
            possible_values = operator.attrgetter(qualified_name)(module)
        except (ImportError, AttributeError):
            pass
    # Do not invoke a subclass's constructor: it may require other arguments.
    # The default also accepts pickles written by the two-argument reducer.
    restored = array.view(EnumArray if array_type is None else array_type)
    restored.possible_values = possible_values
    return restored


@lru_cache
def _matching_enums(left: type[PythonEnum], right: type[PythonEnum]) -> bool:
    # Unrelated enums with the same class name and member names also match.
    return (
        left.__name__ == right.__name__
        and left.__members__.keys() == right.__members__.keys()
    )


def _category_storage(array: object) -> np.ndarray | None:
    """Find category storage exposed by an enum operand or its view."""
    boolean_view = None
    reinterpreted_storage = None
    while isinstance(array, (np.ndarray, memoryview)):
        if isinstance(array, memoryview):
            array = array.obj
            continue
        if array.dtype.kind == "b":
            if isinstance(array, EnumArray):
                boolean_view = array
        elif isinstance(array, EnumArray):
            return array
        elif reinterpreted_storage is None:
            # A plain owner identifies the reinterpreted bytes, but may also
            # back unrelated views. Prefer any categorical owner we can find.
            reinterpreted_storage = boolean_view
        array = array.base
    return reinterpreted_storage


def _writes_category_storage(target: object, sources: tuple[object, ...]) -> bool:
    """Check the destination and any category storage visible to the ufunc."""
    if not isinstance(target, np.ndarray):
        return False
    target_storage = _category_storage(target)
    target_view = np.asarray(target)
    if target_storage is not None and (
        isinstance(target, EnumArray)
        or np.shares_memory(target_view, np.asarray(target_storage))
    ):
        return True
    return any(
        np.shares_memory(target_view, np.asarray(storage))
        for source in sources
        if (storage := _category_storage(source)) is not None
    )


class EnumArray(np.ndarray):
    """Numpy array subclass representing an array of enum items.

    EnumArrays are encoded as ``int`` arrays to improve performance
    """

    # Subclassing ndarray is a little tricky.
    # To read more about the two following methods, see:
    # https://docs.scipy.org/doc/numpy-1.13.0/user/basics.subclassing.html#slightly-more-realistic-example-attribute-added-to-existing-array.
    def __new__(
        cls,
        input_array: ArrayLike,
        possible_values: type[Enum] | None = None,
    ) -> typing.Self:
        """Return ``input_array`` as an ``EnumArray`` of the enum ``possible_values``.

        The array is a view of ``input_array`` when that is already a NumPy array.
        """
        obj = np.asarray(input_array).view(cls)
        obj.possible_values = possible_values
        return obj

    # See previous comment
    def __array_finalize__(self, obj: NDArray[Any] | None) -> None:
        """Copy ``possible_values`` from ``obj``, the array this one is made from.

        ``possible_values`` is ``None`` when ``obj`` has none, as for the plain
        array that ``__new__`` views before it sets ``possible_values``. Does
        nothing when ``obj`` is ``None``, which happens only for an array that
        ``ndarray.__new__`` builds directly.
        """
        if obj is None:
            return

        self.possible_values = getattr(obj, "possible_values", None)

    def __reduce__(self) -> tuple:
        """Return the function and arguments that rebuild the array when unpickled.

        The arguments are the indices as a plain NumPy array, the enum's module and
        qualified name (``None`` without an enum) and the array's class, which
        ``_restore_enum_array`` receives.
        """
        # ndarray's own ``__reduce__`` rebuilds the array without
        # ``possible_values``, so an unpickled EnumArray could be neither
        # decoded nor compared with an enum item. The enum travels by name
        # rather than by reference; see ``_restore_enum_array``.
        # Legacy NumPy pickles do not restore this attribute at all.
        enum = getattr(self, "possible_values", None)
        name = None if enum is None else (enum.__module__, enum.__qualname__)
        return _restore_enum_array, (self.view(np.ndarray), name, type(self))

    def _comparison_value(self, other: object) -> object:
        enum: type[Enum] | None = getattr(self, "possible_values", None)
        if enum is not None and isinstance(other, PythonEnum):
            if type(other) is not enum and not _matching_enums(enum, type(other)):
                # No integer category code equals NaN, even for an IntEnum.
                return np.nan
            # Separate loads can assign different indices to the same name.
            return enum[other.name].index
        return other

    def __eq__(self, other: object) -> np.ndarray | np.bool_:
        """Return, item by item, whether the indices equal ``other``.

        An enum item of the array's enum, or of an enum with the same class name
        and member names, is replaced by the index its name has in the array's enum;
        an item of any other enum equals nothing.
        """
        return self.view(np.ndarray) == self._comparison_value(other)

    def __ne__(self, other: object) -> np.ndarray | np.bool_:
        """Return, item by item, whether the indices differ from ``other``.

        ``other`` is read as ``__eq__`` reads it.
        """
        return self.view(np.ndarray) != self._comparison_value(other)

    # Arrays compare element by element, so they cannot be hashed. Python
    # already sets this for a class that defines __eq__ without __hash__.
    __hash__ = None

    def _forbidden_operation(self, other: object) -> NoReturn:
        msg = (
            "Forbidden operation. The only operations allowed on EnumArrays "
            "are '==' and '!='."
        )
        raise TypeError(
            msg,
        )

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> object:
        """Guard category codes and let NumPy dispatch supported operations."""
        outputs = typing.cast("tuple[object, ...]", kwargs.get("out") or ())
        where = kwargs.get("where")
        if (
            method in ("__call__", "outer")
            and ufunc in (np.equal, np.not_equal)
            and any(value is self for value in inputs)
        ):
            inputs = tuple(self._comparison_value(value) for value in inputs)
        if ufunc in (np.invert, np.negative, np.subtract):
            operands = inputs
            targets = outputs
            if method in {"at", "reduceat"}:
                # The second input selects indices for these methods.
                operands = inputs[:1] + inputs[2:]
            if method == "at":
                targets = (*outputs, *inputs[:1])
            if any(
                isinstance(operand, EnumArray) and operand.dtype.kind != "b"
                for operand in (*operands, *outputs)
            ) or any(
                _writes_category_storage(target, (*inputs, where)) for target in targets
            ):
                self._forbidden_operation(None)

        # Views keep NumPy's wrapping rules while letting other operands'
        # __array_ufunc__ implementations delegate back to ndarray.
        arguments = tuple(
            value.view(_EnumArrayUfuncView) if isinstance(value, EnumArray) else value
            for value in inputs
        )
        if outputs:
            kwargs["out"] = tuple(
                out.view(_EnumArrayUfuncView) if isinstance(out, EnumArray) else out
                for out in outputs
            )
        if isinstance(where, EnumArray):
            kwargs["where"] = where.view(np.ndarray)

        result = getattr(ufunc, method)(*arguments, **kwargs)
        if not outputs:
            return result

        results = (result,) if ufunc.nout == 1 else result
        results = tuple(
            out if out is not None else value
            for out, value in zip(outputs, results, strict=True)
        )
        return results[0] if ufunc.nout == 1 else results

    def __neg__(self) -> NoReturn:
        """Reject unary negation."""
        self._forbidden_operation(None)

    # Inherit ndarray's subtraction overloads. Both operand orders reach
    # the numpy.subtract guard in __array_ufunc__ above.
    def __isub__(self, other: object, /) -> typing.Self:
        """Reject in-place subtraction on category codes."""
        if self.dtype.kind != "b":
            self._forbidden_operation(other)
        return typing.cast("typing.Self", super().__isub__(other))

    # NumPy declares each of these as a set of overloads, which one function
    # that accepts any operand and always raises satisfies.
    __add__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)
    __mul__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)
    __lt__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)
    __le__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)
    __gt__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)
    __ge__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)
    __and__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)
    __or__ = typing.cast("Callable[..., NoReturn]", _forbidden_operation)

    def decode(self) -> NDArray[np.object_]:
        """Return the array of enum items corresponding to self.

        For instance:

        >>> enum_array = household('housing_occupancy_status', period)
        >>> enum_array[0]
        >>> 2  # Encoded value
        >>> enum_array.decode()[0]
        <HousingOccupancyStatus.free_lodger: 'Free lodger'>

        Decoded value: enum item
        """
        # An array made by ``Enum.encode`` or a variable holds its enum; one
        # unpickled where its enum can't be found has none, and raises here.
        enum = typing.cast("type[Enum]", self.possible_values)
        return np.select(
            [self == item.index for item in enum],
            # NumPy takes each enum item as a zero-dimensional object array.
            typing.cast("list[ArrayLike]", list(enum)),
        )

    def decode_to_str(self) -> np.ndarray:
        """Return the array of string identifiers corresponding to self.

        For instance:

        >>> enum_array = household('housing_occupancy_status', period)
        >>> enum_array[0]
        >>> 2  # Encoded value
        >>> enum_array.decode_to_str()[0]
        'free_lodger'  # String identifier
        """
        # As in ``decode``: only an array whose enum can't be found has none.
        enum = typing.cast("type[Enum]", self.possible_values)
        return np.select(
            [self == item.index for item in enum],
            [str(item.name) for item in enum],
            default="unknown",
        )

    def __repr__(self) -> str:
        """Return the class name and the array of the decoded enum items."""
        return f"{self.__class__.__name__}({self.decode()!s})"

    def __str__(self) -> str:
        """Return the array of the items' names, as ``decode_to_str`` gives it."""
        return str(self.decode_to_str())


class _EnumArrayUfuncView(np.ndarray):
    """An operand view that uses NumPy's default ufunc dispatch."""

    original: EnumArray

    def __array_finalize__(self, obj: object) -> None:
        """Keep the original operand through NumPy's intermediate views."""
        if isinstance(obj, EnumArray):
            self.original = obj
        elif isinstance(obj, _EnumArrayUfuncView):
            self.original = obj.original

    @property
    def __array_priority__(self) -> float:
        """Use the original operand's wrapping priority."""
        return self.original.__array_priority__

    def __array_wrap__(
        self,
        array: np.ndarray,
        context: tuple[np.ufunc, tuple[object, ...], int] | None = None,
        return_scalar: object = None,
    ) -> np.ndarray:
        """Let the original operand wrap newly allocated ufunc results."""
        if context is not None:
            ufunc, arguments, index = context
            context = (
                ufunc,
                tuple(
                    arg.original if isinstance(arg, _EnumArrayUfuncView) else arg
                    for arg in arguments
                ),
                index,
            )
        if return_scalar is None:
            # NumPy retries legacy hooks with two arguments after a TypeError.
            return self.original.__array_wrap__(array, context)
        return self.original.__array_wrap__(array, context, bool(return_scalar))
