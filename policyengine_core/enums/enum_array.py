from __future__ import annotations

import importlib
import operator
import typing
from enum import Enum as PythonEnum
from functools import lru_cache
from typing import Any, NoReturn, Optional, Tuple, Type

import numpy

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike, NDArray

    from policyengine_core.enums import Enum


def _restore_enum_array(
    array: numpy.ndarray,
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


def _category_storage(array: object) -> numpy.ndarray | None:
    """Find category storage exposed by an enum operand or its view."""
    boolean_view = None
    reinterpreted_storage = None
    while isinstance(array, (numpy.ndarray, memoryview)):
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
    if not isinstance(target, numpy.ndarray):
        return False
    target_storage = _category_storage(target)
    target_view = numpy.asarray(target)
    if target_storage is not None and (
        isinstance(target, EnumArray)
        or numpy.shares_memory(target_view, numpy.asarray(target_storage))
    ):
        return True
    return any(
        numpy.shares_memory(target_view, numpy.asarray(storage))
        for source in sources
        if (storage := _category_storage(source)) is not None
    )


class EnumArray(numpy.ndarray):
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
    ) -> EnumArray:
        obj = numpy.asarray(input_array).view(cls)
        obj.possible_values = possible_values
        return obj

    # See previous comment
    def __array_finalize__(self, obj: NDArray[Any] | None) -> None:
        if obj is None:
            return

        self.possible_values = getattr(obj, "possible_values", None)

    def __reduce__(self) -> tuple:
        # ndarray's own ``__reduce__`` rebuilds the array without
        # ``possible_values``, so an unpickled EnumArray could be neither
        # decoded nor compared with an enum item. The enum travels by name
        # rather than by reference; see ``_restore_enum_array``.
        # Legacy NumPy pickles do not restore this attribute at all.
        enum = getattr(self, "possible_values", None)
        name = None if enum is None else (enum.__module__, enum.__qualname__)
        return _restore_enum_array, (self.view(numpy.ndarray), name, type(self))

    def _comparison_value(self, other: object) -> object:
        enum: type[Enum] | None = getattr(self, "possible_values", None)
        if enum is not None and isinstance(other, PythonEnum):
            if type(other) is not enum and not _matching_enums(enum, type(other)):
                # No integer category code equals NaN, even for an IntEnum.
                return numpy.nan
            # Separate loads can assign different indices to the same name.
            return enum[other.name].index
        return other

    def __eq__(self, other: object) -> numpy.ndarray | numpy.bool_:
        return self.view(numpy.ndarray) == self._comparison_value(other)

    def __ne__(self, other: object) -> numpy.ndarray | numpy.bool_:
        return self.view(numpy.ndarray) != self._comparison_value(other)

    def _forbidden_operation(self, other: Any) -> NoReturn:
        raise TypeError(
            "Forbidden operation. The only operations allowed on EnumArrays "
            "are '==' and '!='.",
        )

    def __array_ufunc__(
        self, ufunc: numpy.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> object:
        """Guard category codes and let NumPy dispatch supported operations."""
        outputs = typing.cast("tuple[object, ...]", kwargs.get("out") or ())
        where = kwargs.get("where")
        if (
            method == "__call__"
            and ufunc in (numpy.equal, numpy.not_equal)
            and any(value is self for value in inputs)
        ):
            inputs = tuple(self._comparison_value(value) for value in inputs)
        if ufunc in (numpy.invert, numpy.negative, numpy.subtract):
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
            kwargs["where"] = where.view(numpy.ndarray)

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

    def decode(self) -> NDArray[numpy.object_]:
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
        return numpy.select(
            [self == item.index for item in enum],
            # NumPy takes each enum item as a zero-dimensional object array.
            typing.cast("list[ArrayLike]", list(enum)),
        )

    def decode_to_str(self) -> NDArray[numpy.str_]:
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
        return numpy.select(
            [self == item.index for item in enum],
            [str(item.name) for item in enum],
            default="unknown",
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.decode()!s})"

    def __str__(self) -> str:
        return str(self.decode_to_str())


class _EnumArrayUfuncView(numpy.ndarray):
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
        array: numpy.ndarray,
        context: tuple[numpy.ufunc, tuple[object, ...], int] | None = None,
        return_scalar: object = None,
    ) -> numpy.ndarray:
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
