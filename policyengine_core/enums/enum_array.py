from __future__ import annotations

import importlib
import operator
import typing
from enum import Enum as PythonEnum
from typing import Any, NoReturn, Optional, Tuple, Type

import numpy

if typing.TYPE_CHECKING:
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


def _same_enum_value(first: PythonEnum, second: PythonEnum) -> bool:
    first_value, second_value = first.value, second.value
    if type(first_value) is not type(second_value):
        return False
    # A plain object carries only identity, which is fresh on each execution
    # of the declaration. Its alias relationships are checked separately.
    if first_value is second_value or type(first_value) is object:
        return True
    try:
        equal = first_value == second_value
    except (TypeError, ValueError):
        return False
    return isinstance(equal, (bool, numpy.bool_)) and bool(equal)


def _same_enum_definition(first: type[PythonEnum], second: type[PythonEnum]) -> bool:
    site = vars(first).get("__enum_definition_site__")
    if site is None or site != vars(second).get("__enum_definition_site__"):
        return False
    if tuple(map(id, first.__bases__)) != tuple(map(id, second.__bases__)):
        return False

    first_members, second_members = first.__members__, second.__members__
    if first_members.keys() != second_members.keys():
        return False

    # Compare alias groups by member identity within each definition. Either
    # load may choose a different canonical spelling for the same group.
    for name, first_member in first_members.items():
        second_member = second_members[name]
        if (
            first_members[second_member.name] is not first_member
            or second_members[first_member.name] is not second_member
            or not _same_enum_value(first_member, second_member)
        ):
            return False
    return True


class EnumArray(numpy.ndarray):
    """Numpy array subclass representing an array of enum items.

    EnumArrays are encoded as ``int`` arrays to improve performance
    """

    # Subclassing ndarray is a little tricky.
    # To read more about the two following methods, see:
    # https://docs.scipy.org/doc/numpy-1.13.0/user/basics.subclassing.html#slightly-more-realistic-example-attribute-added-to-existing-array.
    def __new__(
        cls,
        input_array: numpy.int_,
        possible_values: type[Enum] | None = None,
    ) -> EnumArray:
        obj = numpy.asarray(input_array).view(cls)
        obj.possible_values = possible_values
        return obj

    # See previous comment
    def __array_finalize__(self, obj: numpy.int_ | None) -> None:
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

    def __eq__(self, other: object) -> numpy.ndarray | numpy.bool_:
        codes = self.view(numpy.ndarray)
        enum: type[Enum] | None = getattr(self, "possible_values", None)
        if enum is None or not isinstance(other, PythonEnum):
            return codes == other

        # Core can execute the same enum declaration in multiple modules.
        if type(other) is enum or _same_enum_definition(enum, type(other)):
            return codes == enum[other.name].index

        # NumPy can treat an enum with an integer or string mixin as a raw value.
        return numpy.zeros(codes.shape, dtype=bool)

    def __ne__(self, other: object) -> numpy.ndarray | numpy.bool_:
        return numpy.logical_not(self == other)

    def _forbidden_operation(self, other: Any) -> NoReturn:
        raise TypeError(
            "Forbidden operation. The only operations allowed on EnumArrays "
            "are '==' and '!='.",
        )

    __add__ = _forbidden_operation
    __mul__ = _forbidden_operation
    __lt__ = _forbidden_operation
    __le__ = _forbidden_operation
    __gt__ = _forbidden_operation
    __ge__ = _forbidden_operation
    __and__ = _forbidden_operation
    __or__ = _forbidden_operation

    def decode(self) -> numpy.object_:
        """Return the array of enum items corresponding to self.

        For instance:

        >>> enum_array = household('housing_occupancy_status', period)
        >>> enum_array[0]
        >>> 2  # Encoded value
        >>> enum_array.decode()[0]
        <HousingOccupancyStatus.free_lodger: 'Free lodger'>

        Decoded value: enum item
        """
        return numpy.select(
            [self == item.index for item in self.possible_values],
            list(self.possible_values),
        )

    def decode_to_str(self) -> numpy.str_:
        """Return the array of string identifiers corresponding to self.

        For instance:

        >>> enum_array = household('housing_occupancy_status', period)
        >>> enum_array[0]
        >>> 2  # Encoded value
        >>> enum_array.decode_to_str()[0]
        'free_lodger'  # String identifier
        """
        return numpy.select(
            [self == item.index for item in self.possible_values],
            [str(item.name) for item in self.possible_values],
            default="unknown",
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.decode()!s})"

    def __str__(self) -> str:
        return str(self.decode_to_str())
