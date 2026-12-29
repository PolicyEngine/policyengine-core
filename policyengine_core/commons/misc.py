"""Helpers to make an empty instance of an object's class and to print arrays."""

from typing import TypeVar

from policyengine_core.types import ArrayType

T = TypeVar("T")


def empty_clone(original: T) -> T:
    """Create an empty instance of the same class of the original object.

    The instance is made with ``object.__new__``, without calling
    ``__init__``, so it has no instance attributes. A subclass of a built-in
    type such as ``list`` raises ``TypeError``, as ``object.__new__`` does for
    it.

    Args:
        original: An object to clone.

    Returns:
        The cloned, empty, object.

    Examples:
        >>> Foo = type("Foo", (), {})
        >>> foo = Foo()
        >>> foo.items = [1, 2, 3]

        >>> bar = empty_clone(foo)
        >>> vars(bar)
        {}

        >>> isinstance(bar, Foo)
        True

    """
    return object.__new__(original.__class__)


def stringify_array(array: ArrayType) -> str:
    """Generate a clean string representation of a numpy array.

    Args:
        array: An array.

    Returns:
        :obj:`str`:
        "None" if the ``array`` is None, the stringified ``array`` otherwise.

    Examples:
        >>> import numpy
        >>> stringify_array(None)
        'None'

        >>> array = numpy.array([10, 20.])
        >>> stringify_array(array)
        '[10.0, 20.0]'

        >>> array = numpy.array(["10", "Twenty"])
        >>> stringify_array(array)
        '[10, Twenty]'

        >>> array = numpy.array([list, dict(), stringify_array])
        >>> stringify_array(array)
        "[<class 'list'>, {}, <function stringify_array...]"

    """
    if array is None:
        return "None"

    return f"[{', '.join(str(cell) for cell in array)}]"
