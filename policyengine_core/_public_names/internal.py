"""``@internal``, the mark of a method that only core's own code should call.

Core's classes and modules call each other's methods, and Python has no way to say
that such a method isn't for other packages: without a leading underscore it looks
public, and with one Ruff refuses the call from another class. ``@internal`` says it.
A marked method is listed under ``core_internal`` in ``public_names.json`` rather than
with its class's public members, ``policyengine-core check-usage`` reports another
package's use of it, and the API reference leaves it out. Core may change or remove it
in any release. ``docs/engineering/skills/public-names.md`` says when to use the mark.

The mark is an attribute on the function, so a marked method costs nothing to call. In
a test job, set the environment variable ``POLICYENGINE_CORE_WARN_INTERNAL_USE`` to
``1`` before core is imported: each call of a marked method from outside
``policyengine_core`` then gives a ``CoreInternalUseWarning``, also where
``check-usage`` can't tell what an object is. The warning is public, from
``policyengine_core`` and ``policyengine_core.country_api``, so that a package's tests
can turn it into an error.
"""

from __future__ import annotations

import functools
import inspect
import os
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

if TYPE_CHECKING:
    from collections.abc import Iterable
    from traceback import FrameSummary
    from types import FrameType

__all__ = [
    "WARNING_SETTING",
    "CoreInternalUseWarning",
    "internal",
    "is_internal",
    "without_wrappers",
]

_Function = TypeVar("_Function", bound=Callable[..., Any])
_Arguments = ParamSpec("_Arguments")
_Result = TypeVar("_Result")

CORE_PACKAGE = "policyengine_core"
MARK = "__core_internal__"
WARNING_SETTING = "POLICYENGINE_CORE_WARN_INTERNAL_USE"
# Read once, when core is imported, so that a call never has to look it up.
_WARNS = os.environ.get(WARNING_SETTING) == "1"


class CoreInternalUseWarning(UserWarning):
    """A call from another package of a method that is for core's own use.

    Given only when POLICYENGINE_CORE_WARN_INTERNAL_USE is 1. Core may change or
    remove such a method in any release.
    """


def internal(function: _Function) -> _Function:
    """Mark a method, or a property's getter, as for core's own use only.

    Put it directly on the function, under ``@property``, ``@staticmethod`` or
    ``@classmethod``. It returns the function that it is given, unless core was
    imported with the setting that turns the warnings on. Raise ``TypeError`` for
    anything that isn't a method.
    """
    if not inspect.isfunction(function):
        message = (
            "@internal marks a method's function: put it under @property, under "
            f"@staticmethod or under @classmethod. It was given {function!r}."
        )
        raise TypeError(message)
    if not _is_in_a_class(function):
        message = (
            f"@internal marks a method, and {function.__qualname__} isn't in a class. "
            "A module's function that is for core's own use is not exported by a "
            "public module, and needs no mark."
        )
        raise TypeError(message)
    setattr(function, MARK, True)
    marked = _warning_outside_core(function) if _WARNS else function
    return cast("_Function", marked)


def _is_in_a_class(function: Callable[..., Any]) -> bool:
    """Whether a class's body defines a function, rather than a module or a function."""
    around = function.__qualname__.rpartition(".")[0]
    return bool(around) and not around.endswith("<locals>")


def _warning_outside_core(
    function: Callable[_Arguments, _Result],
) -> Callable[_Arguments, _Result]:
    """Return ``function`` with a warning for each call from outside core."""
    message = (
        f"{function.__qualname__} is for policyengine-core's own use, and core may "
        "change or remove it in any release. Use one of core's public names instead."
    )

    @functools.wraps(function)
    def called(*args: _Arguments.args, **kwargs: _Arguments.kwargs) -> _Result:
        # This call's own frame gets no name here. With one it would hold itself, and
        # its callers' values with it, until Python's garbage collector runs.
        caller = getattr(inspect.currentframe(), "f_back", None)
        calls_back = 2
        # functools.cached_property calls its function from Python code of its own.
        while caller is not None and _module_of(caller) == functools.__name__:
            caller = caller.f_back
            calls_back += 1
        if caller is not None and not _is_core(_module_of(caller)):
            warnings.warn(message, CoreInternalUseWarning, stacklevel=calls_back)
        return function(*args, **kwargs)

    return called


def _module_of(frame: FrameType) -> str:
    return frame.f_globals.get("__name__", "")


def _is_core(module: str) -> bool:
    return module == CORE_PACKAGE or module.startswith(f"{CORE_PACKAGE}.")


def is_internal(member: object) -> bool:
    """Whether a class's member, as the class's ``__dict__`` holds it, has the mark."""
    if isinstance(member, property):
        member = member.fget
    elif isinstance(member, functools.cached_property):
        member = member.func
    elif isinstance(member, (staticmethod, classmethod)):
        member = member.__func__
    return getattr(member, MARK, False) is True


def without_wrappers(stack: Iterable[FrameSummary]) -> list[FrameSummary]:
    """Leave out of a call stack the calls that the warnings' setting adds."""
    added_in = internal.__code__.co_filename
    return [call for call in stack if call.filename != added_in]
