"""Core's one way to deprecate a name.

- ``CoreDeprecationWarning``: the warning of every deprecated name of core.
  It extends DeprecationWarning, so pytest shows it in other packages' tests
  and Python hides it from people who only run a model. It is public, from
  ``policyengine_core`` and ``policyengine_core.country_api``, so that code
  using core can filter it.
- ``deprecated``: ``typing_extensions.deprecated``, for a function, method,
  property or class. Pass ``category=CoreDeprecationWarning`` and the message
  ``deprecation_message`` gives, written out, since type checkers read only a
  literal message. Pyright and mypy then report each use of the name.
- ``warn_deprecated``: for what a decorator can't mark, such as a constant, an
  attribute, a way of calling a method or a key in a parameter file. With
  outside_core it points at the nearest caller outside core, for a name that
  core itself reads on its users' behalf.

Every deprecated name has an entry in deprecated_names.toml, from which each
message comes (rule core.compatibility.deprecated-names-recorded);
docs/engineering/skills/deprecations.md says how to deprecate each kind of
name. The helper isn't public: country packages deprecate their own names
with their own tools. Python's own warnings.deprecated exists only from
Python 3.13, so core uses typing_extensions' on every version.
"""

from __future__ import annotations

import functools
import inspect
import types
import warnings
from typing import TYPE_CHECKING

from typing_extensions import deprecated

from policyengine_core._public_names.deprecated_names import (
    NO_REPLACEMENT,
    RECORD_FILE,
    read_record,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from policyengine_core._public_names.deprecated_names import DeprecatedName

__all__ = [
    "CoreDeprecationWarning",
    "deprecated",
    "deprecated_names",
    "deprecation_message",
    "warn_deprecated",
]


class CoreDeprecationWarning(DeprecationWarning):
    """A deprecated name of policyengine-core, which a later release removes.

    The name keeps working, with this warning, for at least 90 days after the
    first release that warns.
    """


@functools.cache
def deprecated_names() -> Mapping[str, DeprecatedName]:
    """Return the record of deprecated names, read once from deprecated_names.toml."""
    return types.MappingProxyType(read_record(RECORD_FILE.read_text(encoding="utf-8")))


def deprecation_message(name: str) -> str:
    """Return the warning's message for the recorded name ``name``.

    Raise KeyError when the record has no entry for it.
    """
    entry = deprecated_names().get(name)
    if entry is None:
        message = (
            f"{name} has no entry in {RECORD_FILE.name}: add one, as "
            "docs/engineering/skills/deprecations.md says"
        )
        raise KeyError(message)
    message = f"{entry.name} is deprecated and will be removed in a later release"
    if entry.replacement == NO_REPLACEMENT:
        return f"{message}. It has no replacement."
    return f"{message}: use {entry.replacement} instead."


# The packages whose functions don't count as callers outside core: core, Python's
# import system, and the module that holds the function ``deprecated`` puts
# around a marked one (typing_extensions, warnings from Python 3.13, _py_warnings
# from 3.14).
_NO_CALLERS = frozenset(
    {
        "policyengine_core",
        "importlib",
        "typing_extensions",
        "warnings",
        "_py_warnings",
    }
)


def _caller_outside_core(methods_of: object | None) -> types.FrameType | None:
    """Return the frame of the nearest caller outside core, or None.

    Python's import system doesn't count as a caller, so that a module core
    runs by importing it finds what imports it. Nor does the function that
    ``deprecated`` puts around a marked one, nor a function whose ``self`` is
    ``methods_of``.
    """
    frame = inspect.currentframe()
    while frame is not None:
        package = str(frame.f_globals.get("__name__", "")).partition(".")[0]
        if package not in _NO_CALLERS and (
            methods_of is None or frame.f_locals.get("self") is not methods_of
        ):
            return frame
        frame = frame.f_back
    return None


def warn_deprecated(
    name: str,
    stacklevel: int = 2,
    *,
    outside_core: bool = False,
    methods_of: object | None = None,
) -> None:
    """Warn that the recorded name ``name`` is deprecated, with the record's message.

    ``stacklevel`` counts as warnings.warn's does, from the function that calls
    warn_deprecated: 2, the default, attributes the warning to that function's
    caller. Raise KeyError when the record has no entry for ``name``.

    ``outside_core`` attributes the warning to the nearest caller outside core
    instead, however many of core's functions lie between; ``stacklevel`` then
    counts only if there is no such caller. Use it for what core reads on its
    users' behalf, such as a key in a country package's parameter files. The
    error filter in pytest.ini doesn't catch core's own use of such a name, so
    don't use this where core could stop using the name. ``methods_of`` is an
    object whose methods don't count as callers either: a simulation, whose
    class a country package extends, for a setting its user made.
    """
    message = deprecation_message(name)
    caller = _caller_outside_core(methods_of) if outside_core else None
    if caller is None:
        warnings.warn(message, CoreDeprecationWarning, stacklevel=stacklevel + 1)
        return
    warnings.warn_explicit(
        message,
        CoreDeprecationWarning,
        filename=caller.f_code.co_filename,
        lineno=caller.f_lineno,
        # As warnings.warn does. With None, warn_explicit gives no warning.
        module=caller.f_globals.get("__name__", "<string>"),
        registry=caller.f_globals.setdefault("__warningregistry__", {}),
    )
