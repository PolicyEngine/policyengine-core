"""Find deprecated keys in a package's parameter files."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import yaml

from policyengine_core.parameters import config
from policyengine_core.parameters._todays_uprating_forms import is_todays_form
from policyengine_core.tools._usage_check.files import SourceError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from policyengine_core._public_names.deprecated_names import DeprecatedName

# The keys of a parameter's or a bracket's metadata that hold an uprating block.
UPRATING_KEYS = frozenset({"uprating", "threshold_uprating"})
# The entries that have a name in words: the keys above the deprecated one, its names,
# and, where only some of what it holds is deprecated, whether a value is.
ENTRIES_BY_FORM: dict[
    str, tuple[tuple[str, ...], frozenset[str], Callable[[object], bool] | None]
] = {
    "An older form of `uprating` metadata in a parameter file": (
        (),
        UPRATING_KEYS,
        is_todays_form,
    ),
    "The key `average_rate` in a parameter file": (
        ("brackets",),
        frozenset({"average_rate"}),
        None,
    ),
}


@dataclass(frozen=True)
class DeprecatedKey:
    """An entry of the kind ``parameter key``, and the keys that it is about."""

    entry: DeprecatedName
    # The keys above the last one, from the outermost.
    above: tuple[str, ...]
    names: frozenset[str]
    is_deprecated: Callable[[object], bool] | None

    @classmethod
    def of(cls, entry: DeprecatedName) -> DeprecatedKey:
        """Read an entry's name: words, a key, or nested keys joined by dots."""
        if entry.name in ENTRIES_BY_FORM:
            return cls(entry, *ENTRIES_BY_FORM[entry.name])
        *above, name = entry.name.split(".")
        return cls(entry, tuple(above), frozenset({name}), None)

    def matches(self, path: tuple[str, ...], value: object) -> bool:
        """Whether a key, by its path in the file, is deprecated with this value."""
        *before, name = path
        if name not in self.names:
            return False
        if self.is_deprecated is not None:
            # A folder of parameters can have a member of the same name.
            return "metadata" in before and self.is_deprecated(value)
        # The path of a bracket's key holds the bracket's number.
        named = [each for each in before if not each.isdigit()]
        return not self.above or tuple(named[-len(self.above) :]) == self.above


def deprecated_keys(
    file: Path, printed_path: str, entries: Iterable[DeprecatedKey]
) -> Iterator[tuple[tuple[str, ...], DeprecatedName]]:
    """Yield the path of each deprecated key in a file, with its entry."""
    if not file.is_file():
        # A link to a file that is gone.
        return
    try:
        content = file.read_bytes()
    except OSError as error:
        message = f"can't read {printed_path}: {error}"
        raise SourceError(message) from error
    searched = [
        each for each in entries if any(name.encode() in content for name in each.names)
    ]
    for path, value in _read(content) if searched else ():
        for each in searched:
            if each.matches(path, value):
                yield path, each.entry


def _read(content: bytes) -> list[tuple[tuple[str, ...], object]]:
    """Return every key of a parameter file, by its path, with what it holds.

    The file is read as core reads it. One that core can't load, such as a template or
    several documents in one file, holds no parameter, so it has no key.
    """
    loader = config.Loader(content)
    try:
        return list(_keys(loader.get_single_data(), ()))
    except (ValueError, LookupError, yaml.YAMLError, RecursionError):
        return []
    finally:
        loader.dispose()


def _keys(
    value: object, path: tuple[str, ...]
) -> Iterator[tuple[tuple[str, ...], object]]:
    """Yield every key of a document, by its path, with what it holds."""
    items: Iterable[tuple[object, object]] = ()
    if isinstance(value, dict):
        items = value.items()
        for key, held in items:
            yield (*path, str(key)), held
    elif isinstance(value, list):
        items = enumerate(value)
    for key, held in items:
        yield from _keys(held, (*path, str(key)))
