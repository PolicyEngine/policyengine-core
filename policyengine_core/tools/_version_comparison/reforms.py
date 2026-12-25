"""Read the reform files given with ``--reform``.

A reform file is YAML or JSON in one of two forms:

- A mapping with a ``reforms`` list. Each entry is named by its ``id`` (or,
  without one, its ``name``) and may hold ``parameters``, a mapping of
  parameter paths to new values, and ``scale``, a mapping of parameter paths
  to factors that multiply each compared year's current-law value. Other keys
  are ignored, so files written for other tools can be read as they are.
- A mapping of parameter paths to values, as ``Simulation(reform=...)``
  accepts. It is one reform, named after the file.

A parameter value is either one value for every period or a mapping of
periods (``"2026-01-01"`` or ``"2026-01-01.2026-12-31"``) to values.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from collections.abc import Iterable


class ReformFileError(ValueError):
    """A reform file is not in the expected form."""


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


def _mapping(value: object, path: Path, where: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        msg = f"{path}: {where} must be a mapping"
        raise ReformFileError(msg)
    return value


def _reforms_in(path: Path) -> list:
    try:
        contents = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        msg = f"{path}: not valid YAML: {error}"
        raise ReformFileError(msg) from error
    if not isinstance(contents, dict):
        msg = f"{path}: expected a mapping at the top level"
        raise ReformFileError(msg)
    if "reforms" not in contents:
        return [(path.stem, {"parameters": contents, "scale": {}})]
    entries = contents["reforms"]
    if not isinstance(entries, list):
        msg = f"{path}: reforms must be a list"
        raise ReformFileError(msg)
    found = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            msg = f"{path}: reform {position + 1} must be a mapping"
            raise ReformFileError(msg)
        name = entry.get("id") or entry.get("name")
        if not isinstance(name, str) or not name:
            msg = f"{path}: reform {position + 1} needs an id or name"
            raise ReformFileError(msg)
        parameters = _mapping(entry.get("parameters"), path, f"{name}: parameters")
        scale = _mapping(entry.get("scale"), path, f"{name}: scale")
        try:
            scale = {key: float(factor) for key, factor in scale.items()}
        except (TypeError, ValueError) as error:
            msg = f"{path}: {name}: scale factors must be numbers"
            raise ReformFileError(msg) from error
        found.append((name, {"parameters": parameters, "scale": scale}))
    return found


def read_reform_files(paths: Iterable[str | Path]) -> dict:
    """Read every reform in these files, keyed by reform name."""
    reforms: dict = {}
    for given_path in paths:
        path = Path(given_path)
        for name, reform in _reforms_in(path):
            if not reform["parameters"] and not reform["scale"]:
                msg = f"{path}: reform {name!r} changes nothing"
                raise ReformFileError(msg)
            if name in reforms:
                msg = f"{path}: the reform name {name!r} is used twice"
                raise ReformFileError(msg)
            reforms[name] = _json_ready(reform)
    return reforms
