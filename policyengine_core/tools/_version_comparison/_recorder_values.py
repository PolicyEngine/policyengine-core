"""Exact, JSON-safe forms of values and arrays, and the record files."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from policyengine_core.variables import Variable

RECORD_FORMAT = 1
CURRENT_LAW = "current law"
# The arrays a record lists for a household run keep their values; a
# population run keeps a digest and a summary of each array instead.
SUMMARY_KEYS = ("count", "sum", "minimum", "maximum", "nan_count", "nonzero_count")
_MEMORY_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


# Exact, JSON-safe forms of values


def canonical(value: object) -> object:
    """Return an exact JSON form of a parameter, metadata or array element value.

    Floats keep their ``repr``, which reads back to the same float. JSON has no
    NaN or infinity, so those are written as ``{"float": "nan"}``. Anything
    else that is not a JSON type is written as its ``repr`` without memory
    addresses.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        exact = not (math.isnan(value) or math.isinf(value))
        return value if exact else {"float": repr(value)}
    collection = _canonical_collection(value)
    if collection is not None:
        return collection
    return {"repr": _MEMORY_ADDRESS.sub("", repr(value))}


def _canonical_collection(value: object) -> dict | list | None:
    """Return the canonical form of a dict, list, tuple, array or set.

    Return None for a value of any other type.
    """
    if isinstance(value, dict):
        return {str(key): canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    if isinstance(value, np.ndarray):
        return [canonical(item) for item in value.tolist()]
    if isinstance(value, (set, frozenset)):
        # A set's order depends on the process's string hashing.
        return sorted((canonical(item) for item in value), key=canonical_text)
    return None


def canonical_text(value: object) -> str:
    """Return the text two canonical values are compared by.

    1 and 1.0, or 0.0 and -0.0, differ here though Python's ``==`` calls them
    equal.
    """
    return json.dumps(value, sort_keys=True)


def _digest(*parts: object) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else str(part).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def describe_array(
    values: Any,  # noqa: ANN401  # any array; EnumArray methods are called after hasattr
    *,
    keep_values: bool = False,
) -> dict:
    """Describe an array for the comparison.

    ``digest`` decides equality: it covers the data type, the shape and the
    bytes, so NaN matches NaN only with the same bits, and -0.0 differs from
    0.0. Enum arrays are compared by member name, whatever their indices; text
    and object arrays by their elements' values. ``value_digest`` leaves the
    data type out, so a data-type change with equal values can be told apart.
    """
    possible_values = getattr(values, "possible_values", None)
    if possible_values is not None and hasattr(values, "decode_to_str"):
        names = [str(name) for name in np.asarray(values.decode_to_str()).tolist()]
        shape = list(np.shape(values))
        text = canonical_text(names)
        description = {
            "kind": "enum",
            "dtype": "enum",
            "shape": shape,
            "digest": _digest("enum", shape, text),
            "value_digest": _digest("enum", shape, text),
            "summary": {"count": len(names)},
        }
        if keep_values:
            description["values"] = names
        return description

    array = np.asarray(values)
    shape = list(array.shape)
    if array.dtype.kind in "biufc":
        contiguous = np.ascontiguousarray(array)
        as_float = (
            contiguous.astype(np.float64) if array.dtype.kind != "c" else contiguous
        )
        description = {
            "kind": "number",
            "dtype": array.dtype.str,
            "shape": shape,
            "digest": _digest(array.dtype.str, shape, contiguous.tobytes()),
            "value_digest": _digest(
                "number", shape, np.ascontiguousarray(as_float).tobytes()
            ),
            "summary": _numeric_summary(array),
        }
    else:
        elements = canonical(array.tolist())
        text = canonical_text(elements)
        description = {
            "kind": "other",
            "dtype": array.dtype.str,
            "shape": shape,
            "digest": _digest(array.dtype.str, shape, text),
            "value_digest": _digest("other", shape, canonical_text(_as_text(elements))),
            "summary": {"count": int(array.size)},
        }
    if keep_values:
        description["values"] = canonical(array.tolist())
    return description


def _as_text(elements: object) -> object:
    if isinstance(elements, list):
        return [_as_text(element) for element in elements]
    return elements if isinstance(elements, str) else canonical_text(elements)


def _numeric_summary(array: np.ndarray) -> dict:
    if array.size == 0:
        return {"count": 0}
    values = array.astype(np.float64) if array.dtype.kind in "biu" else array
    if array.dtype.kind == "c":
        return {"count": int(array.size)}
    finite = values[~np.isnan(values)]
    return {
        "count": int(array.size),
        "sum": canonical(float(np.sum(finite))),
        "minimum": canonical(float(np.min(finite))) if finite.size else None,
        "maximum": canonical(float(np.max(finite))) if finite.size else None,
        "nan_count": int(np.isnan(values).sum()),
        "nonzero_count": int(np.count_nonzero(array)),
    }


def describe_error(error: BaseException) -> dict:
    return {
        "type": type(error).__name__,
        "message": _MEMORY_ADDRESS.sub("", str(error)),
    }


def _period_unit(variable: Variable) -> str:
    unit = variable.definition_period
    return str(getattr(unit, "value", unit))


def write_record(directory: str | Path, name: str, data: dict) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path
