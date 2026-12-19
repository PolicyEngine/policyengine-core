"""Parse inputs to boolean variables."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def read_boolean_input(name: str, value: ArrayLike) -> NDArray[np.bool_]:
    """Read boolean inputs without treating missing values or text as truthy.

    Raises ValueError for missing or masked values, structured arrays, and text
    other than true, false, 1 or 0.
    """
    missing = (
        f'Unable to set value for variable "{name}", as the input contains NaN values.'
    )
    # asarray discards the mask and exposes the data under it.
    if np.ma.is_masked(value):
        raise ValueError(missing)
    if isinstance(value, np.ndarray) and value.dtype == bool:
        return value
    # Keep mixed lists from turning numbers and NaN into strings.
    dtype = object if isinstance(value, (list, tuple)) else None
    array = np.asarray(value, dtype=dtype)
    if array.dtype.names is not None:
        message = (
            f'Unable to set value for variable "{name}" from a structured '
            "array. Pass the flag column on its own."
        )
        raise ValueError(message)
    if array.dtype.kind not in "OUST":
        if array.dtype.kind not in "biuV" and np.any(pd.isna(array)):
            raise ValueError(missing)
        return array.astype(bool, copy=False)
    return _parse_boolean_cells(name, array, missing)


def _parse_boolean_cells(
    name: str, array: np.ndarray, missing: str
) -> NDArray[np.bool_]:
    result = np.empty(array.shape, dtype=bool)
    # StringDType returns its declared missing object when indexed.
    na_object = getattr(array.dtype, "na_object", None)
    for index, raw in enumerate(array.flat):
        if raw is na_object or np.ma.is_masked(raw):
            raise ValueError(missing)
        item = raw[()] if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw
        if isinstance(item, bytes):
            item = item.decode(errors="replace")
        if isinstance(item, str):
            text = item.strip().lower()
            if text not in ("true", "false", "1", "0"):
                message = (
                    f'Unable to set value for variable "{name}": '
                    f"{str(item)!r} is not true, false, 1 or 0."
                )
                raise ValueError(message)
            item = text in ("true", "1")
        elif pd.isna(item):
            raise ValueError(missing)
        result.flat[index] = item
    return result
