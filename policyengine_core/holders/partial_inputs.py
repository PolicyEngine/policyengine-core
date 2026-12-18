"""Partial inputs: values supplied for some records of a variable.

The variable's formula calculates the other records. An input array for a
variable that can be calculated (it has a formula, ``adds`` or ``subtracts``),
of an entity that takes partial inputs (``Entity.takes_partial_inputs``: root
entities, not people or their groups), may mark some records as not supplied:
``NaN`` or ``None`` in the array, or an explicit ``supplied`` mask given to
``set_input``. The holder keeps the supplied values and the mask for that
period and branch, apart from its
storage. When the simulation calculates the variable for that period, it runs
the formula for every record, then puts the supplied values back where the
mask is true (after ``defined_for``), so a supplied value stands wherever an
input for every record would.

Before this, a missing value in a numeric input raised an error, so an input
that was valid before means what it meant before. A variable that cannot be
calculated takes no partial input: a missing value there still raises.

Until it is calculated, a partial input is not one value per record.
``Holder.get_known_periods`` lists it, and ``Holder.get_array`` raises
``PartialInputError`` for it, so that code reading the holder cannot take it
for no input and lose the values supplied.

People and their groups take none: country packages read their inputs through
those two methods (to move ``employment_income`` to the variable it derives
from, or to keep inputs when they reset a simulation) and expect an array.
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from policyengine_core.enums import Enum, EnumArray

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.holders.holder import Holder
    from policyengine_core.periods import Period
    from policyengine_core.variables import Variable


def can_calculate(variable: "Variable") -> bool:
    """Say whether a formula can give ``variable`` to records not supplying it."""
    return bool(
        getattr(variable, "formulas", None)
        or getattr(variable, "adds", None)
        or getattr(variable, "subtracts", None)
    )


def takes_partial_input(variable: "Variable") -> bool:
    """Say whether ``variable`` can be supplied for some records only."""
    return can_calculate(variable) and bool(
        getattr(variable.entity, "takes_partial_inputs", False)
    )


def check_takes_mask(variable: "Variable") -> None:
    """Refuse a mask of the records that supply ``variable``, if it takes none.

    A variable that cannot be calculated takes one for any entity: its input
    is stored for every record, with the default for those outside the mask.

    Raises:
        ValueError: if a formula can calculate the variable, but its entity
            takes no partial inputs.

    """
    if can_calculate(variable) and not takes_partial_input(variable):
        message = (
            f"{variable.name} has a formula, and only a root entity's variable "
            f"with one can be supplied for some records and calculated for the "
            f"others. Give a value for each of the {variable.entity.plural}."
        )
        raise ValueError(message)


def missing_values(values: object) -> np.ndarray | None:
    """Mark the records whose value is missing (``NaN`` or ``None``).

    ``None`` if no record's is, or if the values are not one per record.
    Only float and object arrays can hold a missing value, so others are not
    scanned.
    """
    if isinstance(values, (list, tuple)):
        array = np.asarray(values, dtype=object)
    else:
        dtype = getattr(values, "dtype", None)
        if dtype is None or getattr(dtype, "kind", None) not in ("f", "O"):
            return None
        array = np.asarray(values)
    if array.ndim != 1 or len(array) == 0:
        return None
    if array.dtype.kind == "f":
        missing = np.isnan(array)
    else:
        missing = np.asarray(pd.isna(array), dtype=bool)
    return missing if missing.any() else None


def supplied_mask(
    variable: "Variable", values: object, supplied: object | None
) -> np.ndarray | None:
    """Mark the records that supply ``values``; ``None`` when they all do.

    ``supplied``, if given, is the mask itself, for any variable. Without
    it, a missing value marks a record as not supplied, for a variable that
    takes a partial input; for any other, it is an error, as before.

    Raises:
        ValueError: if ``supplied`` leaves records out of an input to a
            variable that takes no mask (see ``check_takes_mask``).

    """
    if supplied is not None:
        mask = np.asarray(supplied, dtype=bool)
        if mask.all():
            return None
        check_takes_mask(variable)
        return mask
    if not takes_partial_input(variable):
        return None
    missing = missing_values(values)
    # With every value missing nothing is supplied: that stays an error, as
    # before, rather than an input that sets nothing.
    if missing is None or missing.all():
        return None
    return ~missing


def fill_missing(variable: "Variable", values: object, mask: np.ndarray) -> list:
    """Give each record outside ``mask`` the variable's default.

    The result is ready to cast to the variable's type.
    """
    array = np.asarray(values, dtype=object).copy()
    default = variable.default_value
    if variable.value_type == Enum and isinstance(default, Enum):
        # The default in the form the supplied values take: an index among
        # indices, a name among names.
        supplied = array[mask]
        numbers = len(supplied) and all(
            isinstance(value, (int, float, np.integer, np.floating))
            for value in supplied
        )
        default = default.index if numbers else default.name
        if numbers:
            array[mask] = [int(value) for value in supplied]
    array[~mask] = default
    return array.tolist()


def merge(
    holder: "Holder", array: "ArrayLike", period: "Period", branch_name: str
) -> "ArrayLike":
    """Put supplied values back into ``array``, calculated for ``period``.

    Only where the holder has a partial input for the period.
    """
    partial = holder.get_partial_input(period, branch_name)
    if partial is None:
        return array
    mask, values = partial
    # A copy keeps an EnumArray's possible values.
    merged = (
        array.copy()
        if isinstance(array, EnumArray)
        else np.asarray(array).astype(holder.variable.dtype)
    )
    np.copyto(merged, np.asarray(values).astype(merged.dtype), where=mask)
    return merged


def enum_names(variable: "Variable", indices: object) -> np.ndarray:
    """Give the names of an enum variable's values, stored as indices."""
    names = np.asarray([item.name for item in variable.possible_values], dtype=object)
    return names[np.asarray(indices, dtype=int)]


def exported(
    holder: "Holder", partial: tuple, *, decode_enums: bool = False
) -> np.ndarray:
    """Export a partial input as one value per record.

    A record that does not supply it is missing: ``NaN`` for a number,
    ``None`` otherwise. An enum value is its index, as stored, or with
    ``decode_enums`` its name.
    """
    mask, values = partial
    variable = holder.variable
    if variable.value_type in (float, int):
        return np.where(mask, values.astype(float), np.nan)
    if variable.value_type == Enum and decode_enums:
        out = enum_names(variable, values)
    else:
        out = np.asarray(values, dtype=object)
    out = out.astype(object)
    out[~mask] = None
    return out
