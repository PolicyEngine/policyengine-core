"""Partial inputs: values supplied for some records of a variable.

The variable's formula calculates the other records. An input for a variable
that can be calculated (it has a formula, ``adds`` or ``subtracts``), of an
entity that takes partial inputs (``Entity.takes_partial_inputs``: root
entities, and people or their groups the country builds with
``takes_partial_inputs=True``), may mark some records as not supplied:
with a ``supplied`` mask given to ``set_input``, ``null`` in a situation, or a
missing value in a table loaded with ``missing="not_supplied"``. The holder
keeps the supplied values and the mask for that period and branch, apart from
its storage. When the simulation calculates the variable for that period, it runs
the formula for every record, then puts the supplied values back where the
mask is true (after ``defined_for``), so a supplied value stands wherever an
input for every record would.

A missing value (``NaN``) in an array still raises, as before: it may be a
fault in the data, so leaving it to the formula takes the caller's word. A
variable that cannot be calculated takes the default for the records left out,
and the mask says which they are.

A value for a longer period than the variable's (a year for a monthly one) is
spread by the variable's ``set_input`` helper, and each period it stores keeps
the mask.

Until it is calculated, a partial input is not one value per record.
``Holder.get_known_periods`` lists it, and ``Holder.get_array`` raises
``PartialInputError`` for it, so that code reading the holder cannot take it
for no input and lose the values supplied.

People and their groups take none unless the country opts in, because country
packages read their inputs through those two methods (to move
``employment_income`` to the variable it derives from, or to keep inputs when
they reset a simulation) and expect an array. Where it opts in, a person or
group that a situation leaves out of a variable is treated as one given
``null`` (see ``left_out_is_calculated``).
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from policyengine_core import holders, periods
from policyengine_core.enums import Enum, EnumArray

if TYPE_CHECKING:
    from collections.abc import Callable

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


def left_out_is_calculated(entity: object) -> bool:
    """Say whether leaving a record out of a situation is like giving ``null``.

    It is for people and groups that take partial inputs. A root entity's
    record that leaves a variable out supplies the default.
    """
    return bool(getattr(entity, "takes_partial_inputs", False)) and not getattr(
        entity, "is_root", False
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
            f"{variable.name} has a formula, and the {variable.entity.plural} "
            "take no partial inputs: only a root entity's variable, or one of "
            "an entity built with takes_partial_inputs=True, can be supplied "
            "for some records and calculated for the others. Give a value for "
            f"each of the {variable.entity.plural}."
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


#: What a table's missing values mean (see ``Simulation.set_inputs_from_table``).
MISSING_OPTIONS = ("error", "not_supplied")


def check_missing_option(missing: str) -> None:
    """Refuse a ``missing`` option that is not one of ``MISSING_OPTIONS``.

    Raises:
        ValueError: if it is not.

    """
    if missing not in MISSING_OPTIONS:
        message = (
            f"missing must be one of {', '.join(map(repr, MISSING_OPTIONS))}, "
            f"not {missing!r}."
        )
        raise ValueError(message)


def supplied_mask(variable: "Variable", supplied: object | None) -> np.ndarray | None:
    """Give the mask of the records that supply a value; ``None`` when all do.

    Raises:
        ValueError: if ``supplied`` leaves records out of an input to a
            variable that takes no mask (see ``check_takes_mask``).

    """
    if supplied is None:
        return None
    mask = np.asarray(supplied, dtype=bool)
    if mask.all():
        return None
    check_takes_mask(variable)
    return mask


def spreads(variable: "Variable", period: "Period") -> bool:
    """Say whether an input for ``period`` is spread over shorter periods.

    Raises:
        ValueError: if it would be, but the variable has no ``set_input``
            helper to spread it.

    """
    if variable.definition_period == periods.ETERNITY:
        return False
    if period.unit == variable.definition_period:
        return False
    if variable.set_input is None:
        message = (
            f"{variable.name} is defined for each {variable.definition_period} "
            f"and has no set_input helper to spread a value for {period} over "
            "them."
        )
        raise ValueError(message)
    return True


def _divided_defaults(
    holder: "Holder",
    period: "Period",
    partial: "tuple[np.ndarray, ArrayLike]",
    branch_name: str,
) -> "ArrayLike":
    """Give records that supply nothing the total that divides into the default.

    ``set_input_divide_by_period`` shares what is left of each record's total
    after the inputs it finds. A record that supplies none must not be refused
    for a total that cannot be shared, nor get part of the default.
    """
    mask, values = partial
    variable = holder.variable
    if variable.set_input is not holders.set_input_divide_by_period or (
        variable.value_type not in (float, int)
    ):
        return values
    totals = np.array(values)
    if totals.dtype != np.float32:
        totals = totals.astype(np.float64)
    left_out = np.zeros(len(totals))
    for when in holder.input_subperiods(period):
        known = holders.helpers.get_stored_input(holder, when, branch_name)
        left_out += np.asarray(
            variable.default_value if known is None else known, dtype=np.float64
        )
    totals[~mask] = left_out[~mask]
    return totals


def set_supplied(
    holder: "Holder",
    period: "Period",
    partial: "tuple[np.ndarray, ArrayLike]",
    store: "Callable[[Period, ArrayLike], None]",
    branch_name: str = "default",
) -> None:
    """Store an input for ``period``, then mark the records that supplied it.

    ``partial`` holds their mask and the values, with the default outside the
    mask. ``store`` stores the values: through the holder's ``set_input``, or a
    simulation's, which a package may replace.
    A value for a longer period is spread by the variable's helper, and each
    period it stores now keeps the mask; one an input was already given for
    keeps that input, as the helper does. An input for the same period
    replaces what this one spread.
    """
    mask, values = partial
    if not spreads(holder.variable, period):
        store(period, values)
        holder.mark_supplied(period, mask, branch_name)
        return
    # What an input for the same period spread before is replaced.
    replaced = set(holder.spread_from(period, branch_name))
    before = own_inputs(holder, branch_name) - replaced
    store(period, _divided_defaults(holder, period, partial, branch_name))
    unit = holder.variable.definition_period
    for when in own_inputs(holder, branch_name):
        if when not in before and when.unit == unit and period.contains(when):
            holder.mark_supplied(when, mask, branch_name)
            holder.note_spread(when, period, branch_name)


def own_inputs(holder: "Holder", branch_name: str) -> "set[Period]":
    """Give the periods with an input stored under ``branch_name`` itself.

    A ``set_input`` helper keeps those, and only those: on a branch, it
    replaces an input the branch reads from its parent.
    """
    return {
        when
        for when in holder.get_input_periods(branch_name)
        if holders.helpers.get_stored_input(holder, when, branch_name) is not None
    }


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
