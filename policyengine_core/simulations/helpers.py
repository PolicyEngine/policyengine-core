"""Functions that simulation building and variables' ``calculate_output`` use.

``check_type`` and ``transform_to_strict_syntax`` check and normalise parts of
a situation dictionary, and the ``calculate_output_*`` functions are values a
variable can give as its ``calculate_output``.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from numpy.typing import ArrayLike

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.errors import SituationParsingError
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from policyengine_core.simulations.simulation import Simulation


def calculate_output_add(
    simulation: "Simulation", variable_name: str, period: Period
) -> ArrayLike:
    """Return ``simulation.calculate_add`` of ``variable_name`` over ``period``.

    A variable that gives this function as its ``calculate_output`` returns
    the sum of its values over the periods of its definition period that make
    up ``period``.
    """
    return simulation.calculate_add(variable_name, period)


@deprecated(
    "policyengine_core.model_api.calculate_output_divide is deprecated and will be "
    "removed in a later release: use policyengine_core.Simulation.calculate_divide "
    "instead.",
    category=CoreDeprecationWarning,
)
def calculate_output_divide(
    simulation: "Simulation", variable_name: str, period: Period
) -> ArrayLike:
    """Return ``simulation.calculate_divide`` of ``variable_name`` over ``period``.

    A yearly variable that gives this function as its ``calculate_output``
    returns, for a month, a twelfth of its value for the year.
    """
    return simulation.calculate_divide(variable_name, period)


def check_type(input: object, input_type: type, path: list[str] | None = None) -> None:
    """Raise ``SituationParsingError`` if ``input`` isn't an ``input_type``.

    ``input_type`` is ``dict``, ``list`` or ``str``, and the error names it by
    its JSON type (Object, Array or String). ``path`` is the list of keys that
    leads to ``input`` in the situation, which the error reports.
    """
    json_type_map = {
        dict: "Object",
        list: "Array",
        str: "String",
    }

    if path is None:
        path = []

    if not isinstance(input, input_type):
        raise SituationParsingError(
            path,
            f"Invalid type: must be of type '{json_type_map[input_type]}'. "
            f"You passed {input}, of type {type(input)}.",
        )


def transform_to_strict_syntax(data: object) -> Any:  # noqa: ANN401  # a situation's JSON value, returned unchanged unless it lists role members
    """Return ``data`` as a list of IDs, with integers turned into strings.

    A single string or integer becomes a one-item list. A value that is
    neither a string, an integer nor a list is returned unchanged.
    """
    if isinstance(data, (str, int)):
        data = [data]
    if isinstance(data, list):
        return [str(item) if isinstance(item, int) else item for item in data]
    return data


def _get_person_count(input_dict: Mapping[str, Any]) -> int:
    try:
        first_value = next(iter(input_dict.values()))
        if isinstance(first_value, dict):
            first_value = next(iter(first_value.values()))
        if isinstance(first_value, (str, bytes)):
            return 1

        return len(first_value)
    except Exception:  # noqa: BLE001  # an input it can't read counts as one person
        return 1
