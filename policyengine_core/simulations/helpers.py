from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from numpy.typing import ArrayLike

from policyengine_core.errors import SituationParsingError
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from policyengine_core.simulations.simulation import Simulation


def calculate_output_add(
    simulation: "Simulation", variable_name: str, period: Period
) -> ArrayLike:
    return simulation.calculate_add(variable_name, period)


def calculate_output_divide(
    simulation: "Simulation", variable_name: str, period: Period
) -> ArrayLike:
    return simulation.calculate_divide(variable_name, period)


def check_type(input: object, input_type: type, path: list[str] | None = None) -> None:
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
