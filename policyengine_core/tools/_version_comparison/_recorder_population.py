"""The population sample: the households chosen, and the population runs."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from ._recorder_simulations import (
    _calculate,
    _CloneLog,
    _default_system,
    _household_variables,
    _reform_for,
    record_simulation_arrays,
)
from ._recorder_values import canonical, describe_array, describe_error

if TYPE_CHECKING:
    from types import ModuleType

    import pandas as pd
    from numpy.typing import ArrayLike

    from policyengine_core.simulations import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

# The population sample


def household_id_column(frame: pd.DataFrame) -> str:
    """Return the column of an input frame that holds each person's household.

    That is the first column whose name starts with ``household_id__``, or,
    only when no name does, the first that starts with ``person_household_id__``.
    ``LookupError`` is raised if there is none, even when the frame has a bare
    ``household_id`` column.
    """
    for prefix in ("household_id__", "person_household_id__"):
        for column in frame.columns:
            if str(column).startswith(prefix):
                return column
    msg = "the input frame has no household_id or person_household_id column"
    raise LookupError(msg)


def _household_id_text(household_id: object) -> str:
    """Return the same text for 7, 7.0 and numpy's 7.

    So a change of the ID column's data type does not change which households
    are chosen.
    """
    if isinstance(household_id, np.generic):
        household_id = household_id.item()
    if isinstance(household_id, float) and household_id.is_integer():
        household_id = int(household_id)
    return str(household_id)


def _household_order_key(seed: str, household_id: object) -> str:
    return hashlib.sha256(
        f"{seed}|{_household_id_text(household_id)}".encode()
    ).hexdigest()


def select_households(frame, size: int, seed: str):
    """Return the rows of ``size`` households, chosen by a hash of the seed and ID.

    Households are taken in the order of the SHA-256 hash of the seed and each
    household's ID, so the choice depends on neither row order nor a random
    draw.
    """
    column = household_id_column(frame)
    household_ids = sorted(
        set(frame[column].tolist()),
        key=lambda household_id: _household_order_key(seed, household_id),
    )
    chosen = set(household_ids[:size])
    return frame[frame[column].isin(chosen)]


def with_person_ids(frame: pd.DataFrame, person_key: str) -> pd.DataFrame:
    """Return the frame with a person ID column, numbering its rows, if it has none.

    Core sets person IDs while building a simulation rather than as inputs,
    so some country packages export no person ID column, and core cannot
    build a simulation from a frame without one.
    """
    id_column = f"{person_key}_id"
    if any(str(column).split("__")[0] == id_column for column in frame.columns):
        return frame
    period = str(household_id_column(frame)).split("__", 1)[1]
    return frame.assign(**{f"{id_column}__{period}": np.arange(len(frame))})


_population_samples: dict = {}


def _population_sample(plan: dict, package: ModuleType) -> tuple:
    population = plan.get("population") or {}
    source = population.get("dataset")
    key = (
        plan["country_package"],
        source,
        population.get("size"),
        population.get("seed"),
    )
    if key not in _population_samples:
        full = (
            package.Microsimulation(dataset=source)
            if source
            else package.Microsimulation()
        )
        frame = full.to_input_dataframe()
        sample = select_households(
            frame, int(population["size"]), str(population["seed"])
        )
        selected = sorted(set(sample[household_id_column(sample)].tolist()))
        sample = with_person_ids(
            sample.reset_index(drop=True),
            full.tax_benefit_system.person_entity.key,
        )
        _population_samples[key] = (sample, selected)
        del full
    return _population_samples[key]


def describe_export(frame, system: TaxBenefitSystem) -> dict:
    """Describe each column of an input frame.

    A column of an enum variable holds member indices; it is described by
    member name, as stored arrays are, so reordering an enum's members does
    not read as changed inputs.
    """
    descriptions = {}
    for column in frame.columns:
        values = frame[column].to_numpy()
        variable = system.variables.get(str(column).split("__")[0])
        possible_values = getattr(variable, "possible_values", None)
        if possible_values is not None and values.dtype.kind in "iu":
            from policyengine_core.enums import (  # noqa: PLC0415  # the side's core, loaded on use
                EnumArray,
            )

            values = EnumArray(values, possible_values)
        descriptions[str(column)] = describe_array(values)
    return descriptions


def weighted_total(values: ArrayLike, weights: ArrayLike) -> float | None:
    """Return the weighted sum of a numeric array, or ``None`` for another array.

    An enum, text or other array that is not numeric has no weighted sum.
    """
    if getattr(values, "possible_values", None) is not None:
        return None
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        return None
    return float(
        np.sum(array.astype(np.float64) * np.asarray(weights, dtype=np.float64))
    )


def _weight_variable(system: TaxBenefitSystem, entity_key: str) -> str | None:
    name = f"{entity_key}_weight"
    return name if system.variables.get(name) is not None else None


def _record_population_year(
    record: dict,
    simulation: Simulation,
    system: TaxBenefitSystem,
    variables: list,
    year: int,
) -> None:
    """Record each entity's weights and each variable's weighted total in ``year``."""
    weights = {}
    for entity in system.entities:
        weight_name = _weight_variable(system, entity.key)
        if weight_name is None:
            continue
        try:
            weights[entity.key] = np.asarray(
                _calculate(simulation, weight_name, year), dtype=np.float64
            )
        except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
            record["errors"][f"{weight_name}|{year}"] = describe_error(error)
    for variable_name in variables:
        key = f"{variable_name}|{year}"
        try:
            values = _calculate(simulation, variable_name, year)
            entity_key = system.get_variable(variable_name).entity.key
            record["totals"][key] = (
                canonical(weighted_total(values, weights[entity_key]))
                if entity_key in weights
                else None
            )
        except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
            record["errors"][key] = describe_error(error)


def _run_population(plan: dict, package: ModuleType, reform_name: str | None) -> dict:
    record = {
        "kind": "population",
        "reform": reform_name,
        "error": None,
        "skipped": None,
        "households_selected": [],
        "export": {},
        "inputs": {},
        "arrays": {},
        "totals": {},
        "errors": {},
    }
    microsimulation_class = getattr(package, "Microsimulation", None)
    if microsimulation_class is None:
        record["skipped"] = "the country package has no Microsimulation"
        return record
    if not (plan.get("population") or {}).get("dataset") and (
        getattr(microsimulation_class, "default_dataset", None) is None
    ):
        record["skipped"] = (
            "the country package's Microsimulation has no default dataset; "
            "pass --dataset"
        )
        return record
    try:
        sample, selected = _population_sample(plan, package)
        record["households_selected"] = canonical(selected)
        system = _default_system(package)
        record["export"] = describe_export(sample, system)
        reform = _reform_for(plan, reform_name, system)
        with _CloneLog() as log:
            arguments = {"dataset": sample}
            if reform is not None:
                arguments["reform"] = reform
            simulation = microsimulation_class(**arguments)
            inputs = record_simulation_arrays(simulation, log.clones)
            record["inputs"] = inputs
            variables = _household_variables(plan, "population")
            system = simulation.tax_benefit_system
            for year in plan["years"]:
                _record_population_year(record, simulation, system, variables, year)
            arrays = record_simulation_arrays(simulation, log.clones)
        # Arrays the calculation left as they were loaded are already in
        # ``inputs``; listing them twice would report one change twice.
        record["arrays"] = {
            key: description
            for key, description in arrays.items()
            if inputs.get(key, {}).get("digest") != description["digest"]
        }
    except Exception as error:  # noqa: BLE001  # records any error the country package raises as the result it compares
        record["error"] = describe_error(error)
    return record
