"""The ``Microsimulation`` class, a simulation whose entities carry weights.

Its ``calculate``, ``calculate_add`` and ``calculate_divide`` methods return values
with entity weights (a weighted ``MicroSeries``) to a caller outside a calculation.
``calculate_dataframe`` returns a weighted ``MicroDataFrame`` wherever it is called
from, unless ``use_weights`` is false.
"""

from typing import ClassVar, Dict, Tuple, Type

import numpy as np
import pandas as pd
from microdf import MicroDataFrame, MicroSeries

from policyengine_core.data.dataset import Dataset
from policyengine_core.enums import EnumArray
from policyengine_core.periods import Instant, Period
from policyengine_core.periods import period as get_period
from policyengine_core.periods.config import MONTH, YEAR
from policyengine_core.simulations._frames import calculation_is_running
from policyengine_core.simulations.simulation import Simulation
from policyengine_core.types import ArrayLike


def _decode(values: ArrayLike) -> ArrayLike | np.ndarray:
    """Decode enum codes to member names.

    The twelfth of a code that ``calculate_divide`` returns over a month names
    no member, so it is returned as it is, as a ``Simulation`` returns it.
    """
    if isinstance(values, EnumArray) and np.issubdtype(values.dtype, np.integer):
        return values.decode_to_str()
    return values


class Microsimulation(Simulation):
    """A `Simulation` whose entities use weights to represent larger populations.

    ``calculate``, ``calculate_add`` and ``calculate_divide`` return a
    weighted ``MicroSeries`` to a caller outside a calculation, and
    ``calculate`` decodes enums to member names for it. A call made while a
    calculation runs, in this simulation or any other (by core, or by a
    formula), returns a plain array, with enums left as codes, as a
    ``Simulation`` does: core and formulas use the values, not the weights.
    A calculation starts in ``Simulation``'s method, so a read that a subclass's
    own method makes before it calls that one doesn't count as made while its
    calculation runs.
    Passing ``use_weights`` or ``decode_enums`` overrides either default.
    ``calculate_dataframe`` returns the same frame wherever it is called from.
    """

    # For a read that core makes where no calculation is running yet: the
    # one-year read of ``Simulation.calculate_divide``. It gets the values as
    # a read made while a calculation runs does.
    _own_read_options: ClassVar[dict[str, bool]] = {
        "use_weights": False,
        "decode_enums": False,
    }

    def get_weights(
        self,
        variable_name: str,
        period: Period | Instant | str | int,
        map_to: str | None = None,
    ) -> ArrayLike:
        """Return weights for a variable's entity from ``household_weight``."""
        time_period = get_period(period)
        variable = self.tax_benefit_system.get_variable(
            variable_name, check_existence=True
        )
        entity_key = map_to or variable.entity.key
        weight_variable = self.tax_benefit_system.get_variable(
            "household_weight", check_existence=True
        )
        weight_period = None

        if time_period.unit == weight_variable.definition_period:
            weight_period = time_period
        elif (time_period.unit == MONTH) and (
            weight_variable.definition_period == YEAR
        ):
            # Common use-case. To-do: implement others if needed.
            weight_period = time_period.this_year

        if weight_period is None:
            return None

        household_weights = self.calculate(
            "household_weight",
            weight_period,
            use_weights=False,
            decode_enums=False,
        )
        return self._project_household_weights(household_weights, entity_key)

    def _project_household_weights(
        self,
        household_weights: ArrayLike,
        entity_key: str,
    ) -> ArrayLike:
        household_entity = self.tax_benefit_system.get_variable(
            "household_weight", check_existence=True
        ).entity.key
        if entity_key == household_entity:
            return household_weights

        household_population = self.populations[household_entity]
        person_weights = household_population.project(household_weights)
        if entity_key == self.tax_benefit_system.person_entity.key:
            return person_weights

        return self.populations[entity_key].value_from_first_person(person_weights)

    def calculate(
        self,
        variable_name: str,
        period: Period | Instant | str | int = None,
        map_to: str | None = None,
        use_weights: bool | None = None,
        decode_enums: bool | None = None,
    ) -> MicroSeries:
        """Calculate ``variable_name`` for ``period``.

        ``use_weights`` and ``decode_enums`` default to ``True`` for a call
        from outside a calculation and to ``False`` for a call made inside one
        (see ``Microsimulation``).
        """
        if use_weights is None or decode_enums is None:
            outside = not calculation_is_running()
            if use_weights is None:
                use_weights = outside
            if decode_enums is None:
                decode_enums = outside
        if period is not None and not isinstance(period, Period):
            period = get_period(period)
        elif period is None and self.default_calculation_period is not None:
            period = get_period(self.default_calculation_period)
        values = super().calculate(variable_name, period, map_to, decode_enums)
        if not use_weights:
            return values
        weights = self.get_weights(variable_name, period, map_to)
        return MicroSeries(np.array(values), weights=weights)

    def calculate_add(
        self,
        variable_name: str,
        period: Period | Instant | str | int = None,
        map_to: str | None = None,
        use_weights: bool | None = None,
        decode_enums: bool | None = None,
    ) -> MicroSeries:
        """Sum ``variable_name`` over the subperiods of ``period``.

        ``use_weights`` defaults to ``True`` for a call from outside a
        calculation and to ``False`` for a call made inside one (see
        ``Microsimulation``). ``decode_enums`` defaults to ``False``.
        """
        if use_weights is None:
            use_weights = not calculation_is_running()
        if decode_enums is None:
            decode_enums = False
        # ``Population.__call__`` passes ``decode_enums`` with every ADD or
        # DIVIDE read in a formula. The terms are read inside this call, so
        # they are enum codes; the sum is decoded once, here.
        values = super().calculate_add(variable_name, period, decode_enums=decode_enums)
        if decode_enums:
            values = _decode(values)
        if map_to is not None:
            source_entity = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            ).entity.key
            values = self.map_result(np.array(values), source_entity, map_to)
        if not use_weights:
            return values
        weights = self.get_weights(variable_name, period, map_to)
        return MicroSeries(np.array(values), weights=weights)

    def calculate_divide(
        self,
        variable_name: str,
        period: Period | Instant | str | int = None,
        map_to: str | None = None,
        use_weights: bool | None = None,
        decode_enums: bool | None = None,
    ) -> MicroSeries:
        """Divide the yearly value of ``variable_name`` to match ``period``.

        ``use_weights`` defaults to ``True`` for a call from outside a
        calculation and to ``False`` for a call made inside one (see
        ``Microsimulation``). ``decode_enums`` defaults to ``False``.
        """
        if use_weights is None:
            use_weights = not calculation_is_running()
        if decode_enums is None:
            decode_enums = False
        # Over a year, ``Simulation.calculate_divide`` reads the variable with
        # ``self.calculate`` and ``_own_read_options``, so it gets enum codes;
        # the result is decoded once, here.
        values = super().calculate_divide(
            variable_name, period, decode_enums=decode_enums
        )
        if decode_enums:
            values = _decode(values)
        if map_to is not None:
            source_entity = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            ).entity.key
            values = self.map_result(np.array(values), source_entity, map_to)
        if not use_weights:
            return values
        weights = self.get_weights(variable_name, period, map_to)
        return MicroSeries(np.array(values), weights=weights)

    def calculate_dataframe(
        self,
        variable_names: list,
        period: Period = None,
        map_to: str | None = None,
        use_weights: bool = True,
    ) -> MicroDataFrame:
        """Calculate ``variable_names`` for ``period`` as a data frame.

        Inside a calculation or not, columns hold enum member names, and a
        frame with ``use_weights`` carries the weights of the first variable's
        entity (or of ``map_to``). Columns of other entities are mapped to it.
        """
        if period is not None and not isinstance(period, Period):
            period = get_period(period)
        elif period is None and self.default_calculation_period is not None:
            period = get_period(self.default_calculation_period)

        for variable_name in variable_names:
            if variable_name not in self.tax_benefit_system.variables:
                msg = f"Variable {variable_name} does not exist."
                raise ValueError(msg)
        entities = [
            self.tax_benefit_system.get_variable(variable_name).entity.key
            for variable_name in variable_names
        ]
        frame_entity = map_to or entities[0]
        column_map_to = map_to
        if any(entity != frame_entity for entity in entities):
            column_map_to = frame_entity

        # ``Simulation.calculate_dataframe`` reads each column with the default
        # arguments, which would build weights for every column here and give
        # enum codes inside a calculation.
        values = pd.DataFrame()
        for variable_name in variable_names:
            values[variable_name] = self.calculate(
                variable_name,
                period,
                column_map_to,
                use_weights=False,
                decode_enums=True,
            )
        if not use_weights:
            return values
        weights = self.get_weights(variable_names[0], period, map_to)
        return MicroDataFrame(values, weights=weights)
