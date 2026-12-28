"""The part of ``Simulation`` that runs formulas and checks their results."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from policyengine_core import periods
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.errors import CycleError, SpiralError
from policyengine_core.parameters import get_parameter
from policyengine_core.simulations._simulation_reforms import _ReformApplication
from policyengine_core.simulations.formula_parameters import FormulaParameters
from policyengine_core.tracers import CurrentLawParameterReads, TracingParameterNode

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.parameters import ParameterNode
    from policyengine_core.periods import Instant, Period
    from policyengine_core.populations import Population
    from policyengine_core.tracers import FullTracer
    from policyengine_core.variables import Variable

# A formula with this many arguments takes no parameters: (population, period).
_FORMULA_ARGUMENTS_WITHOUT_PARAMETERS = 2


class _FormulaRuns(_ReformApplication):
    """Run a variable's formula, check its result, and refuse circular definitions."""

    def _record_parameter_read(
        self, name: str, instant: Instant, value: object
    ) -> None:
        """Record a parameter core read for the variable being calculated.

        ``adds``, ``subtracts`` and uprating read the parameter tree directly,
        not through the view a formula receives. They call this only when the
        simulation is traced, so an untraced calculation neither calls it nor
        reads the parameter's name: a country package's tests can build a
        stand-in simulation that copies only some of core's methods.
        """
        if self.trace:
            self.tracer.record_parameter_access(
                name, str(instant), self.branch_name, value
            )

    def _run_formula(
        self, variable: str, population: Population, period: Period
    ) -> ArrayLike:
        """Apply ``variable``'s formula for ``period``, if any, to ``population``."""
        formula = variable.get_formula(period)
        if self.trace and (formula is not None or variable.adds or variable.subtracts):
            self.tracer.record_formula_run()
        if formula is None:
            values = None
            if variable.adds is not None and len(variable.adds) > 0:
                if isinstance(variable.adds, str):
                    try:
                        adds_parameter = get_parameter(
                            self.tax_benefit_system.parameters,
                            variable.adds,
                        )
                    except Exception as error:
                        msg = (
                            f"In the variable '{variable.name}', the "
                            "'adds' attribute is a string "
                            f"'{variable.adds}' that does not match any "
                            "parameter."
                        )
                        raise ValueError(msg) from error
                    adds_list = adds_parameter(period.start)
                    if self.trace:
                        self._record_parameter_read(
                            adds_parameter.name, period.start, adds_list
                        )
                else:
                    adds_list = variable.adds
                values = 0
                for added_variable in adds_list:
                    if added_variable in self.tax_benefit_system.variables:
                        values = values + self.calculate(
                            added_variable, period, map_to=variable.entity.key
                        )
                    else:
                        try:
                            parameter = get_parameter(
                                self.tax_benefit_system.parameters,
                                added_variable,
                            )
                            added_value = parameter(period.start)
                            if self.trace:
                                self._record_parameter_read(
                                    parameter.name, period.start, added_value
                                )
                            values = values + added_value
                        except Exception as error:
                            msg = (
                                f"In the variable '{variable.name}', the "
                                "'adds' attribute is a list that contains "
                                f"a string '{added_variable}' that does "
                                "not match any variable or parameter."
                            )
                            raise ValueError(msg) from error
            if variable.subtracts is not None and len(variable.subtracts) > 0:
                if isinstance(variable.subtracts, str):
                    try:
                        subtracts_parameter = get_parameter(
                            self.tax_benefit_system.parameters,
                            variable.subtracts,
                        )
                    except Exception as error:
                        msg = (
                            f"In the variable '{variable.name}', the "
                            "'subtracts' attribute is a string "
                            f"'{variable.subtracts}' that does not match "
                            "any parameter."
                        )
                        raise ValueError(msg) from error
                    subtracts_list = subtracts_parameter(period.start)
                    if self.trace:
                        self._record_parameter_read(
                            subtracts_parameter.name,
                            period.start,
                            subtracts_list,
                        )
                else:
                    subtracts_list = variable.subtracts
                if values is None:
                    values = 0
                for subtracted_variable in subtracts_list:
                    if subtracted_variable in self.tax_benefit_system.variables:
                        values = values - self.calculate(
                            subtracted_variable,
                            period,
                            map_to=variable.entity.key,
                        )
                    else:
                        try:
                            parameter = get_parameter(
                                self.tax_benefit_system.parameters,
                                subtracted_variable,
                            )
                            subtracted_value = parameter(period.start)
                            if self.trace:
                                self._record_parameter_read(
                                    parameter.name,
                                    period.start,
                                    subtracted_value,
                                )
                            values = values - subtracted_value
                        except Exception as error:
                            msg = (
                                f"In the variable '{variable.name}', the "
                                "'subtracts' attribute is a list that "
                                "contains a string "
                                f"'{subtracted_variable}' that does not "
                                "match any variable or parameter."
                            )
                            raise ValueError(msg) from error
            return values

        # A rules-engine formula must be a pure, deterministic function of its
        # inputs. Randomness is forbidden statically at variable registration
        # (check_formula_determinism), so no runtime guard is needed here.
        if formula.__code__.co_argcount == _FORMULA_ARGUMENTS_WITHOUT_PARAMETERS:
            return formula(population, period)

        # ``None`` in a system that loads no parameters, whose formulas read none.
        parameters_at = cast("ParameterNode", self.tax_benefit_system.parameters)
        if self.trace:
            # Trace through a view of the parameter tree that belongs to this
            # call. Switching tracing on in the tree itself would leave the
            # shared tax-benefit system traced for every simulation, branch
            # and clone that uses it afterwards, with this simulation's tracer
            # and branch name cached in the tree's nodes at each instant.
            parameters_at = TracingParameterNode(
                parameters_at, self.tracer, self.branch_name
            )

        # Defined here, not as a method: a country package's tests can run
        # this on a stand-in simulation that has only some of core's methods.
        def current_law_parameters() -> ParameterNode | TracingParameterNode | None:
            # There is no system if the simulation's class has no default one.
            system = self._current_law_system()
            current_law_tree = getattr(system, "parameters", None)
            if current_law_tree is None or not self.trace:
                return current_law_tree
            # A tracing view only calls its tracer's record_parameter_access.
            reads = cast("FullTracer", CurrentLawParameterReads(self.tracer))
            return TracingParameterNode(current_law_tree, reads, self.branch_name)

        parameters = FormulaParameters(parameters_at, current_law_parameters)
        return formula(population, period, parameters)

    def _check_period_consistency(self, period: Period, variable: Variable) -> None:
        """Check that a period matches the variable definition_period.

        Raise ``ValueError`` if a monthly or yearly variable's period has
        another unit, or if the period's size isn't 1. A variable defined for
        eternity accepts every period. A variable defined by day is only
        checked for size, so a one-month or one-year period passes for it.
        """
        if variable.definition_period == periods.ETERNITY:
            # For variables which values are constant in time, all periods are accepted
            return

        if variable.definition_period == periods.MONTH and period.unit != periods.MONTH:
            msg = (
                f"Unable to compute variable '{variable.name}' for period "
                f"{period}: '{variable.name}' must be computed for a whole "
                "month. You can use the ADD option to sum "
                f"'{variable.name}' over the requested period, or change "
                "the requested period to 'period.first_month'."
            )
            raise ValueError(msg)

        if variable.definition_period == periods.YEAR and period.unit != periods.YEAR:
            msg = (
                f"Unable to compute variable '{variable.name}' for period "
                f"{period}: '{variable.name}' must be computed for a whole "
                "year. You can use the DIVIDE option to get an estimate "
                f"of {variable.name} by dividing the yearly value by 12, "
                "or change the requested period to 'period.this_year'."
            )
            raise ValueError(msg)

        if period.size != 1:
            msg = (
                "Unable to compute variable '{0}' for period {1}: '{0}' "
                "must be computed for a whole {2}. You can use the ADD "
                "option to sum '{0}' over the requested period.".format(
                    variable.name,
                    period,
                    (
                        "month"
                        if variable.definition_period == periods.MONTH
                        else "year"
                    ),
                )
            )
            raise ValueError(msg)

    def _cast_formula_result(self, value: object, variable: str) -> ArrayLike:
        if variable.value_type == Enum and not isinstance(value, EnumArray):
            return variable.possible_values.encode(value)

        if not isinstance(value, np.ndarray):
            population = self.get_variable_population(variable.name)
            value = population.filled_array(value)

        if value.dtype != variable.dtype:
            return value.astype(variable.dtype)

        return value

    # ----- Handle circular dependencies in a calculation ----- #

    def _check_for_cycle(self, variable: str, period: Period) -> None:
        """Raise an error if calculating ``variable`` for ``period`` runs in a circle.

        A circular definition, where evaluating a variable for a given period
        loops around to evaluating the same variable/period pair, raises
        ``CycleError``. Also guards, as a heuristic, against "quasicircles",
        where the evaluation of a variable at a period involves the same
        variable at a different period: once the variable is already being
        calculated at least ``max_spiral_loops`` times in this branch, the
        values calculated in the spiral are marked for deletion and
        ``SpiralError`` is raised.
        """
        # The last frame is the current calculation, so it should be ignored from cycle
        # detection
        previous_periods = [
            frame["period"]
            for frame in self.tracer.stack[:-1]
            if frame["name"] == variable and frame["branch_name"] == self.branch_name
        ]
        if period in previous_periods:
            found_last_frame = False
            i = -2
            while not found_last_frame:
                frame = self.tracer.stack[i]
                if (
                    frame["name"] == variable
                    and frame["branch_name"] == self.branch_name
                ):
                    found_last_frame = True
                i -= 1
            raise CycleError(
                "Circular definition detected on formula "
                f"{variable}@{period}. The circle is:\n\nNormal "
                "computation tree:\n"
                + "\n".join(
                    f"  {frame['name']}@{frame['period']} (branch "
                    f"{frame['branch_name']})"
                    for frame in self.tracer.stack[:i]
                )
                + "\n\nCycle start:\n"
                + "\n".join(
                    f"  >> {frame['name']}@{frame['period']} (branch "
                    f"{frame['branch_name']})"
                    for frame in self.tracer.stack[i:]
                )
            )
        spiral = len(previous_periods) >= self.max_spiral_loops
        if spiral:
            self.invalidate_spiral_variables(variable)
            message = (
                "Quasicircular definition detected on formula "
                f"{variable}@{period} involving {self.tracer.stack}"
            )
            raise SpiralError(message, variable)
