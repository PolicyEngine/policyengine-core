"""The part of ``Simulation`` that picks its system and builds a situation."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from policyengine_core._step_timings import _call_step
from policyengine_core.simulations._simulation_samples import _Samples

if TYPE_CHECKING:
    import pandas as pd

    from policyengine_core.data.dataset import Dataset
    from policyengine_core.reforms.reform import Reform
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem


class _Construction(_Samples):
    """Pick a new simulation's tax-benefit system and build its situation."""

    def _default_tax_benefit_system_for(self, reform: Reform) -> TaxBenefitSystem:
        """Return the class's shared system without a reform, else a new one."""
        if self.default_tax_benefit_system_instance is not None and reform is None:
            return self.default_tax_benefit_system_instance
        return _call_step(
            "Simulation.default_tax_benefit_system",
            lambda: self.default_tax_benefit_system(reform=reform),
        )

    def _build_from_situation(
        self,
        situation: dict,
        dataset: str | type[Dataset] | Dataset | pd.DataFrame | None,
    ) -> None:
        """Build the populations and inputs ``situation`` describes."""
        if dataset is not None:
            msg = (
                "You provided both a situation and a dataset. Only one "
                "input method is allowed."
            )
            raise ValueError(msg)
        self.build_from_populations(self.tax_benefit_system.instantiate_entities())
        from policyengine_core.simulations.simulation_builder import (  # noqa: PLC0415  # simulation_builder imports simulation, which imports this module
            SimulationBuilder,
        )

        builder = SimulationBuilder()
        builder.default_period = self.default_input_period
        builder.build_from_dict(
            self.tax_benefit_system, situation, cast("Simulation", self)
        )
        self.has_axes = builder.has_axes
