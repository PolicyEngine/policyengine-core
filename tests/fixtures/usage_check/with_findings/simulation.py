"""Replaces one of core's methods."""

import numpy as np

from policyengine_core.simulations import Simulation as CoreSimulation


class CountrySimulation(CoreSimulation):
    """Rounds each input."""

    default_input_period = "2026"

    def set_input(self, variable_name, period, value):
        """Store an input's values, rounded."""
        super().set_input(variable_name, period, np.asarray(value).round(2))
