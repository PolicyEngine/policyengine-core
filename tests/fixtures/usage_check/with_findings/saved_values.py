"""Reads one of core's private attributes, and imports a private function."""

from policyengine_core.simulations.simulation import _latest_input_key


def is_saved(simulation, variable_name, period):
    """Whether a value is already calculated."""
    return (variable_name, period) in simulation._fast_cache


def latest_period(holder, definition_period):
    """Return the last period that an input is given for."""
    return max(
        holder.get_known_periods(),
        key=lambda period: _latest_input_key(period, definition_period),
    )
