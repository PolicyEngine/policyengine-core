"""Assigns onto one of core's classes."""

from policyengine_core.simulations import Simulation


def install():
    """Set the year of the inputs that give none, for every simulation."""
    Simulation.default_input_period = "2026"
