"""Reads one of core's private attributes, in a test."""


def stored_values(simulation):
    """Return the values that a simulation has stored."""
    return simulation._fast_cache
