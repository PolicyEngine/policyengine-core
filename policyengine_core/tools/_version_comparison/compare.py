"""Compare two records (not yet implemented)."""

from types import SimpleNamespace


def array_difference(baseline, candidate):
    return "not implemented"


def compare_records(baseline_directory, candidate_directory):
    return SimpleNamespace(counted=[], informational=[], changed_variables=set())
