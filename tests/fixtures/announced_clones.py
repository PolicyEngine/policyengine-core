"""Clones made as policyengine-uk's subsample makes them."""

from policyengine_core.simulations.simulation import _branch_clone, _BranchClone


def clone_announced_as_a_branch(simulation):
    """Return a clone that shares arrays with ``simulation`` as a branch does."""
    request = _BranchClone(simulation)
    token = _branch_clone.set(request)
    try:
        return simulation.clone()
    finally:
        request.pending = False
        _branch_clone.reset(token)
