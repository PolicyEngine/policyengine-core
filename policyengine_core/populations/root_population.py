from typing import TYPE_CHECKING

from policyengine_core.populations.population import Population

if TYPE_CHECKING:
    from policyengine_core.simulations import Simulation


class RootPopulation(Population):
    """The population of a root entity (see :class:`.RootEntity`): records
    of its own, with no members.

    It has no records until a situation or dataset gives it some. Its values
    do not project onto other populations, nor theirs onto it (see
    ``projectors.get_projector_from_shortcut``), and its clones, for copies,
    branches and reforms, are root populations too.
    """

    def clone(
        self, simulation: "Simulation", share_arrays: bool = False
    ) -> "RootPopulation":
        result = RootPopulation(self.entity)
        result.simulation = simulation
        sharing = {"share_arrays": True} if share_arrays else {}
        result._holders = {
            variable: holder.clone(result, **sharing)
            for (variable, holder) in self._holders.items()
        }
        result.count = self.count
        result.ids = self.ids
        return result
