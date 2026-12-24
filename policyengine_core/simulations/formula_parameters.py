"""The parameters a formula receives as its third argument."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import datetime
    from collections.abc import Callable

    from policyengine_core.parameters import ParameterNode, ParameterNodeAtInstant
    from policyengine_core.periods import Instant, Period
    from policyengine_core.tracers import (
        TracingParameterNode,
        TracingParameterNodeAtInstant,
    )


class FormulaParameters:
    """The ``parameters`` argument of a formula.

    - ``parameters(period)`` gives the values of the simulation's own
      tax-benefit system on the first day of ``period``: the reform's, in a
      simulation with a reform.
    - ``parameters.current_law(period)`` gives current law's values on that
      day (see :meth:`current_law`).
    - Any other name is read from the simulation's own parameter tree, so a
      formula can pick a parameter before a date, as in
      ``parameters.taxes.income_tax_rate(period)``.

    Core makes one for each formula it runs. It is not a ``ParameterNode``.
    In a traced simulation, what is read through it is recorded in the
    simulation's tracer, and what is read through ``current_law`` is recorded
    apart from the rest.
    """

    def __init__(
        self,
        tree: ParameterNode | TracingParameterNode,
        current_law_tree: Callable[[], ParameterNode | TracingParameterNode],
    ) -> None:
        """Give a formula the parameters of ``tree``, and current law's.

        ``current_law_tree`` returns current law's parameter tree. It is
        called each time a formula asks for current law's values, and not
        before.
        """
        self._tree = tree
        self._current_law_tree = current_law_tree

    def __call__(
        self, period: Instant | Period | datetime.date | str | int | tuple
    ) -> ParameterNodeAtInstant | TracingParameterNodeAtInstant:
        """Return the simulation's own parameters on the first day of ``period``."""
        return self._tree(period)

    def current_law(
        self, period: Instant | Period | datetime.date | str | int | tuple
    ) -> ParameterNodeAtInstant | TracingParameterNodeAtInstant:
        """Return current law's parameters on the first day of ``period``.

        They are the parameters of the system the simulation's current-law
        values are calculated with (``Simulation.current_law_system``). A
        simulation that does not compare with current law gives its own, so
        with no reform this equals ``parameters(period)``. No copy of the
        simulation is built.

        A traced simulation records what is read through it apart from the
        formula's other reads (``TraceNode.current_law_parameters`` and
        ``KeyRecord.current_law_parameter_paths``). It is not a declared
        current-law call: a reform that changes a parameter leaves current
        law's value of it unchanged, so a value calculated from it can be
        reused.
        """
        return self._current_law_tree()(period)

    def get_child(self, path: str) -> object:
        """Return the parameter or node at ``path`` in the simulation's own tree."""
        return self._tree.get_child(path)

    def __getattr__(self, name: str) -> object:
        """Return the attribute ``name`` of the simulation's own parameter tree."""
        # Copying and unpickling look special names up on an instance that has
        # no attributes yet; answering them from the tree would never end.
        if name.startswith("__") or "_tree" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._tree, name)

    def __repr__(self) -> str:
        """Return the ``repr`` of the simulation's own parameter tree."""
        return repr(self._tree)
