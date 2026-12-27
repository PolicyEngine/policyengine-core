"""``Projector``, the base class of the projectors."""

from typing import TYPE_CHECKING, Any, cast

from policyengine_core.projectors import helpers

if TYPE_CHECKING:
    from policyengine_core.populations import Population

from numpy.typing import ArrayLike


class Projector:
    """Base class for objects that read one population's values for another.

    A projector calculates or reads values for its ``reference_entity`` and
    converts them with ``transform`` to the population it was reached from.
    An attribute naming a further projector (see
    ``get_projector_from_shortcut``) chains projectors: ``parent`` is the
    projector this one was reached from, which converts the result next.
    """

    # Each subclass sets the population it reads from when it is made.
    reference_entity: "Population" = cast("Population", None)
    parent: "Projector | None" = None

    def __getattr__(self, attribute: str) -> Any:  # noqa: ANN401  # any attribute of the projected population, or a function projecting its result
        """Return the projector or reference-population attribute named ``attribute``.

        A name of a projector (see ``get_projector_from_shortcut``) returns that
        projector, with this one as its parent. Any other name returns the
        reference population's attribute as it is, unless it is marked
        ``projectable``: then a function that calls it and transforms its
        result with this projector and its parents is returned.
        """
        projector = helpers.get_projector_from_shortcut(
            self.reference_entity, attribute, parent=self
        )
        if projector:
            return projector

        reference_attr = getattr(self.reference_entity, attribute)
        if not hasattr(reference_attr, "projectable"):
            return reference_attr

        def projector_function(
            *args: Any,  # noqa: ANN401  # passed on unchanged to the population's method
            **kwargs: Any,  # noqa: ANN401  # passed on unchanged to the population's method
        ) -> ArrayLike:
            result = reference_attr(*args, **kwargs)
            return self.transform_and_bubble_up(result)

        return projector_function

    def __call__(
        self,
        *args: Any,  # noqa: ANN401  # passed on unchanged to Population.__call__
        **kwargs: Any,  # noqa: ANN401  # passed on unchanged to Population.__call__
    ) -> ArrayLike:
        """Calculate a variable for the reference population, and project it.

        ``*args`` and ``**kwargs`` are passed to the reference population's
        call (a variable name, a period and options); its result is
        transformed by this projector and its parents.
        """
        result = self.reference_entity(*args, **kwargs)
        return self.transform_and_bubble_up(result)

    def transform_and_bubble_up(self, result: ArrayLike) -> ArrayLike:
        """Transform ``result`` with this projector, then with each parent in turn."""
        transformed_result = self.transform(result)
        if self.parent is None:
            return transformed_result
        return self.parent.transform_and_bubble_up(transformed_result)

    def transform(self, result: ArrayLike) -> ArrayLike:
        """Convert ``result`` to the population this projector was reached from.

        Subclasses implement it; this one raises ``NotImplementedError``.
        """
        raise NotImplementedError
