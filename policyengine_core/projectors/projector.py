from typing import TYPE_CHECKING, Any

from policyengine_core.projectors import helpers

if TYPE_CHECKING:
    from policyengine_core.populations import Population

from numpy.typing import ArrayLike


class Projector:
    reference_entity: "Population" = None
    parent: "Projector" = None

    def __getattr__(self, attribute: str) -> Any:  # noqa: ANN401  # any attribute of the projected population, or a function projecting its result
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
        result = self.reference_entity(*args, **kwargs)
        return self.transform_and_bubble_up(result)

    def transform_and_bubble_up(self, result: ArrayLike) -> ArrayLike:
        transformed_result = self.transform(result)
        if self.parent is None:
            return transformed_result
        return self.parent.transform_and_bubble_up(transformed_result)

    def transform(self, result: ArrayLike) -> ArrayLike:
        raise NotImplementedError
