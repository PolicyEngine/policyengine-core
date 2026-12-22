import os
import textwrap
from typing import TYPE_CHECKING, Any, cast

from policyengine_core.entities.role import Role

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem


class Entity:
    """Represents an entity (e.g. a person or a household) on which calculations run."""

    def __init__(self, key: str, plural: str, label: str, doc: str):
        self.key = key
        self.label = label
        self.plural = plural
        self.doc = textwrap.dedent(doc)
        self.is_person = True
        # The tax-benefit system sets itself here when it takes the entity,
        # before any variable is looked up.
        self._tax_benefit_system: TaxBenefitSystem = cast("TaxBenefitSystem", None)

    def set_tax_benefit_system(self, tax_benefit_system) -> None:
        self._tax_benefit_system = tax_benefit_system

    def check_role_validity(self, role: Any) -> None:
        if role is not None and type(role) is not Role:
            msg = f"{role} is not a valid role"
            raise ValueError(msg)

    def get_variable(self, variable_name: str, check_existence: bool = False):
        return self._tax_benefit_system.get_variable(variable_name, check_existence)

    def check_variable_defined_for_entity(self, variable_name: str) -> None:
        variable_entity = self.get_variable(variable_name, check_existence=True).entity
        # Should be this:
        # if variable_entity is not self:
        if variable_entity.key != self.key:
            message = os.linesep.join(
                [
                    (
                        f"You tried to compute the variable '{variable_name}' "
                        f"for the entity '{self.plural}';"
                    ),
                    (
                        f"however the variable '{variable_name}' is defined "
                        f"for '{variable_entity.plural}'."
                    ),
                    "Learn more about entities in our documentation:",
                    "<https://openfisca.org/doc/coding-the-legislation/50_entities.html>.",
                ]
            )
            raise ValueError(message)
