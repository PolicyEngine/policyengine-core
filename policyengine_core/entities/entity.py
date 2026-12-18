import os
import textwrap
from typing import Any

from policyengine_core.entities.role import Role


class Entity:
    """Represents an entity (e.g. a person, a household, etc.) on which calculations can be run."""

    # Whether the entity's population stands on its own, with no members (see
    # ``RootEntity``). A class attribute, so entities pickled by an earlier
    # core read it as False.
    is_root = False

    # Whether an input to a variable with a formula may be supplied for some
    # records only (see ``policyengine_core.holders.partial_inputs``). Root
    # entities do. People and their groups do only where the country asks
    # (``build_entity(..., takes_partial_inputs=True)``): a country package
    # that finds inputs with ``Holder.get_known_periods`` and
    # ``Holder.get_array`` must first read a partial input as one (see
    # ``Holder.get_partial_input``), as ``get_array`` refuses it.
    takes_partial_inputs = False

    def __init__(self, key: str, plural: str, label: str, doc: str):
        self.key = key
        self.label = label
        self.plural = plural
        self.doc = textwrap.dedent(doc)
        self.is_person = True
        self._tax_benefit_system = None

    def set_tax_benefit_system(self, tax_benefit_system) -> None:
        self._tax_benefit_system = tax_benefit_system

    def check_role_validity(self, role: Any) -> None:
        if role is not None and not type(role) == Role:
            raise ValueError(f"{role} is not a valid role")

    def get_variable(self, variable_name: str, check_existence: bool = False):
        return self._tax_benefit_system.get_variable(variable_name, check_existence)

    def check_variable_defined_for_entity(self, variable_name: str) -> None:
        variable_entity = self.get_variable(variable_name, check_existence=True).entity
        # Should be this:
        # if variable_entity is not self:
        if variable_entity.key != self.key:
            message = os.linesep.join(
                [
                    f"You tried to compute the variable '{variable_name}' for the entity '{self.plural}';",
                    f"however the variable '{variable_name}' is defined for '{variable_entity.plural}'.",
                    "Learn more about entities in our documentation:",
                    "<https://openfisca.org/doc/coding-the-legislation/50_entities.html>.",
                ]
            )
            raise ValueError(message)
