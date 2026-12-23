import os
import textwrap
from typing import Any

from policyengine_core.entities.role import Role


class Entity:
    """Represents an entity (e.g. a person or a household) on which calculations run."""

    # Whether the entity's population stands on its own, with no members (see
    # ``RootEntity``). A class attribute, so entities pickled by an earlier
    # core read it as False.
    is_root = False

    # Whether an input to a variable with a formula may be supplied for some
    # records only (see ``policyengine_core.holders.partial_inputs``). Not for
    # people and their groups: country packages find those inputs in the
    # holders' storage, to move or keep them, and a partial input is not there.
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
