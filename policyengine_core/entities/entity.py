"""The ``Entity`` class: a kind of unit, such as a person, that variables describe."""

import os
import textwrap
from typing import TYPE_CHECKING, cast

from policyengine_core.entities.role import Role

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.variables import Variable


class Entity:
    """Represents an entity (e.g. a person or a household) on which calculations run."""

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

    def __init__(self, key: str, plural: str, label: str, doc: str) -> None:
        """Store the entity's key, plural, label and documentation.

        ``doc`` is stored without its common indentation. The entity is a person
        entity (``is_person``) and has no tax-benefit system until
        ``set_tax_benefit_system`` is called.
        """
        self.key = key
        self.label = label
        self.plural = plural
        self.doc = textwrap.dedent(doc)
        self.is_person = True
        # The tax-benefit system sets itself here when it takes the entity,
        # before any variable is looked up.
        self._tax_benefit_system: TaxBenefitSystem = cast("TaxBenefitSystem", None)

    def set_tax_benefit_system(self, tax_benefit_system: "TaxBenefitSystem") -> None:
        """Store the tax-benefit system that ``get_variable`` looks variables up in."""
        self._tax_benefit_system = tax_benefit_system

    def check_role_validity(self, role: object) -> None:
        """Raise ``ValueError`` unless ``role`` is ``None`` or exactly a ``Role``.

        The type must be ``Role`` itself, so an instance of a subclass raises.
        """
        if role is not None and type(role) is not Role:
            msg = f"{role} is not a valid role"
            raise ValueError(msg)

    def get_variable(
        self, variable_name: str, check_existence: bool = False
    ) -> "Variable":
        """Return the variable named ``variable_name`` from the tax-benefit system.

        Returns ``None`` when no variable has that name, or raises
        ``VariableNotFoundError`` instead when ``check_existence`` is true.
        """
        return self._tax_benefit_system.get_variable(variable_name, check_existence)

    def check_variable_defined_for_entity(self, variable_name: str) -> None:
        """Raise ``ValueError`` if the variable ``variable_name`` is for another entity.

        The entities are compared by key. Raises ``VariableNotFoundError`` when the
        tax-benefit system has no variable with that name.
        """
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
