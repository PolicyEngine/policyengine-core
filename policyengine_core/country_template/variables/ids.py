# ruff: noqa: F403, F405  # country packages copy this template, whose variables read their names from these star imports
"""ID, weight and household-membership variables of the country template."""

import numpy as np

from policyengine_core.country_api import Period
from policyengine_core.country_template.entities import *
from policyengine_core.model_api import *


class person_id(Variable):
    """Person's ID: an input that does not change over time."""

    value_type = int
    entity = Person
    definition_period = ETERNITY
    label = "Person ID"


class household_id(Variable):
    """Household's ID: an input that does not change over time."""

    value_type = int
    entity = Household
    definition_period = ETERNITY
    label = "Household ID"


class household_weight(Variable):
    """Household's weight for a year: an input."""

    value_type = float
    entity = Household
    definition_period = YEAR
    label = "Household weight"


class person_weight(Variable):
    """Person's weight for a year: the weight of the person's household."""

    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Person weight"

    def formula(person, period: Period) -> np.ndarray:
        """Return the weight of the person's household for the period."""
        return person.household("household_weight", period)


class person_household_role(Variable):
    """Person's role in their household, such as ``parent`` or ``child``.

    It is an input that does not change over time.
    """

    value_type = str
    entity = Person
    definition_period = ETERNITY
    label = "Person household role"


class person_household_id(Variable):
    """ID of the person's household: an input that does not change over time."""

    value_type = int
    entity = Person
    definition_period = ETERNITY
    label = "Person household ID"
