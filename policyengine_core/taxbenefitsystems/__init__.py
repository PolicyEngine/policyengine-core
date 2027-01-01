"""The ``TaxBenefitSystem`` class, which holds a country model's rules.

A tax and benefit system holds the entities, variables and parameters that
simulations calculate with.
"""

from policyengine_core.errors import (
    VariableNameConflictError,
    VariableNotFoundError,
)

from .parameter_build import ParameterStep as ParameterStep
from .tax_benefit_system import TaxBenefitSystem
from .tax_year import TaxYear as TaxYear
