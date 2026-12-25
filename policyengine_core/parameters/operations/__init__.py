"""Operations on a parameter tree, and the lookup of a parameter by its name.

After loading its parameter tree, ``TaxBenefitSystem`` runs the operations that add
children to nodes for each breakdown value, interpolate and uprate values, and copy
metadata to descendants. ``get_parameter``, which looks up a parameter by name, isn't
one of them: uprating calls it, and ``TaxBenefitSystem`` doesn't call it directly.
"""

from .get_parameter import get_parameter
from .homogenize_parameters import homogenize_parameter_structures
from .interpolate_parameters import interpolate_parameters
from .propagate_parameter_metadata import (
    propagate_parameter_metadata,
)
from .uprate_parameters import uprate_parameters
from .validate_parameter_metadata import (
    validate_parameter_metadata as validate_parameter_metadata,
)
