"""Operations that ``TaxBenefitSystem`` runs on its parameter tree after loading it.

They look up parameters by name, add children to nodes for each breakdown value,
interpolate and uprate values, and copy metadata to descendants.
"""

from .get_parameter import get_parameter
from .homogenize_parameters import homogenize_parameter_structures
from .interpolate_parameters import interpolate_parameters
from .propagate_parameter_metadata import propagate_parameter_metadata
from .uprate_parameters import uprate_parameters
