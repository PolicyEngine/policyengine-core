"""Storage representation for partially supplied numeric inputs."""

import numpy as np


class _JointInput(np.ma.MaskedArray):
    """A builder input whose masked rows were not supplied for this period."""
