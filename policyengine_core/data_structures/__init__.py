"""Schemas for the metadata of parameters and parameter nodes, references and units.

Country packages can follow these classes when writing parameter metadata, so
that it stays consistent between packages.
"""

from .parameter_metadata import *
from .parameter_node_metadata import *
from .reference import Reference
from .unit import Unit
