"""Schema for a parameter node's metadata, including how its children are listed."""

from typing import List, Union

from .reference import Reference


class VariableBreakdown(str):
    """The name of a variable with Enum type.

    Its possible values form the child nodes in a parameter node.
    """

    __slots__ = ()


class DynamicBreakdown(str):
    """A Python expression evaluating to a list of child nodes in a parameter node."""

    __slots__ = ()


class ParameterNodeMetadata:
    """A collection of related parameters."""

    name: str
    """The name identifying this parameter node and its children (unless overridden).
    Should be snake-case and Python-safe.
    """

    label: str
    """The display text to use for the parameter node and its children (unless
    overridden). Should be short and less than a full sentence.
    """

    reference: list[Reference]
    """A list of references that apply to all descendants of this node."""

    breakdown: list[VariableBreakdown | DynamicBreakdown]
    """The sets that define this node's children, grandchildren and further descendants.

    For example:

    .. code-block:: yaml

        metadata:
            breakdown:
                - region # If `region` is an Enum-type variable with possible values
                  `[ENGLAND, WALES]` then these children will be added.
                - range(1, 7) # Safe dynamic form producing `[1, 2, 3, 4, 5, 6]`, which
                  are then added as grandchildren.
                - [True, False] # Literal collection form added as great-grandchildren.

    """

    propagate_metadata_to_children: bool
    """Whether to propagate metadata to children of this node. This excludes
    `breakdown`.
    """
