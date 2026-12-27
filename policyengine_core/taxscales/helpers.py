"""Helper functions for tax scales."""

from __future__ import annotations

import logging
import typing

from policyengine_core import taxscales
from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)

log = logging.getLogger(__name__)

if typing.TYPE_CHECKING:
    from policyengine_core.parameters import ParameterNodeAtInstant

    TaxScales = taxscales.MarginalRateTaxScale | None


@deprecated(
    "policyengine_core.taxscales.combine_tax_scales is deprecated and will be removed "
    "in a later release. It has no replacement.",
    category=CoreDeprecationWarning,
)
def combine_tax_scales(
    node: ParameterNodeAtInstant,
    combined_tax_scales: TaxScales = None,
) -> TaxScales:
    """Combine all the MarginalRateTaxScales in the node into one MarginalRateTaxScale.

    Each child of ``node`` that is a ``MarginalRateTaxScale`` is added to
    ``combined_tax_scales`` with ``add_tax_scale``; other children are logged
    and skipped. Without ``combined_tax_scales``, the combination starts from a
    new scale named after the node's first child, with a rate of 0 from 0. An
    empty node returns ``combined_tax_scales`` as given.
    """
    name = next(iter(node or []), None)

    if name is None:
        return combined_tax_scales

    if combined_tax_scales is None:
        combined_tax_scales = taxscales.MarginalRateTaxScale(name=name)
        combined_tax_scales.add_bracket(0, 0)

    for child_name in node:
        child = node[child_name]

        if isinstance(child, taxscales.MarginalRateTaxScale):
            combined_tax_scales.add_tax_scale(child)

        else:
            log.info(
                "Skipping %s with value %s because it is not a marginal rate tax scale",
                child_name,
                child,
            )

    return combined_tax_scales
