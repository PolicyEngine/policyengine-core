"""The switches under ``gov.abolitions`` that set a calculated variable to zero."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from policyengine_core.parameters import ParameterNode

if TYPE_CHECKING:
    from collections.abc import Iterable

    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )
    from policyengine_core.variables import Variable


def add_abolition_switches(system: TaxBenefitSystem) -> None:
    """Add the switches, as the build step ``add_abolition_switches``."""
    system.add_abolition_parameters()


def abolition_switches(variables: Iterable[Variable]) -> dict[str, dict]:
    """Return the data of a switch for each calculated numeric variable, by name."""
    return {
        variable.name: {
            "description": f"Set all values of {variable.label} to zero.",
            "values": {
                "0000-01-01": False,
            },
            "metadata": {
                "label": f"Abolish {variable.label}",
                "unit": "bool",
            },
        }
        for variable in variables
        if not variable.is_input_variable()
        and variable.value_type in (bool, float, int)
    }


def add_missing_abolition_switches(system: TaxBenefitSystem) -> None:
    """Add a switch for each variable a reform added, where core made the switches."""
    system.add_abolition_parameters()
    government = cast("ParameterNode", system.parameters).children.get("gov")
    if not isinstance(government, ParameterNode):
        return
    switches = government.children.get("abolitions")
    # A country package's own switches come from its files.
    if not isinstance(switches, ParameterNode) or switches.file_path is not None:
        return
    missing = abolition_switches(
        variable
        for name, variable in system.variables.items()
        if name not in switches.children
    )
    if missing:
        switches.merge(ParameterNode(name="gov.abolitions", data=missing))
