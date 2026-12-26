"""Optional checks for metadata on a finished parameter tree."""

from itertools import chain

from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode

from .propagate_parameter_metadata import _inherited_metadata


def _expected_metadata(metadata: dict) -> dict:
    decision = metadata.get("propagate_metadata_to_children")
    if decision is False:
        return {}
    expected = _inherited_metadata(metadata)
    if decision:
        return expected
    return {k: v for k, v in expected.items() if k in ("unit", "period")}


def validate_parameter_metadata(root: ParameterNode) -> None:
    """Check a finished tree for missing or inconsistent inherited fields.

    With no explicit decision, only unit and period must match. Raise
    ParameterParsingError for the first inconsistent container.
    """
    for parent in chain((root,), root.get_descendants()):
        if isinstance(parent, Parameter):
            continue
        expected = _expected_metadata(parent.metadata)
        if not expected:
            continue
        mismatches = {}
        for child in parent.get_descendants():
            if isinstance(child, Parameter):
                for key, value in expected.items():
                    if key not in child.metadata or child.metadata[key] != value:
                        mismatches.setdefault(key, child.name)
        if mismatches:
            examples = ", ".join(f"{key} on {name}" for key, name in mismatches.items())
            msg = (
                f"Parameter {parent.name or '<root>'} has missing or different "
                f"metadata ({examples}). Set `propagate_metadata_to_children` "
                "to true or false, or define matching metadata on the children."
            )
            raise ParameterParsingError(msg, parent.file_path)
