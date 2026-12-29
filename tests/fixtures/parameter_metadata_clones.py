"""Parameter trees, copies and edits for the parameter clone tests.

``tree_data`` builds a tree with metadata on every kind of object: nodes,
parameters, dated values, scales and brackets. Some metadata values are
nested (a list of reference dicts, a dict holding a list), which is what a
clone shares with its source.

``deep_clone`` copies a tree the way Core did before clones shared nested
metadata: every metadata dict is deep-copied. It is the reference the
differential tests compare ``clone`` against. ``interpolate_in_place`` works
out the values ``interpolate_parameters`` should give, without calling it.

``snapshot`` turns a tree into plain data, so two trees, or one tree before
and after an edit, can be compared with ``==``.

``apply_edit`` makes one edit through an API that callers use on a tree:
``Parameter.update``, assigning a value, removing one, the metadata dict's
own methods, replacing a nested metadata value with a new one, and Core's
``propagate_parameter_metadata`` and ``interpolate_parameters``.
"""

import copy
import itertools

from policyengine_core import commons
from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterNode,
    ParameterScale,
    interpolate_parameters,
    propagate_parameter_metadata,
)
from policyengine_core.periods import instant

# ``snapshot`` reads each parameter at these instants.
INSTANTS = ["2014-06-01", "2016-01-01", "2018-07-01", "2020-01-01", "2022-01-01"]


def reference(label):
    return [{"title": f"{label} act", "href": f"https://example.gov/{label}"}]


def tree_data():
    """Return the data of a tree with metadata on every kind of object.

    The metadata is nested where it can be.
    """
    return {
        "metadata": {"label": "Root", "reference": reference("root")},
        "benefit": {
            "metadata": {
                "label": "Benefit",
                "propagate_metadata_to_children": True,
                "notes": {"sources": ["benefit.pdf"]},
            },
            "amount": {
                "description": "An interpolated amount.",
                "metadata": {
                    "unit": "currency-USD",
                    "reference": reference("amount"),
                    "interpolation": {"interval": "year"},
                },
                "values": {
                    "2015-01-01": {
                        "value": 100,
                        "metadata": {"reference": reference("2015")},
                    },
                    "2019-01-01": 140,
                },
            },
            "eligible": {"2015-01-01": True, "2020-01-01": False},
        },
        "allowance": {
            "metadata": {
                "propagate_metadata_to_children": True,
                "interpolation": {"interval": "year"},
            },
            "single": {"values": {"2015-01-01": 100, "2019-01-01": 140}},
            "couple": {"values": {"2015-01-01": 200, "2019-01-01": 280}},
        },
        "tax": {
            "metadata": {"label": "Tax", "reference": reference("scale")},
            "brackets": [
                {
                    "metadata": {"notes": {"sources": ["bracket.pdf"]}},
                    "threshold": {"values": {"2015-01-01": 0}},
                    "rate": {
                        "metadata": {"reference": reference("rate")},
                        "values": {"2015-01-01": 0.1, "2018-01-01": 0.12},
                    },
                },
                {
                    "threshold": {"values": {"2015-01-01": 1_000}},
                    "rate": {"values": {"2015-01-01": 0.2}},
                },
            ],
        },
    }


def build(data=None):
    return ParameterNode(data=copy.deepcopy(tree_data() if data is None else data))


def deep_clone(item):
    """Clone ``item`` as Core did before clones shared nested metadata."""
    clone = commons.empty_clone(item)
    clone.__dict__ = item.__dict__.copy()
    clone.metadata = copy.deepcopy(item.metadata)
    if isinstance(item, ParameterAtInstant):
        return clone
    if isinstance(item, Parameter):
        clone.values_list = [deep_clone(value) for value in item.values_list]
        return clone
    if isinstance(item, ParameterScale):
        clone.brackets = [deep_clone(bracket) for bracket in item.brackets]
        for bracket in clone.brackets:
            bracket.parent = clone
        return clone
    clone.children = {key: deep_clone(child) for key, child in item.children.items()}
    for key, child in clone.children.items():
        setattr(clone, key, child)
        child.parent = clone
    clone._at_instant_cache = {}
    return clone


def interpolate_in_place(root):
    """Fill ``root`` in place with the values ``interpolate_parameters`` should give.

    The values are worked out apart from ``interpolate_parameters``, and
    ``root`` is returned.

    Each gap between two consecutive numeric values is filled at every
    interval before the later value, on a straight line between the two. A
    gap with a null value at either end stays empty. It marks the
    ``interpolation`` dict, which several objects can share, so compare it
    only on parameters that each have their own.
    """
    for parameter in root.get_descendants():
        if not isinstance(parameter, Parameter):
            continue
        metadata = parameter.metadata.get("interpolation")
        if metadata is None or metadata.get("completed", False):
            continue
        interval = metadata["interval"]
        known = sorted(parameter.values_list, key=lambda item: item.instant_str)
        filled = []
        for earlier, later in itertools.pairwise(known):
            if earlier.value is None or later.value is None:
                continue
            start = instant(earlier.instant_str)
            steps = 1
            while str(start.offset(steps, interval)) < later.instant_str:
                steps += 1
            for j in range(1, steps):
                value = earlier.value + (later.value - earlier.value) * j / steps
                filled.append(
                    ParameterAtInstant(
                        parameter.name, str(start.offset(j, interval)), data=value
                    )
                )
        parameter.values_list.extend(filled)
        parameter.values_list.sort(key=lambda item: item.instant_str, reverse=True)
        metadata["completed"] = True
    return root


def objects(root):
    """Every object in the tree, the root first, in a fixed order."""
    found = [root]
    for item in root.get_descendants():
        found.append(item)
        if isinstance(item, Parameter):
            found.extend(item.values_list)
    return found


def parameters(root):
    return [item for item in root.get_descendants() if isinstance(item, Parameter)]


def snapshot(item):
    """``item`` and everything below it as plain data."""
    metadata = copy.deepcopy(item.metadata)
    if isinstance(item, ParameterAtInstant):
        return ("value", item.instant_str, copy.deepcopy(item.value), metadata)
    if isinstance(item, Parameter):
        return (
            "parameter",
            metadata,
            [snapshot(value) for value in item.values_list],
            # Read through the parameter as well as its list.
            [item._get_at_instant(instant) for instant in INSTANTS],
            item.interpolated,
        )
    if isinstance(item, ParameterScale):
        return ("scale", metadata, [snapshot(bracket) for bracket in item.brackets])
    return (
        "node",
        metadata,
        {key: snapshot(child) for key, child in item.children.items()},
    )


def replaced(value):
    """Return a new value in place of a metadata value, leaving the old one alone."""
    if isinstance(value, dict):
        return {**value, "replaced": True}
    if isinstance(value, list):
        return [*value, "replaced"]
    return ("replaced", value)


def _edit_parameter(root, edit):
    kind = edit[0]
    parameter = parameters(root)[edit[1] % len(parameters(root))]
    if kind == "update":
        _, _, year, value = edit
        parameter.update(period=f"year:{year}:1", value=value)
    elif kind == "set value":
        _, _, position, value = edit
        values = parameter.values_list
        values[position % len(values)].value = value
    elif len(parameter.values_list) > 1:
        parameter.values_list.pop(edit[2] % len(parameter.values_list))


def _edit_metadata(root, edit):
    kind = edit[0]
    found = objects(root)
    metadata = found[edit[1] % len(found)].metadata
    if kind == "set key":
        metadata[edit[2]] = copy.deepcopy(edit[3])
    elif kind == "update keys":
        metadata.update(copy.deepcopy(edit[2]))
    elif kind == "setdefault key":
        metadata.setdefault(edit[2], copy.deepcopy(edit[3]))
    elif kind == "pop key":
        metadata.pop(edit[2], None)
    elif kind == "set interpolation":
        metadata["interpolation"] = {"interval": edit[2]}
    elif kind == "replace values":
        # Change every nested value the documented way: a new value per key.
        for key, value in list(metadata.items()):
            metadata[key] = replaced(value)
    else:
        msg = f"Unknown edit {edit!r}"
        raise ValueError(msg)


def apply_edit(root, edit):
    """Make ``edit`` on the tree under ``root``.

    Positions index ``objects(root)`` or ``parameters(root)`` modulo their
    length, so any position names something in any tree.
    """
    kind = edit[0]
    if kind == "propagate":
        propagate_parameter_metadata(root)
    elif kind == "interpolate":
        interpolate_parameters(root)
    elif kind in ("update", "set value", "remove value"):
        _edit_parameter(root, edit)
    else:
        _edit_metadata(root, edit)
