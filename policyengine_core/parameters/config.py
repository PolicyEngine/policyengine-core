"""The YAML loader for parameter files, and the types and keys those files may use.

The loader is libyaml's when it is installed, and warns otherwise. It loads dates as
strings and refuses mappings with a duplicate key.
"""

import os
import typing
import warnings

import yaml

from policyengine_core.warnings import LibYAMLWarning

try:
    from yaml import CSafeLoader as Loader
except ImportError:
    message = [
        "libyaml is not installed in your environment.",
        "This can make OpenFisca slower to start.",
        (
            "Once you have installed libyaml, run 'pip uninstall pyyaml && pip "
            "install pyyaml --no-cache-dir'"
        ),
        "so that it is used in your Python environment." + os.linesep,
    ]
    warnings.warn(" ".join(message), LibYAMLWarning, stacklevel=1)
    from yaml import (
        SafeLoader as Loader,
    )

ALLOWED_PARAM_TYPES = (float, int, bool, type(None), list)
COMMON_KEYS = {"description", "metadata", "documentation"}
# Keys tolerated beside ``values:``/``value:`` for backward compatibility with
# older OpenFisca-heritage parameter files. They are recognized (not flagged by
# the unknown-key check, issue #505) even though the current convention nests
# them under ``metadata:``.
LEGACY_COMPAT_KEYS = {"reference", "unit"}
FILE_EXTENSIONS = {".yaml", ".yml"}


def date_constructor(_loader: yaml.constructor.BaseConstructor, node: yaml.Node) -> str:
    """Return the text of the YAML timestamp ``node``, so dates load as strings."""
    return node.value


yaml.add_constructor("tag:yaml.org,2002:timestamp", date_constructor, Loader=Loader)


def dict_no_duplicate_constructor(
    loader: yaml.constructor.SafeConstructor, node, deep=False
) -> dict:
    """Build a dictionary from the YAML mapping ``node``, refusing duplicate keys.

    Raises ``yaml.parser.ParserError`` for a key given twice, and
    ``yaml.constructor.ConstructorError`` for a key that can't be hashed. Merge keys
    (``<<``) are not counted as keys; the mapping is flattened to apply them first.
    """
    explicit_keys = {}
    for key_node, _value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in explicit_keys:
                context = ""
                raise yaml.parser.ParserError(
                    context, node.start_mark, f"Found duplicate key '{key}'"
                )
        except TypeError as exc:
            context = ""
            raise yaml.constructor.ConstructorError(
                context, node.start_mark, f"Found unhashable key '{key}'"
            ) from exc
        explicit_keys[key] = True

    loader.flatten_mapping(node)
    pairs = loader.construct_pairs(node, deep=deep)
    return dict(pairs)


yaml.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    dict_no_duplicate_constructor,
    Loader=Loader,
)
