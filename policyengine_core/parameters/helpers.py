"""Loading parameter files into parameter objects, and checking what they hold."""

import re
import traceback
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from policyengine_core import parameters
from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters import config
from policyengine_core.warnings import ParameterKeyWarning

if TYPE_CHECKING:
    from policyengine_core.parameters.parameter import Parameter
    from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
    from policyengine_core.parameters.parameter_node import ParameterNode
    from policyengine_core.parameters.parameter_scale import ParameterScale


def contains_nan(vector) -> bool | np.bool_:
    """Return whether the NumPy array ``vector`` holds a NaN, in any of its fields."""
    if np.issubdtype(vector.dtype, np.record) or np.issubdtype(vector.dtype, np.void):
        return any(contains_nan(vector[name]) for name in vector.dtype.names)
    return np.isnan(vector).any()


def load_parameter_file(
    file_path: str, name: str = ""
) -> "ParameterNode | Parameter | ParameterScale":
    """Load parameters from a YAML file (or a directory containing YAML files).

    :returns: An instance of :class:`.ParameterNode` or :class:`.ParameterScale` or
        :class:`.Parameter`.
    """
    # Path("") is the current folder; os.path.exists("") was False.
    if file_path == "" or not Path(file_path).exists():
        msg = f"{file_path} does not exist"
        raise ValueError(msg)
    if Path(file_path).is_dir():
        return parameters.ParameterNode(name, directory_path=file_path)
    data = _load_yaml_file(file_path)
    return _parse_child(name, data, file_path)


def _compose_name(path, child_name=None, item_name=None):
    if not path:
        return child_name
    if child_name is not None:
        return f"{path}.{child_name}"
    if item_name is not None:
        return f"{path}[{item_name}]"
    return None


def _load_yaml_file(file_path: str) -> Any:  # noqa: ANN401  # parsed YAML of unknown shape
    with Path(file_path).open(encoding="utf-8") as f:
        try:
            return config.yaml.load(f, Loader=config.Loader)
        except (
            config.yaml.scanner.ScannerError,
            config.yaml.parser.ParserError,
        ) as error:
            stack_trace = traceback.format_exc()
            msg = "Invalid YAML. Check the traceback above for more details."
            raise ParameterParsingError(
                msg,
                file_path,
                stack_trace,
            ) from error
        except Exception as error:
            stack_trace = traceback.format_exc()
            msg = (
                "Invalid parameter file content. Check the traceback above "
                "for more details."
            )
            raise ParameterParsingError(
                msg,
                file_path,
                stack_trace,
            ) from error


def _parse_child(
    child_name, child: dict, child_path
) -> "Parameter | ParameterScale | ParameterNode":
    if "values" in child:
        return parameters.Parameter(child_name, child, child_path)
    if "brackets" in child:
        return parameters.ParameterScale(child_name, child, child_path)
    # Route date-shaped keys to Parameter even when the date is malformed.
    if isinstance(child, dict) and all(
        re.fullmatch(r"\d{4}(?:-\d{1,2})*\n?", str(key)) for key in child
    ):
        return parameters.Parameter(child_name, child, child_path)
    return parameters.ParameterNode(child_name, data=child, file_path=child_path)


def _validate_parameter(
    parameter: "Parameter | ParameterAtInstant | ParameterNode | ParameterScale",
    data: object,
    data_type: type[dict] | type[list] | None = None,
    allowed_keys: Iterable[str] | None = None,
    metadata_path: str | None = None,
) -> None:
    type_map = {
        dict: "object",
        list: "array",
    }

    if data_type is not None and not isinstance(data, data_type):
        msg = f"'{parameter.name}' must be of type {type_map[data_type]}."
        raise ParameterParsingError(
            msg,
            parameter.file_path,
        )

    if isinstance(data, dict):
        _validate_metadata(parameter, data.get("metadata"), metadata_path)

    if allowed_keys is not None and isinstance(data, dict):
        _warn_on_unknown_keys(parameter, data, allowed_keys)


def _validate_metadata(
    parameter: "Parameter | ParameterAtInstant | ParameterNode | ParameterScale",
    metadata: object,
    metadata_path: str | None,
) -> None:
    if not isinstance(metadata, dict):
        return
    if "propagate_metadata_exclude" in metadata:
        excluded = metadata["propagate_metadata_exclude"]
        if not isinstance(excluded, list) or any(
            not isinstance(key, str) or not key.strip() for key in excluded
        ):
            msg = (
                f"Invalid metadata for {parameter.name!r}. "
                "`propagate_metadata_exclude` must be a list of non-empty string keys."
            )
            raise ParameterParsingError(msg, metadata_path or parameter.file_path)

    if "uprating" not in metadata or "rounding" not in metadata:
        return

    msg = (
        f"Invalid uprating metadata for '{parameter.name}': `rounding` "
        "must be nested inside "
        "`uprating`; placing both keys at the same level causes the rounding "
        "rule to be ignored."
    )
    raise ParameterParsingError(
        msg,
        parameter.file_path,
    )


def _warn_on_unknown_keys(
    parameter: "Parameter | ParameterAtInstant | ParameterNode | ParameterScale",
    data: dict,
    allowed_keys: Iterable[str],
) -> None:
    """Warn about keys placed alongside the recognized parameter keys.

    Unknown siblings are silently discarded by the loader. The most damaging
    case is an ``uprating:`` block written next to ``values:`` instead of under
    ``metadata:``, which freezes an indexed parameter at its last explicit value
    (see issue #505). Emit a ``ParameterKeyWarning`` naming the file, the
    offending key, and the fix, rather than dropping it silently.

    This is a warning (not an error) so country packages can sweep their trees
    before it becomes a hard error in a future major release.
    """
    unknown_keys = [
        key
        for key in data
        if key not in allowed_keys and key not in config.LEGACY_COMPAT_KEYS
    ]
    for key in unknown_keys:
        location = (
            f"'{parameter.file_path}'"
            if parameter.file_path is not None
            else f"parameter '{parameter.name}'"
        )
        hint = ""
        if key == "uprating":
            hint = " Move `uprating` under `metadata:`."
        warnings.warn(
            "Unknown key '{key}' in {location} (parameter '{name}'). "
            "It sits outside the recognized keys and will be ignored.{hint} "
            "Allowed keys are: {allowed}.".format(
                key=key,
                location=location,
                name=parameter.name,
                hint=hint,
                allowed=", ".join(sorted(str(k) for k in allowed_keys)),
            ),
            ParameterKeyWarning,
            stacklevel=3,
        )
