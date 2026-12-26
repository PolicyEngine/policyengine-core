"""The ``ParameterAtInstant`` class: a parameter's value from one date."""

import copy
import typing

from policyengine_core import commons
from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters.config import ALLOWED_PARAM_TYPES
from policyengine_core.parameters.helpers import _validate_parameter
from policyengine_core.parameters.value_sources import ValueSource


class ParameterAtInstant:  # noqa: PLW1641  # compared by name, date and value, so unhashable on purpose
    """A value of a parameter at a given instant."""

    _allowed_keys: typing.ClassVar[set[str]] = {"value", "metadata"}

    source: ValueSource = ValueSource.LAW
    """Where the value comes from. Not part of the comparison with another value."""

    def __init__(
        self,
        name: str,
        instant_str: str,
        data: dict | None = None,
        file_path: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        """Read the value that starts at ``instant_str``, and its metadata.

        ``data`` is either the value itself, which then gets no metadata, or a
        dictionary with a ``value`` key and optionally a ``metadata`` key, whose
        items are added to a copy of the ``metadata`` argument. Raises
        ``ParameterParsingError`` for a dictionary that ``validate`` refuses.

        :param str name: name of the parameter, e.g. "taxes.some_tax.some_param"
        :param str instant_str: Date of the value in the format `YYYY-MM-DD`.
        :param dict data: Data, usually loaded from a YAML file.
        :param str file_path: The file the value was loaded from, for error messages.
        :param dict metadata: The parameter's metadata, which the value starts with.
        """
        self.name: str = name
        self.instant_str: str = instant_str
        self.file_path: str | None = file_path
        self.metadata: dict = {}

        # Accept { 2015-01-01: 4000 }
        if not isinstance(data, dict) and isinstance(data, ALLOWED_PARAM_TYPES):
            self.value = data
            return

        if metadata is not None:
            self.metadata.update(metadata)  # Inherit metadata from Parameter
        self.metadata.update(data.get("metadata", {}))
        self.validate(data)
        self.value: float = data["value"]

    def validate(self, data: dict) -> None:
        """Check that ``data`` is a dictionary with a ``value`` of an allowed type.

        Raises ``ParameterParsingError`` otherwise, or for invalid uprating
        metadata, and warns about keys other than ``value`` and ``metadata``,
        except ``reference`` and ``unit``, which pass without a warning.
        """
        _validate_parameter(self, data, data_type=dict, allowed_keys=self._allowed_keys)
        try:
            value = data["value"]
        except KeyError as error:
            msg = f"Missing 'value' property for {self.name}"
            raise ParameterParsingError(
                msg,
                self.file_path,
            ) from error
        self.validate_value(self.name, value, self.file_path)

    @staticmethod
    def validate_value(name: str, value: object, file_path: str | None = None) -> None:
        """Check a history or reform value before writing it."""
        if not isinstance(value, ALLOWED_PARAM_TYPES):
            msg = (
                f"Value in {name} has type {type(value)}, which is not one "
                f"of the allowed types ({ALLOWED_PARAM_TYPES}): {value}"
            )
            raise ParameterParsingError(
                msg,
                file_path,
            )

    def __eq__(self, other) -> bool:
        """Return whether ``other`` has the same name, date and value."""
        return (
            (self.name == other.name)
            and (self.instant_str == other.instant_str)
            and (self.value == other.value)
        )

    def __repr__(self) -> str:
        """Return ``ParameterAtInstant({<date>: <value>})``."""
        return f"ParameterAtInstant({ ({self.instant_str: self.value}) })"

    def clone(self) -> "ParameterAtInstant":
        """Return a copy of this value, with its own ``metadata`` dictionary."""
        clone = commons.empty_clone(self)
        # Set one by one, as giving the clone a dictionary takes twice the memory,
        # and a reformed system has a clone of each of the law's dated values.
        for name, attribute in self.__dict__.items():
            setattr(clone, name, attribute)
        # The clone gets its own metadata dict, but shares the values in it
        # with this one. To change a nested value, replace its key.
        clone.metadata = copy.copy(self.metadata)
        return clone
