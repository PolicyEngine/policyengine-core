"""The warning for an incomplete parameter scale bracket."""


class ParameterBracketWarning(UserWarning):
    """Warn when a scale skips a bracket that lacks a threshold or a value.

    Each bracket needs a ``threshold`` and an ``amount``, ``rate`` or
    ``average_rate``. A ``base`` only multiplies a rate. The loader allows
    a bracket with no value if every threshold equals positive infinity.
    """
