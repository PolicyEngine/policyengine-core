"""Where a parameter's dated value comes from: the law, a reform or a calculation."""

from __future__ import annotations

from enum import StrEnum


class ValueSource(StrEnum):
    """Where one dated value of a parameter comes from.

    On a day that several could give, a parameter reads, in this order: a
    reform's value inside its own dates, the law's value, a value calculated
    after the last law value, and the first law value copied to earlier dates.
    Between two law values the earlier one applies.
    """

    LAW = "law"
    """Stated in a parameter file, or written before a reform was applied."""

    REFORM = "reform"
    """Set by a reform."""

    CALCULATED = "calculated"
    """Worked out from other values, by growth with an index, by interpolation,
    or by a country's build step declared with ``runs_again_after_changes``."""

    BACKDATED = "backdated"
    """The first law value, copied to an earlier date."""
