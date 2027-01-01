"""Schema for a parameter's metadata, including its uprating settings."""

from typing import List, Union

from .reference import Reference


class UpratingIndex(str):
    """The name of a parameter whose values are used to uprate a parameter node."""

    __slots__ = ()


class SelfUprating(UpratingIndex):
    """A special value ("self") that indicates that the parameter node is uprated.

    It is uprated based on the fixed rate increase between two points in its history.
    """


class UpratingDay(dict):
    """A day of every year."""

    month: int
    """From 1 to 12."""

    day: int
    """The day of the month. Not 29 February, which most years don't have."""


class UpratingReadingDay(dict):
    """The day an index is read on, for the value that starts in each year."""

    month: int
    """From 1 to 12; the tax-benefit system's ``index_reading_day`` by default."""

    day: int
    """The day of the month; the system's ``index_reading_day`` by default."""

    years_before: int
    """How many years before the value's year the index is read; 0 by default."""


class UpratingIndexReading(dict):
    """The index a parameter grows with, and when it is read."""

    parameter: UpratingIndex
    """The index's name."""

    read: UpratingReadingDay
    """
    Optional. Gives the parameter one value a year. Without it, the parameter gets a
    value on each of the index's own dates.
    """

    values_start: UpratingDay
    """
    The day of the year on which each value starts, with ``read`` only; 1 January by
    default.
    """


class UpratingGrowthBase(dict):
    """A fixed amount that every later value grows from."""

    period: int | str
    """The amount's year, such as 2025, or date, such as 1997-01-01."""

    value: float
    """
    The amount. Optional: it defaults to the parameter's value at ``period``, and when
    the parameter has a value there, a stated ``value`` must match it to one part in a
    billion.
    """

    first_year: int
    """
    Optional: the first year grown. By default that is the first date after the
    parameter's last law value.
    """


class UpratingGrowthStart(dict):
    """The ``grow_from`` of a parameter that grows from a fixed amount."""

    base: UpratingGrowthBase
    """The amount, and the period it is for."""


class UpratingRounding(dict):
    """How each grown value is rounded, exactly, to a multiple of an interval."""

    type: str
    """Either 'nearest', 'upwards' or 'downwards'."""

    interval: float
    """The interval to round to."""

    halves: str
    """
    With 'nearest', where an exact half goes: 'up', the default, or 'even', the even
    multiple.
    """

    applies_to: str
    """
    'amount', the default, rounds the grown amount. 'increase', only with
    ``grow_from.base``, rounds the increase over the base amount and adds it.
    """


class UpratingLimits(dict):
    """The limits on a grown value, which apply after rounding."""

    minimum: str
    """
    'previous_value' keeps a value from falling below the one before it, and 'base',
    only with ``grow_from.base``, from falling below the base amount.
    """


class CalculatedSchema(dict):
    """The function that calculates a parameter's values from other parameters."""

    function: str
    """
    The function, as ``module:name``. The module is in the country package that owns
    the parameter's file, or is ``policyengine_core.parameters.calculations``.
    """

    inputs: list[str]
    """The names of the parameters the function reads."""

    arguments: dict
    """Other settings that the function takes."""


class UpratingRoundingConfig(dict):
    """The ``rounding`` of the older forms of uprating metadata."""

    type: str
    """Either 'nearest', 'upwards' or 'downwards'."""

    interval: float
    """The interval to round to."""

    carry_unrounded: bool
    """Deprecated: write ``grow_from: previous_value``."""


class UpratingBase(dict):
    """The statutory base amount that base-mode uprating projects from.

    Deprecated: write ``grow_from.base``, with ``rounding.applies_to: increase``.
    """

    period: int | str
    """
    The period of the base amount, in the uprating index's own periods: a year, such as
    2025, or a date, such as 1997-01-01. Base mode measures each increase from the
    index's value here.
    """

    value: float
    """
    The base amount. Optional: it defaults to the parameter's value at ``period``, and
    when the parameter has a value there, a stated ``value`` must match it to one part
    in a billion.
    """

    floor: bool
    """
    Optional, default false. When true, base mode counts the index as no lower than its
    base-period level, so the index ratio is at least 1 and a positive base never
    projects below itself, as in statutes that add the percentage (if any) by which an
    index exceeds its base-year level.
    """


class UpratingSchema(dict):
    """A schema for uprating a parameter node: a growth rule in four parts.

    The keys marked deprecated are those of the older forms, which core still reads,
    with a warning and the same values. "Older forms" in the parameters guide says what
    to write instead.
    """

    index: UpratingIndexReading
    """The index the parameter grows with, and when it is read."""

    grow_from: str | UpratingGrowthStart
    """
    What each value grows from: 'previous_value', the default, for the last law value;
    'previous_rounded_value' for the value before it, as rounded; or a fixed ``base``.
    """

    limits: UpratingLimits
    """The limits on a grown value. None by default."""

    parameter: UpratingIndex
    """
    Deprecated: write ``index.parameter``. The name of the parameter whose values are
    used to uprate the parameter node.
    """

    start_instant: int
    """
    Deprecated: write ``grow_from.base.period``. The instant to add uprated values
    after. Chained mode only.
    """

    at_defined_interval: dict
    """
    Deprecated: write ``index.read`` and ``index.values_start``. The dates between which
    each value's growth is measured, and the date it starts.
    """

    rounding: UpratingRounding | UpratingRoundingConfig | float
    """
    The rounding to apply. None by default. A bare float is deprecated. In the older
    forms, chained mode rounds the uprated amount, taking an exact half
    to the even multiple; base mode rounds the increase over the base amount, computed
    exactly on the decimals the inputs print as, taking an exact half up. A bare float
    rounds to the nearest multiple of it in either mode, and base mode also reads a bare
    int that way.
    """

    base: UpratingBase
    """
    Deprecated: write ``grow_from.base``. Opts in to base mode: each value after the
    last explicit one is the base amount plus the increase the index implies since the
    base period, with ``rounding`` applied to that increase and, with ``floor``, an
    index ratio of at least 1. Base mode takes only ``parameter``, ``base`` and
    ``rounding``.
    """


class ParameterMetadata:
    """A single legislative value that can change over time."""

    name: str
    """The name identifying this parameter. Should be snake-case and Python-safe."""

    label: str
    """The display text to use for the parameter. Should be short and less than a full
    sentence.
    """

    description: str
    """A longer description of the parameter."""

    documentation: str
    """Any relevant information about the parameter's *implementation* (not its
    legislative meaning- use the description for that field).
    """

    reference: list[Reference]
    """A list of references to legislation or other documents that define this
    parameter.
    """

    unit: str
    """The real-world meaning of a particular value."""

    uprating: UpratingIndex | UpratingSchema
    """The schema for uprating this parameter: an index's name, or a growth rule.

    With an index's name alone, the process for uprating parameter :math:`X` based on
    parameter :math:`Y` is as follows:

    1. Look at :math:`X` and :math:`Y` at the same time, and move forward in history.

    2. If :math:`Y` increases by :math:`z` percent, then increase :math:`X`
       by :math:`z` percent.

    A rule in four parts can change when the index is read, what a value grows from,
    how it is rounded and how low it can fall. See "Uprating" in the parameters guide.
    """

    calculated: CalculatedSchema
    """The function that calculates this parameter's values, in place of ``uprating``.

    See "Calculated parameters" in the parameters guide.
    """

    fiscal_year_blend: bool
    """In a system that declares a tax year (``TaxBenefitSystem.tax_year``), whether
    each year takes the average of the values over the tax year's days, each weighted
    by the number of days it applies, in place of the value on the tax year's reading
    day. Where a value in the tax year is missing or isn't a number, it takes the
    reading day's. It suits a rate or an amount that applies to a flow over the year,
    and not one where the value on a date is what applies, as for a tax on a
    transaction. False by default. See "Tax years" in the parameters guide.
    """

    preserve_calendar_dates: bool
    """In a system that declares a tax year, whether the parameter keeps its values on
    their own dates, in place of its tax years' values. False by default.
    """

    also_read_on: str
    """In a system that declares a tax year, a second day of each year, written as
    ``MM-DD``, such as ``10-06`` for 6 October. Where the value in force on that day
    differs from the year's, it also holds from that day to the end of the year, for a
    rule read on that day. A read of the year as a whole still gets the year's value.
    """
