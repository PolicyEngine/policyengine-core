"""Instants and periods: the dates and spans of time that values apply to."""

from .config import (
    DAY,
    ETERNITY,
    INSTANT_PATTERN,
    MONTH,
    YEAR,
    date_by_instant_cache,
    str_by_instant_cache,
    year_or_month_or_day_re,
)
from .helpers import (
    instant,
    instant_date,
    key_period_size,
    period,
    unit_weight,
    unit_weights,
)
from .instant_ import Instant
from .period_ import Period
