"""Period unit names, the instant string pattern, and caches of dates and strings."""

import re
import typing

DAY = "day"
MONTH = "month"
YEAR = "year"
ETERNITY = "eternity"

# Matches "2015", "2015-01", "2015-01-01"
# Does not match "2015-13", "2015-12-32"
INSTANT_PATTERN = re.compile(
    r"^\d{4}(?:-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12][0-9]|3[01]))?)?\Z"
)

date_by_instant_cache: dict = {}
str_by_instant_cache: dict = {}
year_or_month_or_day_re = re.compile(
    r"(18|19|20)\d{2}(-(0?[1-9]|1[0-2])(-([0-2]?\d|3[0-1]))?)?$"
)
