"""Extend an index beyond its last projected year."""

from policyengine_core.parameters.parameter import Parameter


def extend_parameter_values(
    parameter: Parameter,
    last_projected_year: int,
    end_year: int,
    period_month: int = 1,
    period_day: int = 1,
) -> None:
    """Compound the last annual growth factor in place through the end year.

    Read and update on the same month and day each year. The final value
    stays in effect indefinitely. A zero denominator raises ValueError.
    """
    if end_year <= last_projected_year:
        return

    month_day = f"-{period_month:02d}-{period_day:02d}"
    previous_date = f"{last_projected_year - 1}{month_day}"
    previous = parameter(previous_date)
    if previous == 0:
        msg = (
            f"Cannot calculate growth for {parameter.name}: "
            f"the value on {previous_date} is zero."
        )
        raise ValueError(msg)

    value = parameter(f"{last_projected_year}{month_day}")
    factor = value / previous
    for year in range(last_projected_year + 1, end_year + 1):
        value *= factor
        parameter.update(start=f"{year}{month_day}", value=value)
