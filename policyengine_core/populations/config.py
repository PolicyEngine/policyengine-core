"""The options a population call takes in ``options``.

``ADD`` sums the variable over its own periods within the requested period
(``Simulation.calculate_add``). ``DIVIDE`` gives a month a twelfth of a
yearly variable's value for the year (``Simulation.calculate_divide``).
"""

ADD = "add"
DIVIDE = "divide"
