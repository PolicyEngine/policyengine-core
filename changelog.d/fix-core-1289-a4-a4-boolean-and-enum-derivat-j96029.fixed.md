`Simulation.derivative` now raises `TypeError` for Boolean and Enum targets even when aggregation produces a number, so use a numeric count variable to differentiate a yearly count of monthly flags.
