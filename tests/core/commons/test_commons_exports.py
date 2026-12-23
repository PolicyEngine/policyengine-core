"""The names ``policyengine_core.commons`` exports with ``import *``."""

from policyengine_core import commons

# The three lists that ``commons.__all__`` was built from.
FORMULA_NAMES = ["apply_thresholds", "concat", "switch"]
MISC_NAMES = ["empty_clone", "stringify_array"]
RATE_NAMES = ["average_rate", "marginal_rate"]


def test_all_holds_the_same_seven_names():
    assert sorted(commons.__all__) == sorted(FORMULA_NAMES + MISC_NAMES + RATE_NAMES)
    assert len(commons.__all__) == len(set(commons.__all__))


def test_each_exported_name_is_defined():
    for name in commons.__all__:
        assert callable(getattr(commons, name))
