"""Reforms, which change a tax-benefit system, and reports of structural reforms."""

from .reform import Reform, set_parameter
from .reform_dictionary import ReformDictionaryError as ReformDictionaryError
from .reform_dictionary import (
    parameter_changes_from_dict as parameter_changes_from_dict,
)
from .reform_dictionary import read_period_key as read_period_key
from .reform_dictionary import (
    separate_overlapping_changes as separate_overlapping_changes,
)
from .structural_reform_report import StructuralReformReport
