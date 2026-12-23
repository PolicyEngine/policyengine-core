"""Results of ``classify_keys`` (``simulations.reform_matching``).

These tests fix the refusal reason for each case in which ``classify_keys``
refuses, the order in which it checks them, and the keys it sorts into each
set otherwise, for a record whose keys reach each of its branches. The
systems and the simulation are stand-ins holding only what it reads.
"""

import types

import pytest

from policyengine_core.parameters import ParameterNode
from policyengine_core.reforms.structural_reform_report import (
    StructuralReformReport,
)
from policyengine_core.simulations.dependency_record import (
    NO_VALUE,
    UNKNOWN_SOURCES,
    CurrentLawCallRecord,
    DependencyKey,
    DependencyRecord,
    KeyRecord,
    KnownPeriodsRead,
    StoreMark,
    SystemChange,
)
from policyengine_core.simulations.reform_matching import (
    KeyClassification,
    classify_keys,
)

PERIOD = "2022"
ROOT = ("default",)
EMPTY_RECORD = DependencyRecord(keys={})
EMPTY_REPORT = StructuralReformReport()


def key(variable, branch_path=ROOT):
    return DependencyKey.of(branch_path, variable, PERIOD)


# ----- Stand-ins for systems, variables and simulations ----- #


class StubSystem:
    """A tax-benefit system holding only what ``classify_keys`` reads."""

    def __init__(self, parameters, variables, report):
        self.parameters = parameters
        self.variables = variables
        self.report = report

    def structural_reform_report(self):
        return self.report


class Salary:
    is_neutralized = False


class Tax:
    is_neutralized = False


class OtherTax:
    is_neutralized = False


class Benefit:
    is_neutralized = False


class NeutralisedBenefit:
    is_neutralized = True


def loaded_variable_class():
    """Make a variable class as the loader of a variables folder does.

    Each call makes a new class, named by its file in the folder.
    """
    return type(
        "loaded_benefit",
        (),
        {"module_name": "benefits/loaded_benefit.py", "is_neutralized": False},
    )


def current_law_variables():
    return {
        "salary": Salary(),
        "tax": Tax(),
        "benefit": Benefit(),
        "housing": Benefit(),
        "loaded_benefit": loaded_variable_class()(),
    }


def parameters(*, rate=0.1, abolished=False, extra=None):
    data = {
        "gov": {
            "abolitions": {
                "abolished_benefit": {"values": {"2000-01-01": abolished}},
                "kept_benefit": {"values": {"2000-01-01": False}},
            }
        },
        "taxes": {
            "rate": {"values": {"2010-01-01": rate}},
            "threshold": {"values": {"2010-01-01": 100}},
        },
        "system_switch": {"values": {"2010-01-01": 1}},
        **(extra or {}),
    }
    return ParameterNode("", data=data)


def system(
    *,
    report: StructuralReformReport | None = EMPTY_REPORT,
    variables=None,
    **parameter_values,
):
    return StubSystem(
        parameters(**parameter_values),
        current_law_variables() if variables is None else variables,
        report,
    )


def reform_simulation(reform_system, current_law_system=None, default_system=None):
    """Make a stand-in for the reform run's simulation.

    It compares with ``current_law_system``, or, when that is ``None``, does
    not compare with current law, and its class's
    ``default_tax_benefit_system_instance`` is ``default_system``.
    """
    return types.SimpleNamespace(
        tax_benefit_system=reform_system,
        _current_law_source=lambda: types.SimpleNamespace(
            compares=current_law_system is not None
        ),
        _current_law_system=lambda: current_law_system,
        default_tax_benefit_system_instance=default_system,
    )


# ----- Refusals ----- #

UNREPORTED = (
    "The country package does not report its structural reforms "
    "(structural_reform_report() returns None for {} system), so the reform "
    "cannot be compared with current law."
)
DIFFERENT_STRUCTURAL_REFORMS = (
    "The reform applies different structural reforms from current law: it {}."
)
CHANGED_REPORTED_PATHS = "The reform changes {}, at or near paths that {} ({})."
DETECTION = "decide which structural reforms apply"
WITHOUT_SEEDS = "the country package reports as needing a run without seeds"
ADDED_PATHS = "The reform adds parameter paths current law lacks: {}."
VARIABLES = "The reform's variables differ from current law's: it {}."
CREATORS = (
    "A recorded formula built or calculated a simulation that is not "
    "recorded with it, while calculating {}."
)
CREATOR_RECORD = DependencyRecord(
    keys={key("creator"): KeyRecord(created_simulation=True), key("plain"): KeyRecord()}
)


def changed_variables():
    variables = current_law_variables()
    del variables["benefit"]
    variables["extra"] = Benefit()
    variables["tax"] = OtherTax()
    variables["housing"] = NeutralisedBenefit()
    variables["loaded_benefit"] = loaded_variable_class()()
    return variables


def report(applied=(), detection_paths=(), paths_without_seeds=()):
    return StructuralReformReport(
        applied=applied,
        detection_paths=detection_paths,
        paths_without_seeds=paths_without_seeds,
    )


ADDED_ROOT_PARAMETER = {"other_root": {"new": {"values": {"2010-01-01": 1}}}}

REFUSALS = {
    "no current-law system": (
        system(),
        None,
        EMPTY_RECORD,
        (
            "There is no current-law system to compare the reform with: the "
            "simulation does not compare with current law and its class has no "
            "default_tax_benefit_system_instance."
        ),
    ),
    "reform unreported": (
        system(report=None),
        system(),
        EMPTY_RECORD,
        UNREPORTED.format("the reform's"),
    ),
    "current law unreported": (
        system(),
        system(report=None),
        EMPTY_RECORD,
        UNREPORTED.format("current law's"),
    ),
    "neither reported": (
        system(report=None),
        system(report=None),
        EMPTY_RECORD,
        UNREPORTED.format("the reform's and current law's"),
    ),
    "structural reforms added, before every later check": (
        system(
            report=report(applied={"b", "a"}),
            rate=0.2,
            extra=ADDED_ROOT_PARAMETER,
            variables=changed_variables(),
        ),
        system(),
        CREATOR_RECORD,
        DIFFERENT_STRUCTURAL_REFORMS.format("adds a, b"),
    ),
    "structural reforms dropped": (
        system(),
        system(report=report(applied={"c"})),
        EMPTY_RECORD,
        DIFFERENT_STRUCTURAL_REFORMS.format("drops c"),
    ),
    "structural reforms added and dropped": (
        system(report=report(applied={"a"})),
        system(report=report(applied={"c"})),
        EMPTY_RECORD,
        DIFFERENT_STRUCTURAL_REFORMS.format("adds a and drops c"),
    ),
    "detection path above a change, before an added path": (
        system(
            report=report(detection_paths={"taxes"}),
            rate=0.2,
            extra=ADDED_ROOT_PARAMETER,
        ),
        system(report=report(paths_without_seeds={"taxes.rate"})),
        EMPTY_RECORD,
        CHANGED_REPORTED_PATHS.format("taxes.rate", DETECTION, "taxes"),
    ),
    "the root as a detection path": (
        system(rate=0.2),
        system(report=report(detection_paths={""})),
        EMPTY_RECORD,
        CHANGED_REPORTED_PATHS.format("taxes.rate", DETECTION, '"" (the root)'),
    ),
    "path without seeds under a change": (
        system(rate=0.2),
        system(report=report(paths_without_seeds={"taxes.rate.extra", "other"})),
        EMPTY_RECORD,
        CHANGED_REPORTED_PATHS.format(
            "taxes.rate", WITHOUT_SEEDS, "other, taxes.rate.extra"
        ),
    ),
    "added path when reported paths match no change, before variables": (
        system(
            report=report(detection_paths={"gov"}),
            extra=ADDED_ROOT_PARAMETER,
            variables=changed_variables(),
        ),
        system(report=report(paths_without_seeds={"taxes"})),
        EMPTY_RECORD,
        ADDED_PATHS.format("other_root, other_root.new"),
    ),
    "variables differ, before the record": (
        system(variables=changed_variables()),
        system(),
        CREATOR_RECORD,
        VARIABLES.format(
            "adds extra; removes benefit; replaces tax; neutralises or restores housing"
        ),
    ),
    "a formula created a simulation": (
        system(),
        system(),
        CREATOR_RECORD,
        CREATORS.format("default:creator@2022"),
    ),
}


@pytest.mark.parametrize(
    ("reform_system", "current_law_system", "record", "reason"),
    list(REFUSALS.values()),
    ids=list(REFUSALS),
)
def test_refusal_reason(reform_system, current_law_system, record, reason):
    classification = classify_keys(
        record, reform_simulation(reform_system, current_law_system)
    )
    assert classification == KeyClassification(refusal=reason)


def test_a_simulation_without_current_law_uses_its_class_default_system():
    classification = classify_keys(
        EMPTY_RECORD,
        reform_simulation(
            system(), default_system=system(report=report(applied={"a"}))
        ),
    )
    assert classification == KeyClassification(
        refusal=DIFFERENT_STRUCTURAL_REFORMS.format("drops a")
    )


# ----- Sorting the keys ----- #

RECREATED = (*ROOT, "recreated")
ONCE = (*ROOT, "once")
REFORMED = (*ROOT, "reformed")
REFORMED_TWIN = (*ROOT, "reformed_twin")
SWITCHED = (*ROOT, "switched")
RERUN = (*ROOT, "rerun")
FLAG_SYSTEM = (*ROOT, "flag_system")

ABOLISHED = key("abolished_benefit")
TAX = key("tax")
NODE_READER = key("node_reader")
THRESHOLD_USER = key("threshold_user")
CACHED = key("cached_value")
NET_INCOME = key("net_income")
LISTER = key("period_lister")
FLAG_A = key("flagged_a")
FLAG_B = key("flagged_b")
FLAG_C = key("flagged_c")
USES_A = key("uses_flag_a")
USES_BOTH = key("uses_flags")
USES_B = key("uses_flag_b")
USES_A_AND_TAX = key("uses_flag_a_and_tax")
AFTER_RECOMPUTED = key("after_recomputed")
TWICE = key("stored_twice_value")
UNKEPT = key("unkept_value")
ON_RECREATED = key("on_recreated", RECREATED)
UNDER_RECREATED = key("under_recreated", (*RECREATED, "inner"))
ON_ONCE = key("on_once", ONCE)
SWITCHER = key("switcher")
SWITCH_SOURCE = key("switch_source")
ON_REFORMED = key("on_reformed", REFORMED)
UNDER_REFORMED = key("under_reformed", (*REFORMED, "inner"))
BESIDE_REFORMED = key("beside_reformed", REFORMED_TWIN)
ON_SWITCHED = key("on_switched", SWITCHED)
READS_SWITCHED = key("reads_switched")
ON_RERUN = key("on_rerun", RERUN)
READS_RERUN = key("reads_rerun")
ON_FLAG_SYSTEM = key("on_flag_system", FLAG_SYSTEM)


def flagged(call, **fields):
    return KeyRecord(current_law_calls=(CurrentLawCallRecord(call),), **fields)


RECORD = DependencyRecord(
    keys={
        ABOLISHED: KeyRecord(),
        TAX: KeyRecord(parameter_paths=("taxes.rate",)),
        NODE_READER: KeyRecord(parameter_paths=("taxes",)),
        THRESHOLD_USER: KeyRecord(parameter_paths=("taxes.threshold",)),
        CACHED: KeyRecord(store_marks=(StoreMark(UNKNOWN_SOURCES),)),
        NET_INCOME: KeyRecord(reads=(TAX,)),
        LISTER: KeyRecord(known_periods_reads=(KnownPeriodsRead(ROOT, "tax"),)),
        FLAG_A: flagged("baseline"),
        FLAG_B: flagged("current_law_system", reads=(TAX,)),
        FLAG_C: flagged("compares_with_current_law"),
        USES_A: KeyRecord(reads=(FLAG_A,)),
        USES_BOTH: KeyRecord(reads=(USES_A, FLAG_C)),
        USES_B: KeyRecord(reads=(FLAG_B,)),
        USES_A_AND_TAX: KeyRecord(reads=(FLAG_A, TAX)),
        AFTER_RECOMPUTED: KeyRecord(reads=(USES_A_AND_TAX,)),
        TWICE: KeyRecord(reads=(FLAG_A,), stored_twice=True),
        UNKEPT: KeyRecord(store_marks=(StoreMark(NO_VALUE),)),
        ON_RECREATED: KeyRecord(),
        UNDER_RECREATED: KeyRecord(),
        ON_ONCE: KeyRecord(),
        SWITCHER: KeyRecord(),
        SWITCH_SOURCE: KeyRecord(parameter_paths=("system_switch",)),
        ON_REFORMED: KeyRecord(),
        UNDER_REFORMED: KeyRecord(),
        BESIDE_REFORMED: KeyRecord(),
        ON_SWITCHED: KeyRecord(),
        READS_SWITCHED: KeyRecord(reads=(ON_SWITCHED,)),
        ON_RERUN: KeyRecord(),
        READS_RERUN: KeyRecord(reads=(ON_RERUN,)),
        ON_FLAG_SYSTEM: KeyRecord(),
    },
    branch_creations={RECREATED: 2, ONCE: 1},
    system_changes={
        REFORMED: SystemChange(
            changed_by=(SWITCHER,),
            reads=(SWITCH_SOURCE,),
            parameter_paths=("system_switch",),
        ),
        SWITCHED: SystemChange(parameter_paths=("taxes.rate",)),
        RERUN: SystemChange(reads=(TAX,)),
        FLAG_SYSTEM: SystemChange(changed_by=(FLAG_C,)),
    },
)


def test_keys_sorted_for_a_parameter_change_and_an_abolition():
    classification = classify_keys(
        RECORD,
        reform_simulation(system(rate=0.2, abolished=True), system()),
    )

    assert classification.refusal is None
    assert classification.recomputed == frozenset(
        {
            ABOLISHED,
            TAX,
            NODE_READER,
            CACHED,
            NET_INCOME,
            LISTER,
            FLAG_B,
            USES_B,
            USES_A_AND_TAX,
            AFTER_RECOMPUTED,
            ON_SWITCHED,
            READS_SWITCHED,
            ON_RERUN,
            READS_RERUN,
        }
    )
    assert classification.flagged == frozenset({FLAG_A, FLAG_B, FLAG_C})
    assert classification.reusable == frozenset(
        {
            THRESHOLD_USER,
            USES_A,
            USES_BOTH,
            ON_ONCE,
            SWITCHER,
            SWITCH_SOURCE,
            BESIDE_REFORMED,
        }
    )
    assert dict(classification.conditional) == {
        USES_A: frozenset({FLAG_A}),
        USES_BOTH: frozenset({FLAG_A, FLAG_C}),
    }


def test_keys_sorted_when_no_parameter_changes():
    classification = classify_keys(RECORD, reform_simulation(system(), system()))

    assert classification.refusal is None
    # With no change, a value from an unknown source is kept too.
    assert classification.recomputed == frozenset()
    assert classification.flagged == frozenset({FLAG_A, FLAG_B, FLAG_C})
    assert classification.reusable == frozenset(RECORD.keys) - {
        FLAG_A,
        FLAG_B,
        FLAG_C,
        TWICE,
        UNKEPT,
        ON_RECREATED,
        UNDER_RECREATED,
        ON_REFORMED,
        UNDER_REFORMED,
        ON_SWITCHED,
        ON_RERUN,
        ON_FLAG_SYSTEM,
    }
    assert dict(classification.conditional) == {
        USES_A: frozenset({FLAG_A}),
        USES_BOTH: frozenset({FLAG_A, FLAG_C}),
        USES_B: frozenset({FLAG_B}),
        USES_A_AND_TAX: frozenset({FLAG_A}),
        AFTER_RECOMPUTED: frozenset({FLAG_A}),
    }
