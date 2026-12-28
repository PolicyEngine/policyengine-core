"""Tests for the keys of a rule in ``shared_rules.toml``."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from policyengine_core.tools._rules import shared

RULES = """
[[check]]
id = "check-usage"
command = "policyengine-core check-usage"

[[rule]]
id = "core.usage.replaced-methods"
check = "check-usage"
category = "usage"
tier = "mechanical"
statement = "A package replaces no method of core's."
rationale = "docs/engineering/skills/usage-rules.md#replaced-methods"
"""


@pytest.mark.parametrize(
    ("key", "expected"),
    [("", False), ("only_shrinks = false\n", False), ("only_shrinks = true\n", True)],
    ids=["left-out", "false", "true"],
)
def test_a_rule_can_say_that_its_list_only_shrinks(key: str, *, expected: bool) -> None:
    (rule,) = shared.parse_shared_rules(RULES + key).rules
    assert asdict(rule)["only_shrinks"] is expected


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ('only_shrinks = "yes"', "only_shrinks isn't true or false"),
        ("only_shrinks = 1", "only_shrinks isn't true or false"),
        ("only_grows = true", "unknown keys ['only_grows']"),
    ],
    ids=["text", "number", "unknown-key"],
)
def test_other_values_and_other_keys_are_refused(key: str, message: str) -> None:
    with pytest.raises(shared.SharedRulesError) as refused:
        shared.parse_shared_rules(f"{RULES}{key}\n")
    assert message in str(refused.value)


def test_a_check_has_no_such_key() -> None:
    text = RULES.replace("[[rule]]", "only_shrinks = true\n\n[[rule]]")
    with pytest.raises(shared.SharedRulesError, match="unknown keys"):
        shared.parse_shared_rules(text)
