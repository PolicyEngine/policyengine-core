"""Run the country template examples in the parameter guide."""

import doctest
from pathlib import Path


def test_reading_parameter_values() -> None:
    guide = Path(__file__).resolve().parents[3] / "docs/usage/parameters.md"
    page = guide.read_text(encoding="utf-8")
    _, heading, rest = page.partition("## Reading parameter values")
    assert heading
    section = rest.split("\n## ", 1)[0]
    examples = doctest.DocTestParser().get_doctest(
        section.replace("```", "\n"), {}, "Reading parameter values", str(guide), 0
    )
    result = doctest.DocTestRunner().run(examples)
    assert result.attempted > 0
    assert result.failed == 0
