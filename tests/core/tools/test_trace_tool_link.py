"""``get_trace_tool_link`` builds a link to the trace tool for a scenario."""

import json
from urllib.parse import parse_qs, urlsplit

from policyengine_core.tools import get_trace_tool_link


class _Scenario:
    """A scenario that gives its JSON form, as ``get_trace_tool_link`` reads it."""

    def to_json(self) -> dict:
        return {"persons": {"you": {"salary": {"2017-01": 1000}}}}


def test_trace_tool_link_holds_the_simulation_and_the_api_address():
    link = get_trace_tool_link(
        _Scenario(),
        ["income_tax"],
        "https://api.example.org",
        "https://trace.example.org/",
    )
    parts = urlsplit(link)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
        "https://trace.example.org/"
    )
    query = parse_qs(parts.query)
    assert query["api_url"] == ["https://api.example.org"]
    assert json.loads(query["simulation"][0]) == {
        "scenarios": [{"persons": {"you": {"salary": {"2017-01": 1000}}}}],
        "variables": ["income_tax"],
    }
