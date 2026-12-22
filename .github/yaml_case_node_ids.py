"""Give each YAML test case its own pytest node ID.

Core's YAML collector (`YamlFile.collect` in policyengine_core/tools/
test_runner.py) names every case "", so all the cases of a YAML file share
one node ID, the file's path followed by "::", and an outcome log keyed by
node ID keeps one record per file. pr.yaml's PolicyEngineUKYAML job loads
this plugin (`-p yaml_case_node_ids`) with policyengine-uk's
pytest_outcome_log plugin, so the log has one record per case, under
"<file>::<case name>". A case with no name, or with a name another case of
the file has, is numbered by its place among the file's collected cases:
"<file>::[3]" or "<file>::<case name> [3]".

The plugin replaces each case with one created under its name, through
pytest's `from_parent`, after every other plugin has filtered the collected
tests and before any test runs, so every report of a case carries its own
node ID.
"""

from collections import Counter

import pytest

from policyengine_core.tools.test_runner import YamlItem


def case_name(name: object, position: int, names: Counter[str]) -> str:
    """Return a case's name within its file, numbered if it isn't unique."""
    text = str(name or "").strip()
    if not text:
        return f"[{position}]"
    if names[text] > 1:
        return f"{text} [{position}]"
    return text


def named_case(case: YamlItem, name: str) -> YamlItem:
    """Return a case like this one, created under the name given.

    It keeps the marks other plugins added to the case while filtering, such
    as an xfail, as pytest's `add_marker` stores them: in the node's own
    marks and its keywords. They aren't made again through `pytest.mark`,
    which would check their names again under `--strict-markers`.
    """
    renamed = YamlItem.from_parent(
        case.parent,
        name=name,
        baseline_tax_benefit_system=case.baseline_tax_benefit_system,
        test=case.test,
        options=case.options,
    )
    for mark in case.own_markers:
        renamed.own_markers.append(mark)
        renamed.keywords[mark.name] = mark
    return renamed


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Replace each YAML case with one named after the case in its file."""
    cases: dict[str, list[YamlItem]] = {}
    for item in items:
        if isinstance(item, YamlItem):
            cases.setdefault(item.parent.nodeid, []).append(item)
    renamed: dict[int, YamlItem] = {}
    for file_cases in cases.values():
        names = Counter(str(case.test.get("name") or "").strip() for case in file_cases)
        for position, case in enumerate(file_cases, start=1):
            name = case_name(case.test.get("name"), position, names)
            renamed[id(case)] = named_case(case, name)
    items[:] = [renamed.get(id(item), item) for item in items]
