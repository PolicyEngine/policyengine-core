import pytest

from policyengine_core.tools.test_runner import YamlFile


@pytest.mark.parametrize(
    "output, options, should_pass",
    [
        ("{households: {H: {housing_occupancy_status: tenant}}}", "", True),
        ("{households: {H: {housing_occupancy_status: [tenant]}}}", "", True),
        ("{households: {H: {housing_occupancy_status: 1}}}", "", True),
        (
            "{households: {H: {housing_occupancy_status: 0}}}",
            "absolute_error_margin: 1",
            False,
        ),
        ("{households: {H: {housing_occupancy_status: owner}}}", "", False),
        ("{housing_occupancy_status: tenant}", "", True),
        ("{housing_occupancy_status: 1}", "", False),
    ],
    ids=[
        "named-member",
        "named-member-list",
        "named-code",
        "wrong-named-code-with-margin",
        "wrong-named-member",
        "unqualified-member",
        "unqualified-code",
    ],
)
def test_yaml_enum_assertion(
    request, tmp_path, tax_benefit_system, output, options, should_pass
):
    yaml_path = tmp_path / "enum.yaml"
    yaml_path.write_text(
        "period: 2017-01\n"
        "input: {persons: {A: {}}, households: "
        "{H: {parents: [A], housing_occupancy_status: tenant}}}\n"
        f"output: {output}\n"
        f"{options}\n",
        encoding="utf-8",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=tax_benefit_system,
        options={},
    )
    (item,) = list(yaml_file.collect())

    if should_pass:
        item.runtest()
    else:
        with pytest.raises(AssertionError, match="housing_occupancy_status@2017-01"):
            item.runtest()
