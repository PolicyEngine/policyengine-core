import json
import tempfile
from pathlib import Path

import pytest

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterNodeAtInstant,
    ParameterNotFoundError,
    ParameterParsingError,
    load_parameter_file,
)
from policyengine_core.periods import MONTH, Instant

FULLWIDTH_2020 = "\uff12\uff10\uff12\uff10"


def test_get_at_instant(tax_benefit_system):
    parameters = tax_benefit_system.parameters
    assert isinstance(parameters, ParameterNode), parameters
    parameters_at_instant = parameters("2016-01-01")
    assert isinstance(parameters_at_instant, ParameterNodeAtInstant), (
        parameters_at_instant
    )
    assert parameters_at_instant.taxes.income_tax_rate == 0.15
    assert parameters_at_instant.benefits.basic_income == 600


def test_param_values(tax_benefit_system):
    dated_values = {
        "2015-01-01": 0.15,
        "2014-01-01": 0.14,
        "2013-01-01": 0.13,
        "2012-01-01": 0.16,
    }

    for date, value in dated_values.items():
        assert (
            tax_benefit_system.get_parameters_at_instant(date).taxes.income_tax_rate
            == value
        )


@pytest.mark.parametrize("wrapped", [False, True])
def test_history_rejects_trailing_newline(*, wrapped: bool) -> None:
    history = {"2020-01-01\n": 7}
    data = {"values": history} if wrapped else history
    error = "Properties must be valid YYYY-MM-DD instants"
    with pytest.raises(ParameterParsingError, match=error):
        ParameterNode("tax", data={"rate": data})
    with pytest.raises(ParameterParsingError, match=error):
        Parameter("rate", data)


@pytest.mark.parametrize("wrapped", [False, True])
def test_yaml_history_rejects_trailing_newline(
    tmp_path: Path, *, wrapped: bool
) -> None:
    history = {"2020-01-01\n": 7}
    data = {"values": history} if wrapped else history
    path = tmp_path / "tax.yaml"
    path.write_text(json.dumps({"rate": data}), encoding="utf-8")
    with pytest.raises(ParameterParsingError, match="Invalid property") as exc:
        load_parameter_file(str(path))
    assert str(path) in str(exc.value)


@pytest.mark.parametrize(
    "key", ["2020-02-30", f"{FULLWIDTH_2020}-02-30", "2020-01-02-03", "0000-01-02"]
)
def test_invalid_history_dates(key: str) -> None:
    with pytest.raises(ParameterParsingError, match="Invalid property"):
        Parameter("rate", {"values": {key: 1}})


@pytest.mark.parametrize("key", ["2020", "2020-01", f"{FULLWIDTH_2020}-01-01"])
def test_history_uses_canonical_dates(key: str) -> None:
    values = {"0000-01-01": 0, key: 1, "2020-02-29": 2, "2021": "expected"}
    rate = Parameter("rate", values)
    assert [entry.instant_str for entry in rate.values_list] == [
        "2020-02-29",
        "2020-01-01",
        "0000-01-01",
    ]
    assert rate(Instant((2019, 12, 31))) == 0
    assert rate(Instant((2020, 1, 1))) == 1
    assert rate(Instant((2020, 2, 29))) == 2


@pytest.mark.parametrize("suffix", ["", "-01-01"])
def test_relative_change_with_short_dates(suffix: str) -> None:
    values = {f"2019{suffix}": 100, f"2020{suffix}": 200}
    rate = Parameter("rate", values)
    assert rate.relative_change("2019", "2020") == 1.0


def test_clone_restores_normalized_date_after_bounded_update() -> None:
    values = {"2019-01-01": 0, f"{FULLWIDTH_2020}-01-01": 1, "2021-01-01": 2}
    original = Parameter("rate", {"values": values})
    changed = original.clone()
    february = Instant((2020, 2, 1))
    changed.update(period=february.period(MONTH), value=3)
    dates = (
        Instant((2020, 1, 1)),
        february,
        Instant((2020, 3, 1)),
        Instant((2021, 1, 1)),
    )
    assert [changed(day) for day in dates] == [1, 3, 1, 2]
    assert [original(day) for day in dates] == [1, 1, 1, 2]


def test_duplicate_effective_date_excludes_placeholders() -> None:
    values = {"2020": "expected", "2020-01-01": 7}
    assert Parameter("rate", values)(Instant((2020, 1, 1))) == 7
    with pytest.raises(ParameterParsingError, match="Duplicate instant '2020-01-01'"):
        Parameter("rate", {**values, "2020-01": 3})


def test_update_rejects_trailing_newline_in_start() -> None:
    rate = Parameter("rate", {"2019-01-01": 0})
    with pytest.raises(ValueError, match="not a valid instant"):
        rate.update(start="2020-01-01\n", value=1)
    assert rate(Instant((2020, 1, 2))) == 0


def test_update_through_last_instant() -> None:
    rate = Parameter("rate", {"2019-01-01": 0, "2021-01-01": 2})
    start = Instant((2020, 1, 1))
    last = (9999, 12, 31)
    with pytest.raises(AttributeError, match="offset"):
        rate.update(start=start, stop=last, value=1)
    assert rate(Instant(last)) == 2

    rate.update(start=start, stop=Instant(last), value=1)
    assert rate(Instant((2019, 12, 31))) == 0
    assert rate(start) == rate(Instant(last)) == 1
    assert len(rate.values_list) == 2


def test_param_before_it_is_defined(tax_benefit_system):
    with pytest.raises(ParameterNotFoundError):
        _ = tax_benefit_system.get_parameters_at_instant(
            "1997-12-31"
        ).taxes.income_tax_rate


# The placeholder should have no effect on the parameter computation
def test_param_with_placeholder(tax_benefit_system):
    assert (
        tax_benefit_system.get_parameters_at_instant("2018-01-01").taxes.income_tax_rate
        == 0.15
    )


def test_stopped_parameter_before_end_value(tax_benefit_system):
    assert (
        tax_benefit_system.get_parameters_at_instant(
            "2011-12-31"
        ).benefits.housing_allowance
        == 0.25
    )


def test_stopped_parameter_after_end_value(tax_benefit_system):
    with pytest.raises(ParameterNotFoundError):
        _ = tax_benefit_system.get_parameters_at_instant(
            "2016-12-01"
        ).benefits.housing_allowance


def test_parameter_for_period(tax_benefit_system):
    income_tax_rate = tax_benefit_system.parameters.taxes.income_tax_rate
    assert income_tax_rate("2015") == income_tax_rate("2015-01-01")


def test_wrong_value(tax_benefit_system):
    income_tax_rate = tax_benefit_system.parameters.taxes.income_tax_rate
    with pytest.raises(ValueError, match="'test' is not a valid instant"):
        income_tax_rate("test")


def test_parameter_repr(tax_benefit_system):
    parameters = tax_benefit_system.parameters
    with tempfile.NamedTemporaryFile(delete=False) as parameters_file:
        parameters_file.write(repr(parameters).encode("utf-8"))
    reloaded_parameters = load_parameter_file(file_path=parameters_file.name)
    assert repr(parameters) == repr(reloaded_parameters)


def test_parameters_metadata(tax_benefit_system):
    parameter = tax_benefit_system.parameters.benefits.basic_income
    assert (
        parameter.metadata["reference"] == "https://law.gov.example/basic-income/amount"
    )
    assert parameter.metadata["unit"] == "currency-EUR"
    assert (
        parameter.values_list[0].metadata["reference"]
        == "https://law.gov.example/basic-income/amount/2015-12"
    )
    assert parameter.values_list[0].metadata["unit"] == "currency-EUR"
    scale = tax_benefit_system.parameters.taxes.social_security_contribution
    assert scale.metadata["threshold_unit"] == "currency-EUR"
    assert scale.metadata["rate_unit"] == "/1"


def test_parameter_node_metadata(tax_benefit_system):
    parameter = tax_benefit_system.parameters.benefits
    assert parameter.description == "Social benefits"

    parameter_2 = tax_benefit_system.parameters.taxes.housing_tax
    assert parameter_2.description == "Housing tax"


def test_parameter_documentation(tax_benefit_system):
    parameter = tax_benefit_system.parameters.benefits.housing_allowance
    assert (
        parameter.documentation
        == "A fraction of the rent.\nFrom the 1st of Dec 2016, the housing "
        "allowance no longer exists.\n"
    )


def test_get_descendants(tax_benefit_system):
    all_parameters = {
        parameter.name for parameter in tax_benefit_system.parameters.get_descendants()
    }
    assert all_parameters.issuperset(
        {"taxes", "taxes.housing_tax", "taxes.housing_tax.minimal_amount"}
    )


def test_name():
    parameter_data = {
        "description": "Parameter indexed by a numeric key",
        "2010": {"values": {"2006-01-01": 0.0075}},
    }
    parameter = ParameterNode("root", data=parameter_data)
    assert parameter.children["2010"].name == "root.2010"


def test_an_empty_parameter_path_does_not_exist() -> None:
    # Path("") is the current folder; os.path.exists("") was False.
    with pytest.raises(ValueError, match="does not exist"):
        load_parameter_file("")
