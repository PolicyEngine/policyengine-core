import csv
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from policyengine_core.country_template.variables.housing import (
    HousingOccupancyStatus,
)
from policyengine_core.simulations import CycleError, Simulation, SpiralError
from policyengine_core.tracers import (
    FullTracer,
    SimpleTracer,
    TraceNode,
    TracingParameterNodeAtInstant,
)

from .parameters_fancy_indexing.test_fancy_indexing import parameters


class StubSimulation(Simulation):
    def __init__(self):
        self.exception = None
        self.max_spiral_loops = 1
        self.branch_name = "default"

    def _calculate(self, variable, period):
        if self.exception:
            raise self.exception

    def invalidate_cache_entry(self, variable, period):
        pass

    def purge_cache_of_invalid_values(self):
        pass


class MockTracer:
    branch_name = "default"

    def record_calculation_start(self, variable, period, branch_name):
        self.calculation_start_recorded = True

    def record_calculation_result(self, value):
        self.recorded_result = True

    def record_calculation_end(self):
        self.calculation_end_recorded = True


@pytest.fixture
def tracer():
    return FullTracer()


@pytest.mark.parametrize("tracer", [SimpleTracer(), FullTracer()])
def test_stack_one_level(tracer):
    tracer.record_calculation_start("a", 2017)
    assert len(tracer.stack) == 1
    assert tracer.stack == [{"name": "a", "period": 2017, "branch_name": "default"}]

    tracer.record_calculation_end()
    assert tracer.stack == []


@pytest.mark.parametrize("tracer", [SimpleTracer(), FullTracer()])
def test_stack_two_levels(tracer):
    tracer.record_calculation_start("a", 2017)
    tracer.record_calculation_start("b", 2017)
    assert len(tracer.stack) == 2
    assert tracer.stack == [
        {"name": "a", "period": 2017, "branch_name": "default"},
        {"name": "b", "period": 2017, "branch_name": "default"},
    ]

    tracer.record_calculation_end()
    assert len(tracer.stack) == 1
    assert tracer.stack == [{"name": "a", "period": 2017, "branch_name": "default"}]


@pytest.mark.parametrize("tracer", [SimpleTracer(), FullTracer()])
def test_tracer_contract(tracer):
    simulation = StubSimulation()
    simulation.tracer = MockTracer()

    simulation.calculate("a", 2017)

    assert simulation.tracer.calculation_start_recorded
    assert simulation.tracer.calculation_end_recorded


def test_exception_robustness():
    simulation = StubSimulation()
    simulation.tracer = MockTracer()
    simulation.exception = Exception(":-o")

    with pytest.raises(Exception, match=":-o"):
        simulation.calculate("a", 2017)

    assert simulation.tracer.calculation_start_recorded
    assert simulation.tracer.calculation_end_recorded


@pytest.mark.parametrize("tracer", [SimpleTracer(), FullTracer()])
def test_cycle_error(tracer):
    simulation = StubSimulation()
    simulation.tracer = tracer
    tracer.record_calculation_start("a", 2017)
    simulation._check_for_cycle("a", 2017)

    tracer.record_calculation_start("a", 2017)
    with pytest.raises(CycleError):
        simulation._check_for_cycle("a", 2017)


@pytest.mark.parametrize("tracer", [SimpleTracer(), FullTracer()])
def test_spiral_error(tracer):
    simulation = StubSimulation()
    simulation.tracer = tracer
    tracer.record_calculation_start("a", 2017)
    tracer.record_calculation_start("a", 2016)
    tracer.record_calculation_start("a", 2015)

    with pytest.raises(SpiralError):
        simulation._check_for_cycle("a", 2015)


def test_full_tracer_one_calculation(tracer):
    tracer._enter_calculation("a", 2017)
    tracer._exit_calculation()
    assert tracer.stack == []
    assert len(tracer.trees) == 1
    assert tracer.trees[0].name == "a"
    assert tracer.trees[0].period == 2017
    assert tracer.trees[0].children == []


def test_full_tracer_2_branches(tracer):
    tracer._enter_calculation("a", 2017)

    tracer._enter_calculation("b", 2017)
    tracer._exit_calculation()

    tracer._enter_calculation("c", 2017)
    tracer._exit_calculation()

    tracer._exit_calculation()

    assert len(tracer.trees) == 1
    assert len(tracer.trees[0].children) == 2


def test_full_tracer_2_trees(tracer):
    tracer._enter_calculation("b", 2017)
    tracer._exit_calculation()

    tracer._enter_calculation("c", 2017)
    tracer._exit_calculation()

    assert len(tracer.trees) == 2


def test_full_tracer_3_generations(tracer):
    tracer._enter_calculation("a", 2017)
    tracer._enter_calculation("b", 2017)
    tracer._enter_calculation("c", 2017)
    tracer._exit_calculation()
    tracer._exit_calculation()
    tracer._exit_calculation()

    assert len(tracer.trees) == 1
    assert len(tracer.trees[0].children) == 1
    assert len(tracer.trees[0].children[0].children) == 1


def test_full_tracer_variable_nb_requests(tracer):
    tracer._enter_calculation("a", "2017-01")
    tracer._enter_calculation("a", "2017-02")

    assert tracer.get_nb_requests("a") == 2


def test_simulation_calls_record_calculation_result():
    simulation = StubSimulation()
    simulation.tracer = MockTracer()

    simulation.calculate("a", 2017)

    assert simulation.tracer.recorded_result


def test_record_calculation_result(tracer):
    tracer._enter_calculation("a", 2017)
    tracer.record_calculation_result(np.asarray(100))
    tracer._exit_calculation()

    assert tracer.trees[0].value == 100


def test_flat_trace(tracer):
    tracer._enter_calculation("a", 2019)
    tracer._enter_calculation("b", 2019)
    tracer._exit_calculation()
    tracer._exit_calculation()

    trace = tracer.get_flat_trace()

    assert len(trace) == 2
    assert trace["a<2019, (default)>"]["dependencies"] == ["b<2019, (default)>"]
    assert trace["b<2019, (default)>"]["dependencies"] == []


def test_flat_trace_serialize_vectorial_values(tracer):
    tracer._enter_calculation("a", 2019)
    tracer.record_parameter_access(
        "x.y.z", 2019, "default", np.asarray([100, 200, 300])
    )
    tracer.record_calculation_result(np.asarray([10, 20, 30]))
    tracer._exit_calculation()

    trace = tracer.get_serialized_flat_trace()

    assert json.dumps(trace["a<2019, (default)>"]["value"])
    assert json.dumps(
        trace["a<2019, (default)>"]["parameters"]["x.y.z<2019, (default)>"]
    )


def test_flat_trace_with_parameter(tracer):
    tracer._enter_calculation("a", 2019)
    tracer.record_parameter_access("p", "2019-01-01", "default", 100)
    tracer._exit_calculation()

    trace = tracer.get_flat_trace()

    assert len(trace) == 1
    assert trace["a<2019, (default)>"]["parameters"] == {
        "p<2019-01-01, (default)>": 100
    }


def test_flat_trace_with_cache(tracer):
    tracer._enter_calculation("a", 2019)
    tracer._enter_calculation("b", 2019)
    tracer._enter_calculation("c", 2019)
    tracer._exit_calculation()
    tracer._exit_calculation()
    tracer._exit_calculation()
    tracer._enter_calculation("b", 2019)
    tracer._exit_calculation()

    trace = tracer.get_flat_trace()

    assert trace["b<2019, (default)>"]["dependencies"] == ["c<2019, (default)>"]


def test_calculation_time():
    tracer = FullTracer()

    tracer._enter_calculation("a", 2019)
    tracer._record_start_time(1500)
    tracer._record_end_time(2500)
    tracer._exit_calculation()

    performance_json = tracer.performance_log._json()
    assert performance_json["name"] == "All calculations"
    assert performance_json["value"] == 1000

    simulation_children = performance_json["children"]
    assert simulation_children[0]["name"] == "a<2019, (default)>"
    assert simulation_children[0]["value"] == 1000


def test_calculation_time_ignores_the_calendar_clock_being_set_back(monkeypatch):
    # Each read of the calendar clock, in seconds or in nanoseconds, returns a
    # time one hour earlier than the read before, as if the system clock were
    # set back during the calculation.
    calendar_clock_seconds = itertools.count(start=2_000_000_000, step=-3600)
    monkeypatch.setattr(time, "time", lambda: float(next(calendar_clock_seconds)))
    monkeypatch.setattr(time, "time_ns", lambda: next(calendar_clock_seconds) * 10**9)

    tracer = FullTracer()
    tracer.record_calculation_start("a", 2019)
    tracer.record_calculation_end()

    assert 0 <= tracer.trees[0].calculation_time(round_=False) < 1


@pytest.fixture
def tracer_calc_time():
    tracer = FullTracer()

    tracer._enter_calculation("a", 2019)
    tracer._record_start_time(1500)

    tracer._enter_calculation("b", 2019)
    tracer._record_start_time(1600)
    tracer._record_end_time(2300)
    tracer._exit_calculation()

    tracer._enter_calculation("c", 2019)
    tracer._record_start_time(2300)
    tracer._record_end_time(2400)
    tracer._exit_calculation()

    # Cache call
    tracer._enter_calculation("c", 2019)
    tracer._record_start_time(2400)
    tracer._record_end_time(2410)
    tracer._exit_calculation()

    tracer._record_end_time(2500)
    tracer._exit_calculation()

    tracer._enter_calculation("a", 2018)
    tracer._record_start_time(1800)
    tracer._record_end_time(1800 + 200)
    tracer._exit_calculation()

    return tracer


def test_calculation_time_with_depth(tracer_calc_time):
    tracer = tracer_calc_time
    performance_json = tracer.performance_log._json()
    simulation_grand_children = performance_json["children"][0]["children"]

    assert simulation_grand_children[0]["name"] == "b<2019, (default)>"
    assert simulation_grand_children[0]["value"] == 700


def test_flat_trace_calc_time(tracer_calc_time):
    tracer = tracer_calc_time
    flat_trace = tracer.get_flat_trace()

    assert flat_trace["a<2019, (default)>"]["calculation_time"] == 1000
    assert flat_trace["b<2019, (default)>"]["calculation_time"] == 700
    assert flat_trace["c<2019, (default)>"]["calculation_time"] == 100
    assert (
        flat_trace["a<2019, (default)>"]["formula_time"] == 190
    )  # 1000 - 700 - 100 - 10
    assert flat_trace["b<2019, (default)>"]["formula_time"] == 700
    assert flat_trace["c<2019, (default)>"]["formula_time"] == 100


def test_generate_performance_tables(tracer_calc_time, tmpdir):
    _record_calculation(
        tracer_calc_time, _CalculationKey("a", 2019, "higher_earnings"), 0, 30
    )
    tracer_calc_time.generate_performance_tables(str(tmpdir))

    with (Path(tmpdir) / "performance_table.csv").open() as csv_file:
        per_calculation_reader = csv.DictReader(csv_file)
        per_calculation_rows = list(per_calculation_reader)
    assert per_calculation_reader.fieldnames == [
        "name",
        "calculation_time",
        "formula_time",
    ]
    assert [row["name"] for row in per_calculation_rows] == [
        "a<2019, (default)>",
        "b<2019, (default)>",
        "c<2019, (default)>",
        "a<2018, (default)>",
        "a<2019, (higher_earnings)>",
    ]
    a_2019_row = per_calculation_rows[0]
    assert float(a_2019_row["calculation_time"]) == 1000
    assert float(a_2019_row["formula_time"]) == 190

    with (Path(tmpdir) / "aggregated_performance_table.csv").open() as csv_file:
        aggregated_reader = csv.DictReader(csv_file)
        aggregated_rows = list(aggregated_reader)
    assert aggregated_reader.fieldnames == [
        "name",
        "branch",
        "calculation_count",
        "calculation_time",
        "formula_time",
        "avg_calculation_time",
        "avg_formula_time",
    ]
    assert [(row["name"], row["branch"]) for row in aggregated_rows] == [
        ("a", "default"),
        ("a", "higher_earnings"),
        ("b", "default"),
        ("c", "default"),
    ]
    a_row = aggregated_rows[0]
    assert int(a_row["calculation_count"]) == 2
    assert float(a_row["calculation_time"]) == 1000 + 200
    assert float(a_row["formula_time"]) == 190 + 200
    assert int(aggregated_rows[1]["calculation_count"]) == 1
    assert float(aggregated_rows[1]["calculation_time"]) == 30


def test_empty_performance_tables_replace_previous_rows(tracer_calc_time, tmp_path):
    tracer_calc_time.generate_performance_tables(str(tmp_path))
    FullTracer().generate_performance_tables(str(tmp_path))

    assert (tmp_path / "performance_table.csv").read_text().splitlines() == [
        "name,calculation_time,formula_time"
    ]
    aggregate_header = (
        "name,branch,calculation_count,calculation_time,formula_time,"
        "avg_calculation_time,avg_formula_time"
    )
    assert (tmp_path / "aggregated_performance_table.csv").read_text().splitlines() == [
        aggregate_header
    ]


def test_aggregate_calculation_times_adds_up_each_variable(tracer_calc_time):
    aggregated_times = tracer_calc_time.performance_log.aggregate_calculation_times(
        tracer_calc_time.get_flat_trace()
    )

    assert list(aggregated_times) == [
        ("a", "default"),
        ("b", "default"),
        ("c", "default"),
    ]
    assert aggregated_times[("a", "default")] == {
        "calculation_count": 2,
        "calculation_time": 1000 + 200,
        "formula_time": 190 + 200,
        "avg_calculation_time": (1000 + 200) / 2,
        "avg_formula_time": (190 + 200) / 2,
    }
    # The second request for c<2019> was answered from the cache: it is not a
    # calculation of its own.
    assert aggregated_times[("c", "default")]["calculation_count"] == 1
    assert aggregated_times[("c", "default")]["calculation_time"] == 100


@dataclass(frozen=True)
class _CalculationKey:
    """The variable, period and branch that name a calculation in a trace."""

    variable_name: str
    period: int
    branch_name: str


def _record_calculation(tracer, calculation, start, end):
    tracer._enter_calculation(
        calculation.variable_name, calculation.period, calculation.branch_name
    )
    tracer._record_start_time(start)
    tracer._record_end_time(end)
    tracer._exit_calculation()


def test_aggregate_calculation_times_keeps_branches_apart():
    tracer = FullTracer()
    tracer._enter_calculation("a", 2019, "default")
    tracer._record_start_time(0)
    _record_calculation(tracer, _CalculationKey("a", 2019, "higher_earnings"), 10, 40)
    tracer._record_end_time(100)
    tracer._exit_calculation()

    aggregated_times = tracer.performance_log.aggregate_calculation_times(
        tracer.get_flat_trace()
    )

    # a<2019> in the higher_earnings branch runs inside a<2019> in the default
    # branch, but it is another branch's calculation, so its row counts its
    # time too.
    assert list(aggregated_times) == [("a", "default"), ("a", "higher_earnings")]
    assert aggregated_times == {
        ("a", "default"): {
            "calculation_count": 1,
            "calculation_time": 100,
            "formula_time": 70,
            "avg_calculation_time": 100,
            "avg_formula_time": 70,
        },
        ("a", "higher_earnings"): {
            "calculation_count": 1,
            "calculation_time": 30,
            "formula_time": 30,
            "avg_calculation_time": 30,
            "avg_formula_time": 30,
        },
    }


@pytest.fixture
def tracer_with_calculations_of_a_inside_each_other():
    tracer = FullTracer()

    # a<2020> reads a<2019> directly, and a<2019> reads a<2018> through b<2019>.
    tracer._enter_calculation("a", 2020)
    tracer._record_start_time(0)
    tracer._enter_calculation("a", 2019)
    tracer._record_start_time(10)
    tracer._enter_calculation("b", 2019)
    tracer._record_start_time(20)
    _record_calculation(tracer, _CalculationKey("a", 2018, "default"), 30, 40)
    tracer._record_end_time(50)
    tracer._exit_calculation()
    tracer._record_end_time(60)
    tracer._exit_calculation()
    tracer._record_end_time(100)
    tracer._exit_calculation()

    # a<2016> is calculated on its own; a<2017> later reads it from the cache.
    _record_calculation(tracer, _CalculationKey("a", 2016, "default"), 200, 220)
    tracer._enter_calculation("a", 2017)
    tracer._record_start_time(300)
    _record_calculation(tracer, _CalculationKey("a", 2016, "default"), 310, 311)
    tracer._record_end_time(400)
    tracer._exit_calculation()

    return tracer


def test_aggregate_calculation_times_counts_enclosed_calculations_once(
    tracer_with_calculations_of_a_inside_each_other,
):
    tracer = tracer_with_calculations_of_a_inside_each_other

    aggregated_times = tracer.performance_log.aggregate_calculation_times(
        tracer.get_flat_trace()
    )

    assert list(aggregated_times) == [("a", "default"), ("b", "default")]
    # calculation_time adds up a<2020> (which holds a<2019> and a<2018>),
    # a<2016> (calculated on its own, not inside a<2017>) and a<2017>.
    # formula_time adds up all five: 50 + 20 + 10 + 20 + 99.
    assert aggregated_times[("a", "default")] == {
        "calculation_count": 5,
        "calculation_time": 100 + 20 + 100,
        "formula_time": 199,
        "avg_calculation_time": 220 / 5,
        "avg_formula_time": 199 / 5,
    }
    assert aggregated_times[("b", "default")] == {
        "calculation_count": 1,
        "calculation_time": 30,
        "formula_time": 20,
        "avg_calculation_time": 30,
        "avg_formula_time": 20,
    }


def test_aggregate_calculation_times_counts_a_calculation_inside_a_dropped_repeat():
    tracer = FullTracer()
    # a<2020> is calculated without reading a<2019>. After its stored value is
    # deleted, it is calculated again, and this second calculation reads
    # a<2019> for the first time. The flat trace keeps the first a<2020>, so
    # a<2019> is not inside a calculation the flat trace keeps.
    _record_calculation(tracer, _CalculationKey("a", 2020, "default"), 0, 10)
    tracer._enter_calculation("a", 2020)
    tracer._record_start_time(100)
    _record_calculation(tracer, _CalculationKey("a", 2019, "default"), 110, 140)
    tracer._record_end_time(150)
    tracer._exit_calculation()

    aggregated_times = tracer.performance_log.aggregate_calculation_times(
        tracer.get_flat_trace()
    )

    assert list(aggregated_times) == [("a", "default")]
    assert aggregated_times[("a", "default")]["calculation_count"] == 2
    assert aggregated_times[("a", "default")]["calculation_time"] == 10 + 30


def test_aggregate_calculation_times_of_part_of_the_flat_trace(
    tracer_with_calculations_of_a_inside_each_other,
):
    tracer = tracer_with_calculations_of_a_inside_each_other
    flat_trace = tracer.get_flat_trace()
    flat_trace_without_a_2020 = {
        key: calculation
        for key, calculation in flat_trace.items()
        if key != "a<2020, (default)>"
    }

    aggregated_times = tracer.performance_log.aggregate_calculation_times(
        flat_trace_without_a_2020
    )

    # Without a<2020>, a<2019> (which holds a<2018>) is the outermost.
    assert list(aggregated_times) == [("a", "default"), ("b", "default")]
    assert aggregated_times[("a", "default")]["calculation_count"] == 4
    assert aggregated_times[("a", "default")]["calculation_time"] == 50 + 20 + 100


def test_aggregate_calculation_times_refuses_another_tracers_flat_trace(
    tracer_calc_time,
):
    other_tracer = FullTracer()
    _record_calculation(other_tracer, _CalculationKey("d", 2019, "default"), 0, 10)

    with pytest.raises(ValueError, match="d<2019, \\(default\\)>"):
        tracer_calc_time.performance_log.aggregate_calculation_times(
            other_tracer.get_flat_trace()
        )


def test_rounding():
    node_a = TraceNode("a", 2017)
    node_a.start = 1.23456789
    node_a.end = node_a.start + 1.23456789e-03

    assert node_a.calculation_time() == 1.235e-03  # Keep only 3 significant figures

    node_b = TraceNode("b", 2017)
    node_b.start = node_a.start
    node_b.end = node_a.end - 1.23456789e-08
    node_a.children = [node_b]

    assert (
        node_a.formula_time() == 1.235e-08
    )  # The rounding should not prevent from calculating a precise formula_time


def test_variable_stats(tracer):
    tracer._enter_calculation("A", 2017)
    tracer._enter_calculation("B", 2017)
    tracer._enter_calculation("B", 2017)
    tracer._enter_calculation("B", 2016)

    assert tracer.get_nb_requests("B") == 3
    assert tracer.get_nb_requests("A") == 1
    assert tracer.get_nb_requests("C") == 0


def test_log_format(tracer):
    tracer._enter_calculation("A", 2017)
    tracer._enter_calculation("B", 2017)
    tracer.record_calculation_result(np.asarray([1]))
    tracer._exit_calculation()
    tracer.record_calculation_result(np.asarray([2]))
    tracer._exit_calculation()

    lines = tracer.computation_log.lines()
    assert lines[0] == "  A<2017, (default)> = [2]"
    assert lines[1] == "    B<2017, (default)> = [1]"


def test_log_format_forest(tracer):
    tracer._enter_calculation("A", 2017)
    tracer.record_calculation_result(np.asarray([1]))
    tracer._exit_calculation()

    tracer._enter_calculation("B", 2017)
    tracer.record_calculation_result(np.asarray([2]))
    tracer._exit_calculation()

    lines = tracer.computation_log.lines()
    assert lines[0] == "  A<2017, (default)> = [1]"
    assert lines[1] == "  B<2017, (default)> = [2]"


def test_log_aggregate(tracer):
    tracer._enter_calculation("A", 2017)
    tracer.record_calculation_result(np.asarray([1]))
    tracer._exit_calculation()

    lines = tracer.computation_log.lines(aggregate=True)
    assert (
        lines[0].strip()
        == "A<2017, (default)> = {'avg': np.float64(1.0), 'max': np.int64(1), "
        "'min': np.int64(1)}"
    )


def test_log_aggregate_with_enum(tracer):
    tracer._enter_calculation("A", 2017)
    tracer.record_calculation_result(
        HousingOccupancyStatus.encode(np.repeat("tenant", 100))
    )
    tracer._exit_calculation()

    lines = tracer.computation_log.lines(aggregate=True)
    assert (
        lines[0] == "  A<2017, (default)> = {'avg': "
        "EnumArray(HousingOccupancyStatus.tenant), 'max': "
        "EnumArray(HousingOccupancyStatus.tenant), 'min': "
        "EnumArray(HousingOccupancyStatus.tenant)}"
    )


def test_log_aggregate_with_strings(tracer):
    tracer._enter_calculation("A", 2017)
    tracer.record_calculation_result(np.repeat("foo", 100))
    tracer._exit_calculation()

    lines = tracer.computation_log.lines(aggregate=True)
    assert lines[0] == "  A<2017, (default)> = {'avg': '?', 'max': '?', 'min': '?'}"


def test_log_max_depth(tracer):
    tracer._enter_calculation("A", 2017)
    tracer._enter_calculation("B", 2017)
    tracer._enter_calculation("C", 2017)
    tracer.record_calculation_result(np.asarray([3]))
    tracer._exit_calculation()
    tracer.record_calculation_result(np.asarray([2]))
    tracer._exit_calculation()
    tracer.record_calculation_result(np.asarray([1]))
    tracer._exit_calculation()

    assert len(tracer.computation_log.lines()) == 3
    assert len(tracer.computation_log.lines(max_depth=4)) == 3
    assert len(tracer.computation_log.lines(max_depth=3)) == 3
    assert len(tracer.computation_log.lines(max_depth=2)) == 2
    assert len(tracer.computation_log.lines(max_depth=1)) == 1
    assert len(tracer.computation_log.lines(max_depth=0)) == 0


def test_no_wrapping(tracer):
    tracer._enter_calculation("A", 2017)
    tracer.record_calculation_result(
        HousingOccupancyStatus.encode(np.repeat("tenant", 100))
    )
    tracer._exit_calculation()

    lines = tracer.computation_log.lines()
    assert "'tenant'" in lines[0]
    assert "\n" not in lines[0]


def test_trace_enums(tracer):
    tracer._enter_calculation("A", 2017)
    tracer.record_calculation_result(
        HousingOccupancyStatus.encode(np.array(["tenant"]))
    )
    tracer._exit_calculation()

    lines = tracer.computation_log.lines()
    assert lines[0] == "  A<2017, (default)> = ['tenant']"


#  Tests on tracing with fancy indexing
zone = np.asarray(["z1", "z2", "z2", "z1"])
housing_occupancy_status = np.asarray(["owner", "owner", "tenant", "tenant"])
family_status = np.asarray(["single", "couple", "single", "couple"])


def check_tracing_params(accessor, param_key):
    tracer = FullTracer()
    tracer._enter_calculation("A", "2015-01")
    tracing_params = TracingParameterNodeAtInstant(
        parameters("2015-01-01"), tracer, None
    )
    param = accessor(tracing_params)
    assert tracer.trees[0].parameters[0].name == param_key
    assert tracer.trees[0].parameters[0].value == pytest.approx(param)


@pytest.mark.parametrize(
    "test",
    [
        (
            lambda parameters_at_instant: parameters_at_instant.rate.single.owner.z1,
            "rate.single.owner.z1",
        ),  # basic case
        (
            lambda parameters_at_instant: parameters_at_instant.rate.single.owner[zone],
            "rate.single.owner",
        ),  # fancy indexing on leaf
        (
            lambda parameters_at_instant: (
                parameters_at_instant.rate.single[housing_occupancy_status].z1
            ),
            "rate.single",
        ),  # on a node
        (
            lambda parameters_at_instant: parameters_at_instant.rate.single[
                housing_occupancy_status
            ][zone],
            "rate.single",
        ),  # double fancy indexing
        (
            lambda parameters_at_instant: (
                parameters_at_instant.rate[family_status][housing_occupancy_status].z2
            ),
            "rate",
        ),  # double + node
        (
            lambda parameters_at_instant: parameters_at_instant.rate[family_status][
                housing_occupancy_status
            ][zone],
            "rate",
        ),  # triple
    ],
)
def test_parameters(test):
    check_tracing_params(*test)


def test_browse_trace():
    tracer = FullTracer()

    tracer._enter_calculation("B", 2017)
    tracer._enter_calculation("C", 2017)
    tracer._exit_calculation()
    tracer._exit_calculation()
    tracer._enter_calculation("D", 2017)
    tracer._enter_calculation("E", 2017)
    tracer._exit_calculation()
    tracer._enter_calculation("F", 2017)
    tracer._exit_calculation()
    tracer._exit_calculation()

    browsed_nodes = [node.name for node in tracer.browse_trace()]
    assert browsed_nodes == ["B", "C", "D", "E", "F"]


def test_variable_graph_draws_with_a_pyvis_network():
    from pyvis.network import Network

    from policyengine_core.tracers.variable_graph import VariableGraph

    network = VariableGraph(FullTracer())._network()

    assert isinstance(network, Network)
    assert network.directed
    assert network.height == "100vh"


def _basic_income_graph(*months):
    from policyengine_core.country_template import CountryTaxBenefitSystem
    from policyengine_core.periods import period
    from policyengine_core.simulations import SimulationBuilder
    from policyengine_core.tracers.variable_graph import VariableGraph

    simulation = SimulationBuilder().build_default_simulation(CountryTaxBenefitSystem())
    simulation.set_input("birth", period("2017"), ["1980-01-01"])
    simulation.trace = True
    for month in months:
        simulation.calculate("basic_income", month)
    assert isinstance(simulation.tracer, FullTracer)
    return VariableGraph(simulation.tracer)


def test_graph_periods_include_later_dependencies():
    graph = _basic_income_graph("2017-01", "2016-01")
    network = graph._network()
    for root in graph.tree():
        graph._add_nodes_and_edges(network, root)

    assert "salary" in network.get_nodes()
    edges = [(edge["from"], edge["to"]) for edge in network.get_edges()]
    assert ("salary", "basic_income") in edges
    assert edges.count(("age", "basic_income")) == 1
    assert network.get_node("age")["title"].splitlines() == [
        "2017-01: [37]",
        "2016-01: [36]",
    ]


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 4])
def test_graph_depth(limit):
    graph = _basic_income_graph("2017-01")
    network = graph._network()
    for root in graph.tree(max_depth=limit):
        graph._add_nodes_and_edges(network, root)

    expected = ["basic_income", "age", "birth"][:limit]
    assert set(network.get_nodes()) == set(expected)
    assert len(network.get_edges()) == max(0, len(expected) - 1)
