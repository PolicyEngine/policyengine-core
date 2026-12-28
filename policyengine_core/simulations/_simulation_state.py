"""The attributes and members of ``Simulation`` that its parts use."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.data.dataset import Dataset
    from policyengine_core.data_storage.store_history import StoreHistory
    from policyengine_core.periods import Instant, Period
    from policyengine_core.populations import Population
    from policyengine_core.simulations._simulation_current_law import (
        _CurrentLawSource,
    )
    from policyengine_core.simulations.current_law_values import (
        SuppliedCurrentLawValues,
    )
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.tracers import SimpleTracer


class _SimulationState:
    """Declare what the parts use that ``Simulation`` or a later part defines.

    The declarations have no values: ``Simulation`` keeps its class
    attributes' values, and sets the others.
    """

    _calculations_in_flight: int
    _calculations_started: int
    _data_storage_dir: str
    _fast_cache: dict[Any, Any]
    _input_epoch: int
    _inputs_set: int
    _read_only: bool
    _read_only_parameters: (
        tuple[dict[str, Any] | None, tuple[tuple[Any, int], ...]] | None
    )
    _requested_variables: set[Any] | None
    _storage_dir_pid: int
    _store_history: StoreHistory | None
    _supplied_current_law: SuppliedCurrentLawValues | None
    _trace: bool | SimpleTracer
    _user_input_keys: set[tuple[str, str, Period]]
    branch_name: str
    branches: dict[str, Simulation]
    dataset: Dataset
    default_calculation_period: str
    default_input_period: str
    default_role: str
    input_variables: list[Any]
    invalidated_caches: set[Any] | set[tuple[str, Period]]
    is_over_dataset: bool
    macro_cache_read: bool
    macro_cache_write: bool
    max_spiral_loops: int
    persons: Population
    populations: dict[str, Population]
    start_instant: Instant | None
    trace: bool
    tracer: SimpleTracer

    if TYPE_CHECKING:

        @property
        def read_only(self) -> bool: ...

        @property
        def tax_benefit_system(self) -> TaxBenefitSystem: ...

        def _current_law_source(self) -> _CurrentLawSource: ...

        def _get_visible_branch_names(self) -> list[str]: ...

        def _made_data_storage_dir(self) -> bool: ...

        def create_shortcuts(self) -> None: ...

        def calculate(
            self,
            variable_name: str,
            period: Period | Instant | str | int = ...,
            map_to: str = ...,
        ) -> ArrayLike: ...

        def calculate_add(
            self, variable_name: str, period: Period | Instant | str | int = ...
        ) -> ArrayLike: ...

        def calculate_divide(
            self, variable_name: str, period: Period | Instant | str | int = ...
        ) -> ArrayLike: ...

        def get_branch(self, name: str = ...) -> Simulation: ...

        # Simulation's class attributes, which _Construction reads.
        default_tax_benefit_system: type[TaxBenefitSystem]
        default_tax_benefit_system_instance: TaxBenefitSystem
