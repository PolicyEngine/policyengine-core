"""The part of ``Holder`` that keeps inputs given for some records only."""

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike

from policyengine_core import _text_helpers, periods
from policyengine_core.enums import Enum
from policyengine_core.errors import PartialInputError, PartialInputNotCarriedWarning
from policyengine_core.holders import partial_inputs
from policyengine_core.holders._holder_inputs import _HolderInputs
from policyengine_core.holders._input_checks import (
    _check_input_length,
    _input_period,
    _selected_input_period,
    parse_boolean_input,
)
from policyengine_core.periods import Period
from policyengine_core.simulations._input_periods import _latest_input_key

if TYPE_CHECKING:
    from policyengine_core.holders.holder import Holder
    from policyengine_core.populations import Population


class _HolderPartialInputs(_HolderInputs):
    """Record which records an input gives, and spread and refuse partial inputs."""

    population: "Population"
    # See ``Holder.__init__``.
    _partial_inputs: dict[tuple[Period, str], tuple]
    _input_masks: dict[tuple[Period, str], np.ndarray]

    def _refuse_partial_read(self, period: Period, branch_name: str) -> None:
        # Called with nothing stored under ``branch_name``: ``get_array`` would
        # read an ancestor branch's value, or nothing.
        partials = getattr(self, "_partial_inputs", None)
        if not partials:
            return
        for name in self._readable_branches(branch_name):
            if self._stores(period, name):
                return
            if (self._storage_period(period), name) in partials:
                message = (
                    f"Only some {self.variable.entity.plural} supplied "
                    f"{self.variable.name} for {period}, and its formula has "
                    "not calculated the others yet. Use Simulation.calculate "
                    "for every value, or Holder.get_partial_input for those "
                    "supplied."
                )
                raise PartialInputError(message)

    def _refuse_over_partial_inputs(self, period: Period, branch_name: str) -> None:
        """Refuse an input spread over periods some records supplied.

        A ``set_input`` helper keeps the inputs it finds in those periods:
        those stored under ``branch_name`` itself (on a branch, it replaces
        one the branch reads from its parent). It cannot keep a partial one,
        as the others are not calculated yet. A partial input spread from the
        same ``period`` is replaced instead (see ``note_spread``).

        Raises:
            ValueError: if ``branch_name`` has a partial input within
                ``period``.

        """
        if period.unit == self.variable.definition_period:
            return
        spread = self.spread_from(period, branch_name)
        for when, name in getattr(self, "_partial_inputs", None) or ():
            if (
                name == branch_name
                and when.unit != periods.ETERNITY
                and period.contains(when)
                and when not in spread
            ):
                message = (
                    f"Unable to set {self.variable.name} for {period}: only some "
                    f"{self.variable.entity.plural} supplied it for {when}, and "
                    f"that input would be lost. Set each "
                    f"{self.variable.definition_period} apart, or delete the "
                    f"input for {when} first."
                )
                raise ValueError(message)

    def input_subperiods(self, period: Period) -> list[Period]:
        """List the variable's own periods that an input for ``period`` covers."""
        selected = _selected_input_period(self.variable, period)
        return selected.get_subperiods(self.variable.definition_period)

    def note_spread(self, when: Period, period: Period, branch_name: str) -> None:
        """Note that the partial input for ``when`` was spread from ``period``.

        An input for the same whole ``period`` then replaces it, as it
        replaces what it spread before; any other input over it is refused
        (see ``_refuse_over_partial_inputs``).
        """
        key = (self._storage_period(when), branch_name)
        stored = self._partial_inputs.get(key)
        if stored is not None:
            # A holder pickled by an earlier core has no such record.
            if getattr(self, "_spread_partial_inputs", None) is None:
                self._spread_partial_inputs = {}
            self._spread_partial_inputs[key] = (period, stored)

    def spread_from(self, period: Period, branch_name: str) -> list[Period]:
        """Give the periods whose partial input was spread from ``period``.

        Only those that still hold the partial input spread there: one set
        again, or deleted, since is not given.
        """
        spread = getattr(self, "_spread_partial_inputs", None) or {}
        partials = getattr(self, "_partial_inputs", None) or {}
        return [
            when
            for (when, name), (source, stored) in spread.items()
            if name == branch_name
            and source == period
            and partials.get((when, name)) is stored
        ]

    def spread_source(self, period: Period, branch_name: str) -> Period | None:
        """Give the period a partial input was spread from.

        The partial input ``branch_name`` reads for ``period``; ``None`` if it
        was given for ``period`` itself (see ``note_spread``).
        """
        partial = self.get_partial_input(period, branch_name)
        spread = getattr(self, "_spread_partial_inputs", None) or {}
        if partial is None:
            return None
        return next(
            (source for source, stored in spread.values() if stored is partial),
            None,
        )

    def _spread_records(self, period: Period, branch_name: str) -> dict:
        """Give the records of the partial inputs spread from ``period``.

        ``_replace_spread`` deletes them.
        """
        return {
            key: (self._partial_inputs[key], self._spread_partial_inputs[key])
            for key in (
                (self._storage_period(when), branch_name)
                for when in self.spread_from(period, branch_name)
            )
        }

    def _restore_spread(self, records: dict) -> None:
        """Put back partial inputs a refused input was to replace.

        Those in ``records`` (see ``_spread_records``), for each period the
        refused input stored nothing for.
        """
        for key, (partial, spread) in records.items():
            when, name = key
            if key in self._partial_inputs or self._stores(when, name):
                continue
            self._partial_inputs[key] = partial
            self._spread_partial_inputs[key] = spread

    def _replace_spread(
        self, period: Period, values: np.ndarray, branch_name: str
    ) -> None:
        """Delete what an input for ``period`` spread before, to spread anew.

        The values are checked first, so an input refused leaves them.
        """
        spread = self.spread_from(period, branch_name)
        if not spread:
            return
        self._to_array(values, validate_nan=True)
        for when in spread:
            self.delete_arrays(when, branch_name)

    def _pending_partial_inputs(self) -> list[tuple[str, Period]]:
        # The (branch, period) of each partial input with no value stored under
        # that branch yet: its formula has not calculated the other records.
        return [
            (branch_name, period)
            for period, branch_name in getattr(self, "_partial_inputs", None) or ()
            if not self._stores(period, branch_name)
        ]

    def _full_input_values(
        self, period: Period, array: ArrayLike
    ) -> tuple[ArrayLike, np.ndarray]:
        """Read and check an input for every record: as given, and as an array."""
        array = parse_boolean_input(self.variable, period, array)
        if self.variable.value_type in (float, int) and isinstance(array, str):
            array = _text_helpers.eval_expression(array)
        values = np.asarray(array)
        self._raise_if_input_contains_nan(values)
        _check_input_length(self.variable, values, self.population.count, period)
        return array, values

    def _ignore_neutralized_input(self, array: ArrayLike) -> None:
        warning_message = (
            "You cannot set a value for the variable "
            f"{self.variable.name}, as it has been neutralized. The value "
            f"you provided ({array}) will be ignored."
        )
        warnings.warn(warning_message, Warning, stacklevel=2)

    def _set_spread_partial_input(
        self,
        period: Period,
        array: ArrayLike,
        mask: np.ndarray,
        branch_name: str,
    ) -> None:
        """Set an input some records supplied, for a longer period than ``variable``'s.

        Its helper spreads it, and each period keeps the mask.
        """
        self.check_partial_input(period, array, mask)
        filled = partial_inputs.fill_missing(self.variable, array, mask)
        holder = cast("Holder", self)
        partial_inputs.set_supplied(
            holder,
            period,
            (mask, filled),
            lambda when, given: holder.set_input(when, given, branch_name),
            branch_name,
        )

    def _checked_input_values(
        self,
        period: Period,
        array: ArrayLike,
        mask: np.ndarray | None,
        branch_name: str,
    ) -> tuple[ArrayLike, np.ndarray]:
        """Read and check the input ``set_input`` stores: as given, and as an array.

        With ``mask``, a partial input. Without it, an input for every record,
        refused over a partial one it would lose
        (see ``_refuse_over_partial_inputs``).
        """
        if mask is not None:
            return array, self._partial_input_values(period, array, mask)
        array, values = self._full_input_values(period, array)
        self._refuse_over_partial_inputs(period, branch_name)
        return array, values

    def _split_supplied(
        self, period: Period, array: ArrayLike, supplied: ArrayLike | None
    ) -> tuple[ArrayLike, np.ndarray | None, np.ndarray | None]:
        """Give the input's values, its partial-input mask and its input mask.

        A variable that can be calculated takes a partial input: the formula
        calculates the records outside the mask. One that cannot takes the
        default for them, stored as a full input with the mask kept for
        ``supplied`` (see ``set_input_mask``).
        """
        mask = partial_inputs.supplied_mask(self.variable, supplied)
        if (
            mask is None
            or partial_inputs.can_calculate(self.variable)
            or partial_inputs.spreads(self.variable, period)
        ):
            return array, mask, None
        return self._partial_input_values(period, array, mask), None, mask

    def _partial_input_values(
        self, period: Period, array: ArrayLike, mask: np.ndarray
    ) -> np.ndarray:
        """Check a partial input and give its values, one per record.

        Records outside ``mask`` take the variable's default; the formula
        calculates them (see :meth:`set_input`).
        """
        self._check_mask_length(mask)
        # An eternal variable's input for a year stands for every period.
        if self._storage_period(period).unit != self.variable.definition_period:
            message = (
                f"A partial input for {self.variable.name} must be for one "
                f"{self.variable.definition_period}, as the variable is "
                f"defined, not for {period}."
            )
            raise ValueError(message)
        return np.asarray(
            self._to_array(
                partial_inputs.fill_missing(self.variable, array, mask),
                validate_nan=True,
            )
        )

    def _check_mask_length(self, mask: np.ndarray) -> None:
        if len(mask) != self.population.count:
            message = (
                f"The supplied mask for {self.variable.name} has {len(mask)} "
                f"value(s), but there are {self.population.count} "
                f"{self.variable.entity.plural} in the simulation."
            )
            raise ValueError(message)

    def check_partial_input(
        self, period: Period, array: ArrayLike, mask: np.ndarray
    ) -> None:
        """Raise if ``set_input`` would refuse ``array`` with this mask.

        Raises:
            ValueError: if the mask, the period or the values do not fit.

        """
        if self.variable.is_neutralized:
            return
        period = _input_period(self.variable, period)
        if not partial_inputs.spreads(self.variable, period):
            self._partial_input_values(period, array, mask)
            return
        self._check_mask_length(mask)
        filled = partial_inputs.fill_missing(self.variable, array, mask)
        self._to_array(filled, validate_nan=True)

    def _set_partial_input(
        self,
        period: Period,
        values: np.ndarray,
        mask: np.ndarray,
        branch_name: str,
    ) -> None:
        """Keep the values ``mask`` marks as supplied for ``period``.

        What was stored for the period, input or calculated, gives way to the
        formula, under this branch and those it reads from.
        """
        for name in self._readable_branches(branch_name):
            if self._stores(period, name):
                self._delete_arrays(period, name)
        self._forget_partial_inputs(period, branch_name)
        if mask.any():
            key = (self._storage_period(period), branch_name)
            self._partial_inputs[key] = (mask.copy(), values)

    def get_partial_input(
        self, period: Period, branch_name: str = "default"
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Give the partial input a calculation for ``period`` uses, if any.

        It is the pair (supplied mask, values) read under ``branch_name``, or
        ``None``.
        """
        partials = getattr(self, "_partial_inputs", None)
        if not partials:
            return None
        for name in self._readable_branches(branch_name):
            if self._stores(period, name) and not self.is_derived(period, name):
                return None
            partial = partials.get((self._storage_period(period), name))
            if partial is not None:
                return partial
        return None

    def get_partial_input_periods(self, branch_name: str = "default") -> list[Period]:
        """List the periods with a partial input that ``branch_name`` reads.

        A partial input is one some records supplied, with the others left to
        the formula (see ``set_input``'s ``supplied``). ``get_known_periods``
        lists them among the others.
        """
        readable = set(self._readable_branches(branch_name))
        return list(
            dict.fromkeys(
                period
                for period, name in getattr(self, "_partial_inputs", {})
                if name in readable
            )
        )

    def _supply_masks(self) -> list[dict]:
        # The records of which records supplied an input, where there are any.
        return [
            records
            for records in (
                getattr(self, "_partial_inputs", None),
                getattr(self, "_input_masks", None),
            )
            if records
        ]

    def _forget_replaced_supply(
        self, period: Period, branch_name: str, *, derived: bool
    ) -> None:
        """Forget which records supplied the input a value just stored replaces.

        A ``derived`` value replaces none. ``_set`` calls this once the value
        is stored: an input refused before that changes nothing.
        """
        if derived:
            return
        for records in self._supply_masks():
            records.pop((self._storage_period(period), branch_name), None)

    def _forget_partial_inputs(
        self, period: Period | None = None, branch_name: str = "default"
    ) -> None:
        """Forget the partial inputs under ``branch_name``.

        Only those for periods within ``period``, or every one without it.
        """
        stores = self._supply_masks()
        if not stores:
            # Nothing to forget: ``period`` need not even parse.
            return
        if period is not None:
            # As storage keys it: an eternal variable's under ETERNITY, which
            # a deletion for any period deletes.
            period = self._storage_period(period)
        for records in stores:
            for key in list(records):
                stored_period, name = key
                if name == branch_name and (
                    period is None
                    or stored_period == period
                    or period.contains(stored_period)
                ):
                    del records[key]

    def set_input_mask(
        self, period: Period, mask: ArrayLike, branch_name: str = "default"
    ) -> None:
        """Record which records supplied the input stored for ``period``.

        For a variable without a formula, whose other records hold the
        default (``set_input`` with ``supplied=`` records it). It changes no
        value: only ``supplied`` and exports read it. A full ``set_input`` or
        ``delete_arrays`` forgets it.

        Raises:
            ValueError: if ``branch_name`` stores no input for ``period``, or
                the mask has the wrong length.

        """
        mask = np.asarray(mask, dtype=bool)
        if len(mask) != self.population.count:
            message = (
                f"The supplied mask for {self.variable.name} has {len(mask)} "
                f"value(s), but there are {self.population.count} "
                f"{self.variable.entity.plural} in the simulation."
            )
            raise ValueError(message)
        if not (
            self._stores(period, branch_name) and self._is_input(period, branch_name)
        ):
            message = (
                f"{self.variable.name} has no input for {period} on the "
                f"{branch_name} branch to record a supplied mask for."
            )
            raise ValueError(message)
        if mask.all():
            self._input_masks.pop((self._storage_period(period), branch_name), None)
        else:
            key = (self._storage_period(period), branch_name)
            self._input_masks[key] = mask.copy()

    def supplied(
        self,
        period: Period | str,
        branch_name: str = "default",
        *,
        follow_inputs: bool = False,
    ) -> np.ndarray:
        """Mark the records that supplied the value for ``period`` as an input.

        All of them for an input, those its mask marks for a partial input,
        none for a value the simulation calculated or holds no value for.

        With ``follow_inputs``, a value with no formula for ``period`` that the
        simulation uprates or carries from an earlier input
        (``variable.uprating``, or ``auto_carry_over_input_variables``) was
        supplied by the records that supplied that input, whether or not it
        has been calculated yet (see ``value_source``).
        """
        when = periods.period(period)
        if when is None:
            message = f"{period!r} is not a period."
            raise ValueError(message)
        partial = self.get_partial_input(when, branch_name)
        if partial is not None:
            return partial[0].copy()
        for name in self._readable_branches(branch_name):
            if self._stores(when, name):
                if not self._is_input(when, name):
                    break
                mask = self.get_input_mask(when, branch_name)
                if mask is not None:
                    return mask
                return np.ones(self.population.count, dtype=bool)
        source = self.value_source(when, branch_name) if follow_inputs else None
        if source is not None:
            return self.supplied(source, branch_name)
        return np.zeros(self.population.count, dtype=bool)

    def value_source(
        self, period: Period, branch_name: str = "default"
    ) -> Period | None:
        """Give the earlier input the simulation uprates or carries to ``period``.

        ``None`` where a formula gives the value there, or no input does (see
        ``fallback_input_period``).
        """
        variable = self.variable
        if self.simulation is None:
            return None
        if (
            variable.get_formula(period) is not None
            or variable.adds
            or variable.subtracts
        ):
            return None
        source, _ = self.fallback_input_period(period, branch_name)
        return None if source == period else source

    def fallback_input_period(
        self, period: Period, branch_name: str = "default"
    ) -> tuple[Period | None, bool]:
        """Give the input a value with no formula result for ``period`` comes from.

        Returns ``(source, uprate)``. With ``uprate`` true, ``source`` is the
        input that ``variable.uprating`` grows to ``period``; otherwise it is
        the input auto-carry-over carries to it, or ``None`` for neither. Both
        ``Simulation.calculate`` and ``supplied`` read it, so the records that
        supplied the source are the ones that supplied the value.

        Only inputs ``branch_name`` reads count (see ``get_input_periods``).
        Every value the simulation calculated is marked derived when cached,
        and growing or carrying one would make the result depend on which
        periods were calculated first: an integer truncated, or a float32
        rounded, at an intermediate period would compound; a later period's
        carried value would hide an earlier input; and a value masked by
        ``defined_for``, a default, a value carried from another unit, or one
        from a formula that has since ended, would replace the input. A later
        input does not carry backwards.
        """
        variable = self.variable
        input_periods = self.get_input_periods(branch_name)
        if variable.uprating is not None:
            # Uprate from an input at the variable's own unit that starts
            # before ``period``. Two can start on the same day: a yearly
            # variable stores a ``year:2012:2`` input as given, beside one
            # for ``2012``. ``_latest_input_key`` breaks the tie (the one that
            # ends last), so the source never depends on which was stored
            # first; the factor runs from the source's start either way.
            readable = set(cast("Holder", self).get_known_periods(branch_name))
            earlier = [
                input_period
                for input_period in input_periods
                if input_period in readable
                and input_period.unit == variable.definition_period
                and input_period.start < period.start
            ]
            if earlier:
                return (
                    max(
                        earlier,
                        key=lambda p: _latest_input_key(p, variable.definition_period),
                    ),
                    True,
                )
        system = getattr(self.simulation, "tax_benefit_system", None)
        if (
            getattr(system, "auto_carry_over_input_variables", False)
            and variable.calculate_output is None
        ):
            # Of the inputs that start no later than ``period``, the one that
            # starts last (on a tie, the one that ends last, then the larger
            # unit), preferring the variable's own definition-period unit and
            # using another only when there is none, as for an input to a
            # variable with no ``set_input`` helper.
            return (
                max(
                    (
                        input_period
                        for input_period in input_periods
                        if input_period.start <= period.start
                    ),
                    key=lambda p: _latest_input_key(p, variable.definition_period),
                    default=None,
                ),
                False,
            )
        return None, False

    def warn_if_partial_input_not_carried(
        self, period: Period, source: Period | None, branch_name: str = "default"
    ) -> None:
        """Say so if an earlier partial input does not reach ``period``.

        Called for a period with no formula result, with the ``source`` that
        ``fallback_input_period`` gives. An input for every record is uprated
        or carried there; a partial one is not, as the records that did not
        supply it have no input to carry.
        """
        system = getattr(self.simulation, "tax_benefit_system", None)
        if self.variable.uprating is None and not getattr(
            system, "auto_carry_over_input_variables", False
        ):
            return
        partial = self.get_partial_input_periods(branch_name)
        if period in partial:
            return
        passed_over = [
            when
            for when in partial
            if when.start < period.start
            and (source is None or when.start > source.start)
        ]
        if passed_over:
            latest = max(passed_over, key=lambda when: when.start)
            instead = (
                "the default"
                if source is None
                else f"the input for {source}, given for every record"
            )
            warnings.warn(
                f"Only some {self.variable.entity.plural} supplied "
                f"{self.variable.name} for {latest}, so it is not carried to "
                f"{period}, for which the variable has no formula: {period} "
                f"takes {instead}. Supply it for {period} too.",
                PartialInputNotCarriedWarning,
                stacklevel=2,
            )

    def get_input_mask(
        self, period: Period, branch_name: str = "default"
    ) -> np.ndarray | None:
        """Give the mask ``set_input_mask`` recorded for the input read.

        That is the input ``get_array(period, branch_name)`` reads; ``None``
        if no mask was recorded for it, as for an input every record supplied.
        """
        masks = getattr(self, "_input_masks", None)
        if not masks:
            return None
        for name in self._readable_branches(branch_name):
            if self._stores(period, name):
                mask = masks.get((self._storage_period(period), name))
                return None if mask is None else mask.copy()
        return None

    def _raise_if_input_contains_nan(self, value: ArrayLike) -> None:
        if self.variable.value_type not in (float, int):
            return
        value = np.asarray(value)
        try:
            if value.dtype.kind in ("O", "S", "U"):
                value = value.astype(float)
            contains_nan = np.isnan(value).any()
        except (TypeError, ValueError):
            return
        if contains_nan:
            msg = (
                f'Unable to set value for variable "{self.variable.name}", '
                "as the input contains NaN values."
            )
            raise ValueError(msg)

    def _to_array(
        self, value: ArrayLike, validate_nan: bool = False, *, divide: bool = False
    ) -> np.ndarray:
        if validate_nan and self.variable.value_type is bool:
            value = self.variable.parse_boolean_input(value)
        if not isinstance(value, np.ndarray):
            value = np.asarray(value)
        if value.ndim == 0:
            # 0-dim arrays are casted to scalar when they interact with float. We don't
            # want that.
            value = value.reshape(1)
        _check_input_length(self.variable, value, self.population.count)
        if validate_nan:
            self._raise_if_input_contains_nan(value)
        if self.variable.value_type == Enum:
            original_value = value
            value = self.variable.possible_values.encode(value)
            if value.shape != original_value.shape:
                value = self.variable.possible_values.encode(original_value.astype("O"))
        # Keep float32 totals identifiable when replaying a calculated sum.
        wide = divide and (
            self.variable.value_type is int
            or (self.variable.value_type is float and value.dtype != np.float32)
        )
        dtype = np.float64 if wide else self.variable.dtype
        if value.dtype != dtype:
            try:
                value = value.astype(dtype)
            except ValueError as error:
                msg = (
                    f'Unable to set value "{value}" for variable '
                    f'"{self.variable.name}", as the variable dtype '
                    f'"{self.variable.dtype}" does not match the value '
                    f'dtype "{value.dtype}".'
                )
                raise ValueError(msg) from error
        if validate_nan:
            self._raise_if_input_contains_nan(value)
        return value
