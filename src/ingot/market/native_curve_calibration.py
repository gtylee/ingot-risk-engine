"""Compile native yield recipes to the shared, source-faithful helper builders."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from typing import Mapping

import QuantLib as ql

from ingot.conventions.indices import make_index, resolve_deposit_index, resolve_index_from_map
from ingot.conventions.registry import IndexConventionRegistry
from ingot.domain.validation import _finite, _text
from ingot.errors import UnsupportedInputError
from ingot.market.curves import build_helper_curve_with_evidence
from ingot.market.native_calibration_types import (
    AverageOisSegment, DepositSegment, FraSegment, FuturesSegment,
    OisSegment, TermSwapSegment, YieldCurveRecipe, _days,
)
from ingot.market.native_inputs import DatedCurve
from ingot.market.native_recipes import _ql_curve
from ingot.market.ql_conventions import _bday, _source_calendar, _day_counter, _period
from ingot.market_builders.future_helper import _exact_history
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.market_types import (
    AverageOisCompositeSpec, CurveHelperSegmentSpec, CurveQuoteSpec,
    FutureMarketQuoteSpec, SelectedCurveSpec,
)


@dataclass(frozen=True, slots=True)
class YieldCurveCalibration:
    """Owned nodes are returned separately; no live QuantLib helper escapes.

    Source receipt binds dated recipe, dependencies and selected historical
    fixings. Unused quote IDs (for instance expired futures or lower-priority
    duplicate pillars) remain identifiable, rather than disappearing silently.
    """

    curve_id: str
    source_identity: str
    pillars: tuple[HelperPillar, ...]
    dependency_identities: tuple[tuple[str, str], ...]
    cashflows: tuple[RateHelperCashflowGroup, ...]
    quote_units: tuple[tuple[str, str], ...]
    source_receipt: str
    asof: date
    recipe: YieldCurveRecipe
    calibration_fixings: tuple[tuple[str, date, float], ...]
    unused_quote_ids: tuple[str, ...]


def _registered_index(recipe, inventory, name, *, tenor=None):
    canonical = resolve_index_from_map(name, tenor=tenor, overrides=recipe.index_overrides)
    if canonical.currency != recipe.currency:
        raise ValueError("helper index currency differs from selected yield curve")
    override = recipe.index_overrides.get(canonical.name)
    index = inventory.get(canonical.name)
    if index is None:
        index = make_index(canonical.name, override=override)
        inventory[canonical.name] = index
    return canonical, index


def _deposit_index(recipe, inventory, terms, tenor):
    canonical = resolve_deposit_index(terms.index_name, tenor, overrides=recipe.index_overrides)
    return _registered_index(recipe, inventory, canonical.name)


def _quote_spec(quote_id, tenor, kind, convention_id, **geometry):
    return CurveQuoteSpec(quote_id=quote_id, tenor=tenor, optional=False,
                          segment_type=kind, convention_id=convention_id, **geometry)


def _ordinary_segment(recipe, segment, inventory):
    """Resolve explicit native quote coordinates, not source-ID string tokens."""
    terms = segment.convention
    quote_specs: list[CurveQuoteSpec] = []
    values: dict[str, float] = {}
    segment_fields = {}
    if isinstance(segment, DepositSegment):
        kind = "Deposit"
        segment_fields["deposit"] = terms
        if not terms.index_based:
            if not terms.calendar or not terms.business_day_convention or not terms.day_counter:
                raise ValueError("non-index deposit calendar, convention and day count required")
            _source_calendar(terms.calendar)
            _bday(terms.business_day_convention)
            _day_counter(terms.day_counter)
        for q in segment.quotes:
            if terms.index_based:
                _deposit_index(recipe, inventory, terms, q.tenor)
            lag = terms.settlement_days if q.forward_start_days is None else q.forward_start_days
            quote_specs.append(_quote_spec(q.quote_id, q.tenor, kind, terms.identifier,
                                           forward_start_days=lag, index_tenor=q.tenor))
            values[q.quote_id] = q.rate
        return kind, segment_fields, quote_specs, values

    canonical, index = _registered_index(recipe, inventory, terms.index_name)
    terms = replace(terms, index_name=canonical.name)
    if isinstance(segment, OisSegment):
        kind = "OIS"
        if not canonical.overnight:
            raise ValueError("OIS requires a named overnight index")
        _days(terms.spot_lag, "OIS spot lag")
        _days(terms.payment_lag, "OIS payment lag")
        if terms.spot_lag < index.fixingDays():
            raise UnsupportedInputError("ordinary OIS cannot start with an unrepresented historical fixing")
        # Native ORE ignores its parsed fixed convention/calendar for the
        # standard helper; direct Python terms must express what is applied.
        if _bday(terms.fixed_convention) != ql.ModifiedFollowing:
            raise UnsupportedInputError("ordinary OIS helper uses ModifiedFollowing accrual convention")
        if (terms.fixed_calendar is not None
                and _source_calendar(terms.fixed_calendar) != index.fixingCalendar()):
            raise UnsupportedInputError("ordinary OIS helper uses the overnight index accrual calendar")
        segment_fields.update(ois=terms, projection_curve=recipe.curve_id)
        coord = {"settlement_days": terms.spot_lag, "index_tenor": "1D"}
    elif isinstance(segment, TermSwapSegment):
        kind = "Swap"
        if canonical.overnight or canonical.tenor is None:
            raise ValueError("term swap requires a named term index")
        segment_fields.update(swap=terms, projection_curve=recipe.curve_id)
        coord = {"settlement_days": index.fixingDays(), "index_tenor": canonical.tenor}
    elif isinstance(segment, FraSegment):
        kind = "FRA"
        if canonical.overnight or canonical.tenor is None:
            raise ValueError("FRA requires a named term index")
        segment_fields["fra"] = terms
        coord = {"index_tenor": canonical.tenor}
    else:
        raise TypeError("unsupported native ordinary helper segment")
    for q in segment.quotes:
        fields = dict(coord)
        if kind == "FRA":
            if q.tenor != canonical.tenor:
                raise ValueError("FRA quote tenor differs from selected index tenor")
            fields["forward_start_tenor"] = q.forward_start_tenor
        quote_specs.append(_quote_spec(q.quote_id, q.tenor, kind, terms.identifier, **fields))
        values[q.quote_id] = q.rate
    return kind, segment_fields, quote_specs, values


def _future_segment(recipe, segment, inventory):
    terms = segment.convention
    canonical, _ = _registered_index(recipe, inventory, terms.index_name)
    terms = replace(terms, index_name=canonical.name)
    if canonical.overnight:
        if terms.netting_type not in {"Averaging", "Compounding"} or terms.date_rule not in {"IMM", "FirstDayOfMonth"}:
            raise ValueError("overnight future requires explicit averaging/compounding and supported date rule")
    elif terms.netting_type != "Averaging" or terms.date_rule not in {"IMM", "SecondThursday"}:
        raise ValueError("term future requires supported expiry rule without an overnight compounding override")
    if terms.calendar is not None:
        if terms.date_rule != "FirstDayOfMonth":
            raise ValueError("future calendar override applies only to FirstDayOfMonth rule")
        _source_calendar(terms.calendar)
    specs, values = [], {}
    for q in segment.quotes:
        if q.overnight != canonical.overnight or (not q.overnight and q.tenor != canonical.tenor):
            raise ValueError("future contract instrument/tenor differs from selected index")
        specs.append(_quote_spec(q.quote_id, q.tenor, "Future", terms.identifier,
                                future=FutureMarketQuoteSpec(q.overnight, q.expiry_year,
                                                            q.expiry_month, q.exchange_code)))
        values[q.quote_id] = q.price
    return "Future", dict(future=terms, projection_curve=recipe.curve_id), specs, values


def _average_segment(recipe, segment, inventory):
    terms = segment.convention
    canonical, _ = _registered_index(recipe, inventory, terms.index_name)
    if not canonical.overnight:
        raise ValueError("Average OIS requires a named overnight index")
    if canonical.name in recipe.index_overrides:
        raise UnsupportedInputError("Average OIS native geometry does not apply index overrides")
    terms = replace(terms, index_name=canonical.name)
    _days(terms.spot_lag, "Average OIS spot lag")
    _days(terms.rate_cutoff, "Average OIS rate cutoff")
    if any(_period(value).length() <= 0 for value in (terms.fixed_tenor, terms.on_tenor)):
        raise ValueError("Average OIS fixed/overnight coupon tenors must be positive")
    specs, values, pairs = [], {}, []
    for q in segment.quotes:
        pairs.append(AverageOisCompositeSpec(q.rate_quote_id, q.spread_quote_id, q.tenor))
        for key, value in ((q.rate_quote_id, q.rate), (q.spread_quote_id, q.spread)):
            specs.append(_quote_spec(key, q.tenor, "Average OIS", terms.identifier))
            values[key] = value
    return "Average OIS", dict(average_ois=terms, average_ois_quotes=tuple(pairs),
                                segment_tag="AverageOIS", projection_curve=recipe.curve_id), specs, values


def _compile_recipe(recipe, conventions: IndexConventionRegistry):
    declared = recipe.index_overrides
    registry = conventions.merge(IndexConventionRegistry(declared))
    currency_definitions = {key: spec for key, spec in registry.definitions.items()
                            if key.startswith(recipe.currency + "-")}
    working = (replace(recipe, index_overrides=currency_definitions)
               if currency_definitions != declared else recipe)
    quote_specs, segments, values, indices = [], [], {}, {}
    for segment in recipe.segments:
        if isinstance(segment, FuturesSegment):
            kind, fields, specs, quotes = _future_segment(working, segment, indices)
        elif isinstance(segment, AverageOisSegment):
            kind, fields, specs, quotes = _average_segment(working, segment, indices)
        else:
            kind, fields, specs, quotes = _ordinary_segment(working, segment, indices)
        policy = segment.pillar_policy
        segments.append(CurveHelperSegmentSpec(
            segment_type=kind, convention_id=segment.convention.identifier,
            quote_ids=tuple(item.quote_id for item in specs),
            pillar_choice=policy.pillar_choice, duplicate_pillar_policy=policy.duplicate_pillar_policy,
            priority=policy.priority, min_distance=policy.min_distance, **fields,
        ))
        quote_specs.extend(specs)
        values.update(quotes)
    if set(declared) - set(indices):
        raise ValueError("yield recipe contains an unused index override")
    used = {key: spec for key, spec in currency_definitions.items() if key in indices}
    effective = replace(recipe, index_overrides=used) if used != declared else recipe
    return SelectedCurveSpec(
        curve_id=recipe.curve_id, currency=recipe.currency, interpolation_variable="Discount",
        interpolation_method="LogLinear", day_counter=recipe.day_count,
        extrapolate=recipe.extrapolate, extrapolation_method="ContinuousForward",
        quote_specs=tuple(quote_specs), index_overrides=effective.index_overrides,
        helper_segments=tuple(segments), discount_curve_id=recipe.discount_curve_id or recipe.curve_id,
        at_par_coupons=recipe.use_at_par_coupons,
    ), values, indices, effective


def _selected_fixings(asof, fixings, indices):
    if fixings is None:
        return {}
    if not isinstance(fixings, Mapping):
        raise TypeError("calibration fixings must map named index and calendar date to decimal rate")
    selected = {}
    for key, value in fixings.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("calibration fixing key must be an index name and calendar date")
        index, day = key
        name = _text(index, "calibration fixing index", upper=True)
        if type(day) is not date or day > asof:
            raise ValueError("calibration fixings require dates no later than asof")
        _finite(value, "calibration fixing")
        # As-of quotes are forecast by the shared source helper policy.
        # Other indices belong to a different recipe, not this receipt.
        if name not in indices or day == asof:
            continue
        if not indices[name].isValidFixingDate(ql.Date.from_date(day)):
            raise ValueError(f"calibration fixing date {day} is invalid for {name}")
        identity = (name, day)
        if identity in selected and selected[identity] != value:
            raise ValueError("conflicting calibration fixing observations")
        selected[identity] = float(value)
    return dict(sorted(selected.items()))


@contextmanager
def _calibration_history(indices, fixings):
    """Scope selected QuantLib history; never consume ambient global fixings."""
    histories = {}
    for name, index in indices.items():
        if index.name() in histories:
            raise ValueError("multiple selected index IDs share the same QuantLib fixing series")
        rows = {ql.Date.from_date(day): value for (idx, day), value in fixings.items() if idx == name}
        histories[index.name()] = (index, rows)
    settings = ql.Settings.instance()
    previous_today_policy = settings.enforcesTodaysHistoricFixings
    try:
        # The caller's process-global policy cannot turn the source's
        # forecast-asof convention into a missing-history failure.
        settings.enforcesTodaysHistoricFixings = False
        with ExitStack() as stack:
            for index, rows in histories.values():
                stack.enter_context(_exact_history(index, rows))
            yield
    finally:
        settings.enforcesTodaysHistoricFixings = previous_today_policy


def _dependencies(asof, recipe, dependency_curves):
    dependencies = dict(dependency_curves or {})
    if set(dependencies) != set(recipe.dependencies):
        raise ValueError("yield calibration requires exactly the selected discount dependency curves")
    curves, receipts = {}, []
    for identifier, curve in dependencies.items():
        if (not isinstance(curve, DatedCurve) or curve.curve_id != identifier
                or curve.currency != recipe.currency):
            raise ValueError("yield discount dependency identity/currency differs from recipe")
        receipt = curve.resolve(asof).source_identity
        receipts.append((identifier, receipt))
        curves[identifier] = _ql_curve(curve)
    return curves, tuple(sorted(receipts))


def build_yield_curve(
    asof: date, recipe: YieldCurveRecipe, *,
    dependency_curves: Mapping[str, DatedCurve] | None = None,
    fixings: Mapping[tuple[str, date], float] | None = None,
    capture_cashflows: bool = True,
    index_conventions: IndexConventionRegistry = IndexConventionRegistry(),
) -> tuple[DatedCurve, YieldCurveCalibration]:
    """Calibrate native segments and return immutable priced evidence.

    Reuses resolved ORE helper kernels without parsing or creating source
    files. Dated dependency inputs are lossless fixed log-linear curves.
    Only explicit prior fixing observations are installed; today's fixing is
    forecast as in the shared source helper policy. The legacy NativeCurveRecipe
    path and its adjoint geometry remain independent and unchanged.
    """
    if type(asof) is not date or not isinstance(recipe, YieldCurveRecipe):
        raise TypeError("calendar asof and typed YieldCurveRecipe required")
    if type(capture_cashflows) is not bool:
        raise ValueError("capture_cashflows must be boolean")
    dependencies, receipts = _dependencies(asof, recipe, dependency_curves)
    if not isinstance(index_conventions, IndexConventionRegistry):
        raise TypeError("typed index convention registry required")
    spec, quote_values, indices, recipe = _compile_recipe(recipe, index_conventions)
    selected = _selected_fixings(asof, fixings, indices)
    spec = replace(spec, calibration_fixings=selected)
    with (source_curve_ql_state(asof, at_par_coupons=recipe.use_at_par_coupons),
          _calibration_history(indices, selected)):
        if capture_cashflows:
            result = build_helper_curve_with_cashflows(
                asof, spec, quote_values, dependency_curves=dependencies)
            curve, pillars, cashflows = result.curve, result.pillars, result.cashflows
        else:
            curve, pillars = build_helper_curve_with_evidence(
                asof, spec, quote_values, dependency_curves=dependencies)
            cashflows = ()
        nodes = tuple((day.to_date(), float(curve.discount(day))) for day in curve.dates())
    fixing_receipt = tuple((name, day, value) for (name, day), value in selected.items())
    identity = sha256(repr((asof, recipe, receipts, fixing_receipt)).encode()).hexdigest()
    dated = DatedCurve(curve_id=recipe.curve_id, currency=recipe.currency, knots=nodes,
                       day_count=recipe.day_count, extrapolate=recipe.extrapolate,
                       provenance=f"native-yield:{identity}")
    active = {p.quote_key for p in pillars}
    active.update(key for p in pillars for key, _ in p.source_quote_components)
    active.update(p.target_quote_id for p in pillars if p.target_quote_id is not None)
    unused = tuple(key for key, _ in recipe.quote_units if key not in active)
    evidence = YieldCurveCalibration(
        recipe.curve_id, dated.resolve(asof).source_identity, tuple(pillars), receipts,
        tuple(cashflows), recipe.quote_units, identity, asof, recipe, fixing_receipt, unused,
    )
    return dated, evidence


__all__ = ["YieldCurveCalibration", "build_yield_curve"]
