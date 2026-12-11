"""Cross-currency and discount-ratio recipes for CurveBuilding."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping

import QuantLib as ql

from ingot.market_builders.curve_nodes import freeze_aligned_loglinear_discount_ratio
from ingot.market_builders.resettable_cross_currency import (
    ResettableBasisQuote,
    bootstrap_resettable_cross_currency_basis_curve,
)
from ingot.market_builders.resettable_cross_currency_cashflows import resettable_cross_currency_basis_cashflows

from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    CurveBuildingRawCashflowGroup,
    CurveBuildingRawPillar,
    _bootstrap,
    _period,
)
from ingot.adapters.market_inputs.curvebuilding_raw_cross_currency_builders import (
    basis_cashflow_factory as _basis_cashflow_factory,
    calendar as _calendar,
    fx_forward_helpers as _fx_forward_factory,
    fx_pair as _fx_pair,
    ibor_index as _ibor_index,
    roll as _roll,
)
from ingot.adapters.market_inputs.curvebuilding_raw_cross_currency_roles import (
    convention_fields,
    curve_currencies,
    cross_currency_segments,
    fx_convention_for_pair,
    index_projection,
)
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup


def _load_fixings(
    raw: bytes,
    indexes: Mapping[str, ql.IborIndex],
    asof: date,
) -> int:
    """Load the source ORE fixing history into this isolated QL process."""
    seen: set[tuple[str, date]] = set()
    loaded = 0
    try:
        lines = raw.decode("utf-8").splitlines()
        for line in lines:
            fields = line.split()
            if len(fields) != 3 or fields[1] not in indexes:
                continue
            fixing_date = date.fromisoformat(fields[0])
            value = float(fields[2])
            marker = (fields[1], fixing_date)
            if (marker in seen or fixing_date > asof or not isfinite(value)):
                raise CurveBuildingRawError(
                    f"invalid, duplicate, or future raw fixing {fields[1]} {fields[0]}"
                )
            seen.add(marker)
            indexes[fields[1]].addFixing(ql.Date.from_date(fixing_date), value, True)
            loaded += 1
    except (UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, CurveBuildingRawError):
            raise
        raise CurveBuildingRawError("raw fixingDataFile contains an invalid relevant fixing") from exc
    if loaded == 0:
        raise CurveBuildingRawError("raw fixingDataFile has no history for selected basis indices")
    return loaded


def _cross_currency_curves(
    quote_values: Mapping[str, float],
    curve_config_raw: bytes,
    shared_curve_config: Path,
    conventions: Path,
    market_data: Path,
    asof: date,
    domestic: Mapping[str, ql.YieldTermStructure],
    fixings_raw: bytes,
    conventions_raw: bytes,
) -> tuple[dict[str, ql.YieldTermStructure], tuple[CurveBuildingRawPillar, ...],
           tuple[CurveBuildingRawCashflowGroup, ...],
           tuple[RateHelperCashflowGroup, ...]]:
    usd = build_exposure_usd_closure(ExposureUsdSources(shared_curve_config, conventions, market_data, asof))
    eur = build_exposure_eur_closure(ExposureEurSources(shared_curve_config, conventions, market_data, asof))
    if usd.asof != asof or eur.asof != asof:
        raise CurveBuildingRawError("verified USD/EUR prerequisite asof does not match CurveBuilding source")
    segments = cross_currency_segments(curve_config_raw)
    fx_segments = tuple(segment for segment in segments if segment.segment_type == "FX Forward")
    basis_segments = tuple(segment for segment in segments
                            if segment.segment_type == "Cross Currency Basis Swap")
    if len(fx_segments) != 1 or len(basis_segments) != 2:
        raise CurveBuildingRawError("raw source cross-currency segment set is unsupported")
    eur_fx_segment = fx_segments[0]
    basis_data = tuple((segment, convention_fields(conventions_raw, segment.convention_id))
                       for segment in basis_segments)
    resettable_matches = tuple((segment, fields) for segment, fields in basis_data
                               if fields.get("IsResettable", "N").upper() == "Y")
    ordinary_matches = tuple((segment, fields) for segment, fields in basis_data
                             if fields.get("IsResettable", "N").upper() != "Y")
    if len(resettable_matches) != 1 or len(ordinary_matches) != 1:
        raise CurveBuildingRawError("raw basis resettable and ordinary roles are ambiguous")
    eur_basis_segment, basis_convention = resettable_matches[0]
    gbp_basis_segment, gbp_basis_convention = ordinary_matches[0]
    configured_curves = curve_currencies(
        curve_config_raw, shared_curve_config.read_bytes())
    curves_by_id: dict[str, ql.YieldTermStructure] = {
        "EUR1D": eur.eur1d, "EUR3M": eur.eur3m,
        "USD1D": usd.usd1d, "USD3M": usd.usd3m,
        **domestic,
    }
    index_projections: dict[str, str] = {}
    for segment, fields in basis_data:
        for index_id in (fields.get("FlatIndex", ""), fields.get("SpreadIndex", "")):
            projection_id = index_projection(segment, index_id, configured_curves)
            previous = index_projections.setdefault(index_id, projection_id)
            if previous != projection_id:
                raise CurveBuildingRawError(
                    f"raw cross-currency index {index_id} has conflicting projections"
                )
    index_map = {}
    for index_id, projection_id in index_projections.items():
        try:
            index_map[index_id] = _ibor_index(index_id, curves_by_id[projection_id])
        except KeyError as exc:
            raise CurveBuildingRawError(
                f"raw index projection curve {projection_id} is unresolved"
            ) from exc
    _load_fixings(fixings_raw, index_map, asof)
    flat_id = basis_convention.get("FlatIndex", "")
    spread_id = basis_convention.get("SpreadIndex", "")
    gbp_flat_id = gbp_basis_convention.get("FlatIndex", "")
    gbp_spread_id = gbp_basis_convention.get("SpreadIndex", "")
    fx_fields = convention_fields(conventions_raw, eur_fx_segment.convention_id)
    eur_helpers, fx_cashflow_factory = _fx_forward_factory(
        eur_fx_segment, fx_fields, quote_values, configured_curves,
        curves_by_id, ql.Date(asof.day, asof.month, asof.year),
    )
    eur_basis_calendar = _calendar(tuple(basis_convention.get("SettlementCalendar", "").split(",")))
    eur_basis_keys = eur_basis_segment.quote_keys
    resolved_asof = ql.Date(asof.day, asof.month, asof.year)
    is_resettable = basis_convention.get("IsResettable", "N") == "Y"
    flat_resets = basis_convention.get("FlatIndexIsResettable", "N") == "Y"
    if is_resettable and not flat_resets:
        raise CurveBuildingRawError("resettable spread-leg orientation is not implemented")
    if flat_resets and not is_resettable:
        raise CurveBuildingRawError("FlatIndexIsResettable requires an active resettable basis convention")
    if is_resettable:
        eur_fx_curve, eur_fx_pillars, eur_fx_groups = _bootstrap(
            eur_fx_segment.curve_id, eur_helpers, asof=resolved_asof,
            day_counter=ql.Actual365Fixed(), extrapolate=True,
            cashflow_factory=fx_cashflow_factory)
        source_currency, target_currency = _fx_pair(eur_basis_segment.spot_rate_id)
        fx_convention = fx_convention_for_pair(
            conventions_raw, source_currency, target_currency)
        fx_source = fx_convention.get("SourceCurrency", "").upper()
        fx_target = fx_convention.get("TargetCurrency", "").upper()
        spot_days = int(fx_convention.get("SpotDays", "-1"))
        spot_calendar = _calendar(tuple(fx_convention.get("AdvanceCalendar", "").split(",")))
        spot_roll = _roll(fx_convention.get("Convention", "F") or "F")
        if (source_currency != fx_source or target_currency != fx_target
                or spot_days != 0
                or spot_calendar.advance(spot_calendar.adjust(resolved_asof), spot_days,
                                         ql.Days, spot_roll) != resolved_asof):
            raise CurveBuildingRawError("resettable FX orientation or spot conversion convention is unsupported")
        fx_key = eur_basis_segment.spot_rate_id
        settlement_days = int(basis_convention.get("SettlementDays", "-1"))
        if settlement_days < 0:
            raise CurveBuildingRawError("resettable basis settlement days are invalid")
        reset_reference = eur_basis_calendar.advance(resolved_asof, settlement_days, ql.Days)
        eur_in_usd, resettable_pillars = bootstrap_resettable_cross_currency_basis_curve(
            asof=resolved_asof,
            base_dates=tuple(eur_fx_curve.dates()),
            base_discounts=tuple(eur_fx_curve.discounts()),
            quotes=tuple(ResettableBasisQuote(
                key, key.rsplit("/", 1)[1], quote_values[key]) for key in eur_basis_keys),
            source_currency=source_currency,
            target_currency=target_currency,
            fx_source_currency=fx_source,
            fx_target_currency=fx_target,
            spot_conversion=quote_values[fx_key],
            reset_reference_date=reset_reference,
            settlement_days=settlement_days,
            calendar=eur_basis_calendar,
            fx_calendar=eur_basis_calendar,
            roll=_roll(basis_convention.get("RollConvention", "")),
            coupon_tenor=index_map[spread_id].tenor(),
            reference_index=index_map[spread_id],
            reset_index=index_map[flat_id],
            fixed_source_discount=eur.eur1d,
            fixed_target_discount=usd.usd1d,
            calibrate_currency=source_currency,
            day_counter=ql.Actual365Fixed(),
        )
        resettable_quotes = tuple(ResettableBasisQuote(
            key, key.rsplit("/", 1)[1], quote_values[key]) for key in eur_basis_keys)
        resettable_cashflows = tuple(CurveBuildingRawCashflowGroup(
            "EUR-IN-USD", "XCCY Resettable Swap", target_currency,
            ((source_currency, quote_values[fx_key]), (target_currency, 1.0)),
            resettable_cross_currency_basis_cashflows(
                asof=resolved_asof,
                quote=quote,
                source_currency=source_currency,
                target_currency=target_currency,
                spot_conversion=quote_values[fx_key],
                reset_reference_date=reset_reference,
                settlement_days=settlement_days,
                calendar=eur_basis_calendar,
                fx_calendar=eur_basis_calendar,
                roll=_roll(basis_convention.get("RollConvention", "")),
                coupon_tenor=index_map[spread_id].tenor(),
                reference_index=index_map[spread_id],
                reset_index=index_map[flat_id],
                source_discount=eur_in_usd,
                target_discount=usd.usd1d,
                helper_pillar_date=ql.Date.from_date(pillar.maturity),
            ),
        ) for quote, pillar in zip(resettable_quotes, resettable_pillars))
        eur_pillars = eur_fx_pillars + tuple(CurveBuildingRawPillar(
            "EUR-IN-USD", item.key, item.quote, item.maturity,
            item.implied_quote, item.residual) for item in resettable_pillars)
    else:
        resettable_cashflows = ()
        for key in eur_basis_keys:
            quote = quote_values[key]
            helper = ql.MtMCrossCurrencyBasisSwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(quote)), _period(key.rsplit("/", 1)[1]),
                int(basis_convention.get("SettlementDays", "2")), eur_basis_calendar,
                _roll(basis_convention.get("RollConvention", "MF")), False,
                index_map[spread_id], index_map[flat_id],
                ql.YieldTermStructureHandle(curves_by_id[eur_basis_segment.discount_curve_id]),
                False, True, False,
            )
            eur_helpers.append((key, quote, helper))
        eur_in_usd, eur_pillars, eur_fx_groups = _bootstrap(
            eur_fx_segment.curve_id, eur_helpers, asof=resolved_asof,
            day_counter=ql.Actual365Fixed(), extrapolate=True,
            cashflow_factory=fx_cashflow_factory)

    gbp_helpers: list[tuple[str, float, ql.RateHelper]] = []
    gbp_calendar = _calendar(tuple(gbp_basis_convention.get("SettlementCalendar", "").split(",")))
    gbp_basis_keys = gbp_basis_segment.quote_keys
    gbp_flat_index = index_map[gbp_flat_id]
    gbp_spread_index = index_map[gbp_spread_id]
    for key in gbp_basis_keys:
        quote = quote_values[key]
        helper = ql.ConstNotionalCrossCurrencyBasisSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote)), _period(key.rsplit("/", 1)[1]),
            int(gbp_basis_convention.get("SettlementDays", "2")), gbp_calendar,
            _roll(gbp_basis_convention.get("RollConvention", "MF")), False,
            gbp_spread_index, gbp_flat_index,
            ql.YieldTermStructureHandle(curves_by_id[gbp_basis_segment.discount_curve_id]),
            False, True,
        )
        gbp_helpers.append((key, quote, helper))
    gbp_cashflow_factory = _basis_cashflow_factory(
        gbp_basis_segment, gbp_basis_convention, conventions_raw,
        quote_values, configured_curves, curves_by_id, resolved_asof,
    )
    gbp_in_usd, gbp_pillars, gbp_rate_groups = _bootstrap(
        "GBP-IN-USD", gbp_helpers, asof=resolved_asof,
        day_counter=ql.Actual365Fixed(), extrapolate=True,
        cashflow_factory=gbp_cashflow_factory)

    ratio_curve = freeze_aligned_loglinear_discount_ratio(
        eur.eur1d, gbp_in_usd, eur_in_usd,
    )
    return (
        {
            "EUR-IN-USD": eur_in_usd,
            "GBP-IN-USD": gbp_in_usd,
            "GBP-IN-EUR": ratio_curve,
        },
        eur_pillars + gbp_pillars,
        resettable_cashflows,
        eur_fx_groups + gbp_rate_groups,
    )
