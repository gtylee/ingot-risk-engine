"""Capture native resettable cross-currency ledgers from selected raw curve roles."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_fx import _source_curve, _bool
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _convention, _curve_calendar, _one, _term_index,
)
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market.ql_conventions import _bday, _period
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import _read_quotes
from ingot.adapters.report_inputs.source_calibration_yield import match_built_curve
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflow, RateHelperCashflowGroup
from ingot.market_builders.resettable_cross_currency_cashflows import resettable_cross_currency_basis_cashflows
from ingot.market_builders.resettable_cross_currency import (
    ResettableBasisQuote, value_resettable_cross_currency_basis,
)


def resettable_calibration_evidence(
    *, reference: str, curve: ql.YieldTermStructure, asof: date,
    paths, available_curves, selected_spots, capture_cashflows: bool,
) -> tuple[tuple[HelperPillar, ...], tuple[RateHelperCashflowGroup, ...]]:
    """Use the existing resettable basis cashflow kernel after strict source checks.

    This only captures the currently calibrated flat-leg-reset, same-tenor,
    spot-relative/no-lag recipe, and does not generalize unsupported conventions.
    """
    family, currency, curve_id = reference.split("/")
    if family != "Yield" or available_curves.get(reference) is not curve:
        raise ValueError("resettable helper report must use the selected yield object")
    root = ET.parse(paths["curveConfigFile"]).getroot()
    matches = [n for n in root.findall("./YieldCurves/YieldCurve")
               if n.findtext("CurveId") == curve_id]
    if len(matches) != 1:
        raise ValueError("resettable calibration source curve is ambiguous")
    node = matches[0]
    if node.findtext("Currency") != currency:
        raise ValueError("resettable helper report currency differs from selected curve")
    segments = node.findall("./Segments/*")
    if [n.findtext("Type") for n in segments] != ["FX Forward", "Cross Currency Basis Swap"]:
        raise ValueError("resettable helper report requires FX-forward and basis source segments")
    fx_segment, basis = segments
    conventions = ET.parse(paths["conventionsFile"]).getroot()
    basis_convention = _convention(conventions, "CrossCurrencyBasis", _one(basis, "Conventions"))
    if not (_bool(basis_convention, "IsResettable") and
            _bool(basis_convention, "FlatIndexIsResettable")):
        raise ValueError("unsupported resettable helper convention")
    if any(_one(basis_convention, name, optional=True) not in (None, "0") for name in (
            "PaymentLag", "FlatPaymentLag", "IncludeSpread", "Lookback", "FixingDays",
            "RateCutoff", "IsAveraged", "FlatIncludeSpread", "FlatLookback",
            "FlatFixingDays", "FlatRateCutoff", "FlatIsAveraged", "EOM")):
        raise ValueError("unsupported resettable helper override")
    qasof = ql.Date.from_date(asof)
    declared = {}
    for segment in segments:
        for quote_node in segment.findall("./Quotes/Quote"):
            key = (quote_node.text or "").strip()
            optional = quote_node.get("optional", "false").strip().casefold()
            if not key or key in declared or optional not in {"true", "false"}:
                raise ValueError("invalid resettable source quote declaration")
            declared[key] = optional == "true"
    quotes = _read_quotes(paths["marketDataFile"], asof,
                          {key for key, optional in declared.items() if not optional},
                          {key for key, optional in declared.items() if optional})
    rows = []
    pillars = []
    with source_curve_ql_state(asof, at_par_coupons=True):
        fx_curve, fx_pillars, spot, fx = _source_curve(
            segment=fx_segment, conventions=conventions, currency=currency,
            asof=asof, day_counter=curve.dayCounter(), extrapolate=True,
            quote_values=quotes, available_curves=available_curves,
            selected_spots=selected_spots, cashflows=rows if capture_cashflows else None,
            curve_id=curve_id)
        match_built_curve(curve, fx_curve, fx_pillars)
        pillars.extend(fx_pillars)
        source_currency, target_currency = spot.pair[:3], spot.pair[3:]
        reference_name = _one(basis_convention, "SpreadIndex")
        reset_name = _one(basis_convention, "FlatIndex")
        if (reference_name.split("-")[0] != source_currency or
                reset_name.split("-")[0] != target_currency or currency != target_currency or
                _one(basis, "SpotRate") != spot.quote_id):
            raise ValueError("unsupported resettable source/target orientation")
        known = available_curves[f"Yield/{source_currency}/{_one(basis, 'DiscountCurve')}"]
        projections = {}
        for ccy, field in ((source_currency, "ProjectionCurveForeign"),
                           (target_currency, "ProjectionCurveDomestic")):
            projections[ccy] = available_curves[f"Yield/{ccy}/{_one(basis, field)}"]
        reference_index = _term_index(reference_name, ql.YieldTermStructureHandle(projections[source_currency]))
        reset_index = _term_index(reset_name, ql.YieldTermStructureHandle(projections[target_currency]))
        if reference_index.tenor() != reset_index.tenor():
            raise ValueError("resettable report requires equal coupon tenors")
        cal = _curve_calendar(_one(basis_convention, "SettlementCalendar"))
        fx_cal = _curve_calendar(_one(fx, "AdvanceCalendar"))
        if cal is None or fx_cal is None or cal.name() != fx_cal.name():
            raise ValueError("resettable report requires a shared settlement calendar")
        if int(_one(fx, "SpotDays")) != 0:
            raise ValueError("resettable helper report supports source zero-day spot settlement only")
        settlement_days = int(_one(basis_convention, "SettlementDays"))
        reset_reference = cal.advance(qasof, settlement_days, ql.Days)
        roll = _bday(_one(basis_convention, "RollConvention"))
        for quote_node in basis.findall("./Quotes/Quote"):
            key = (quote_node.text or "").strip()
            if key not in quotes:
                continue
            fields = key.split("/")
            if (len(fields) != 7 or fields[:2] != ["CC_BASIS_SWAP", "BASIS_SPREAD"]
                    or fields[2] != target_currency or fields[4] != source_currency
                    or _period(fields[3]) != reset_index.tenor()
                    or _period(fields[5]) != reference_index.tenor()):
                raise ValueError("resettable helper quote identity differs from source convention")
            maturity = reset_reference + _period(fields[-1])
            schedule = ql.Schedule(reset_reference, maturity, reference_index.tenor(),
                cal, roll, roll, ql.DateGeneration.Backward, False)
            pillardate = schedule[-1]
            value = value_resettable_cross_currency_basis(
                source_currency=source_currency, target_currency=target_currency,
                fx_source_currency=source_currency, fx_target_currency=target_currency,
                spot_conversion=spot.value, reset_reference_date=reset_reference,
                start_date=reset_reference, maturity_date=maturity,
                settlement_days=settlement_days, calendar=cal, fx_calendar=fx_cal,
                roll=roll, coupon_tenor=reference_index.tenor(),
                reference_index=reference_index, reset_index=reset_index,
                source_discount=known, target_discount=curve)
            implied, quote = value.fair_spread, quotes[key]
            if abs(implied - quote) > 1e-8:
                raise ValueError(f"selected resettable helper does not reprice: {key}")
            pillars.append(HelperPillar(key, quote, pillardate.to_date(), implied, implied - quote))
            if not capture_cashflows:
                continue
            helper = resettable_cross_currency_basis_cashflows(
                asof=qasof, quote=ResettableBasisQuote(key, fields[-1], quote),
                source_currency=source_currency, target_currency=target_currency,
                spot_conversion=spot.value, reset_reference_date=reset_reference,
                settlement_days=settlement_days, calendar=cal, fx_calendar=fx_cal,
                roll=roll, coupon_tenor=reference_index.tenor(),
                reference_index=reference_index, reset_index=reset_index,
                source_discount=known, target_discount=curve,
                helper_pillar_date=pillardate)
            flows = tuple(RateHelperCashflow(
                f.leg_no, f.cashflow_no, f.pay_date, f.currency, f.amount, f.discount_factor,
                ("Notional" if not f.is_coupon else
                 "InterestProjected" if f.fixing_date > asof else "Interest"),
                f.coupon, f.accrual, f.accrual_start_date, f.accrual_end_date,
                f.accrued_amount, f.fixing_date, f.fixing_value, f.notional)
                for f in helper.cashflows)
            rows.append(RateHelperCashflowGroup(curve_id, "XCCY Resettable Swap",
                target_currency, ((source_currency, spot.value), (target_currency, 1.0)),
                helper.quote_key, helper.pillar_date, flows))
    if {p.quote_key for p in pillars} != set(quotes):
        raise ValueError("resettable helper evidence does not cover raw selected quotes")
    if {p.maturity for p in pillars} != {d.to_date() for d in curve.dates()[1:]}:
        raise ValueError("resettable helper pillars differ from selected curve nodes")
    return tuple(pillars), tuple(rows)
