"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from .conventions import _bday, _calendar, _date, _day_counter, _overnight_index, _period


def _make_helper_curve(request: RunRequest, curve_node: ET.Element,
                       quote_cfg: tuple[tuple[str, str, bool], ...],
                       quote_values: Mapping[str, float]) -> ql.YieldTermStructure:
    """Bootstrap the explicitly configured OIS and overnight deposit helpers."""
    curve_id = (curve_node.findtext("./CurveId") or "").strip()
    interpolation = (curve_node.findtext("./InterpolationMethod") or "LogLinear").strip()
    variable = (curve_node.findtext("./InterpolationVariable") or "Discount").strip()
    if interpolation.lower() != "loglinear" or variable.lower() != "discount":
        raise UnsupportedInputError(f"curve {curve_id} requires unsupported {variable}/{interpolation} interpolation")
    conventions = ET.parse(request.conventions_file).getroot()
    configured = {qid: (segment, segment.findtext("./Type"),
                        (segment.findtext("./Conventions") or "").strip())
                  for segment in curve_node.findall("./Segments/Simple")
                  for qid_node in segment.findall("./Quotes/Quote")
                  if (qid := (qid_node.text or "").strip())}
    helpers = []
    index_cache: dict[str, ql.OvernightIndex] = {}
    asof = _date(request.context.asof)
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    settings.evaluationDate = asof
    try:
        for quote_id, _tenor, _optional in quote_cfg:
            if quote_id not in quote_values:
                continue
            if quote_id not in configured:
                raise UnsupportedInputError(f"quote {quote_id!r} has no supported Simple segment")
            segment, segment_type, convention_id = configured[quote_id]
            if segment_type not in {"OIS", "Deposit"}:
                raise UnsupportedInputError(f"unsupported helper segment {segment_type!r} in {curve_id}")
            quote = ql.QuoteHandle(ql.SimpleQuote(float(quote_values[quote_id])))
            parts = quote_id.split("/")
            currency = parts[2].upper() if len(parts) > 2 else ""
            if segment_type == "Deposit":
                conv = next((n for n in conventions.findall("./Deposit")
                             if (n.findtext("./Id") or "").strip() == convention_id), None)
                if conv is None:
                    raise UnsupportedInputError(f"missing deposit convention {convention_id!r}")
                index_name = (conv.findtext("./Index") or "").strip()
                index = index_cache.setdefault(index_name, _overnight_index(index_name))
                tenor = parts[-1]
                fixing_days = int(re.match(r"(\d+)D$", parts[-2].upper()).group(1)) if len(parts) >= 6 and re.match(r"(\d+)D$", parts[-2].upper()) else 0
                helpers.append(ql.DepositRateHelper(quote, _period(tenor), fixing_days,
                    index.fixingCalendar(), index.businessDayConvention(), index.endOfMonth(), index.dayCounter()))
            else:
                conv = next((n for n in conventions.findall("./OIS")
                             if (n.findtext("./Id") or "").strip() == convention_id), None)
                if conv is None:
                    raise UnsupportedInputError(f"missing OIS convention {convention_id!r}")
                index_name = (conv.findtext("./Index") or "").strip()
                if index_name:
                    index = index_cache.setdefault(index_name, _overnight_index(index_name))
                else:
                    # Older market identifiers omit the index; currency-to-index mapping
                    # is deliberately limited to the standard overnight families.
                    index = _overnight_index({"EUR": "EUR-EONIA", "GBP": "GBP-SONIA", "USD": "USD-SOFR"}.get(currency, ""))
                spot_lag_text = conv.findtext("./SpotLag")
                spot_lag = int(spot_lag_text) if spot_lag_text else (2 if currency == "EUR" else 0)
                payment_lag_text = conv.findtext("./PaymentLag")
                payment_lag = int(payment_lag_text) if payment_lag_text else 0
                frequency_name = (conv.findtext("./FixedFrequency") or "Annual").strip().lower()
                frequency = {"annual": ql.Annual, "semiannual": ql.Semiannual,
                             "quarterly": ql.Quarterly, "monthly": ql.Monthly}.get(frequency_name)
                if frequency is None:
                    raise UnsupportedInputError(f"unsupported OIS payment frequency {frequency_name!r}")
                payment_conv = _bday((conv.findtext("./FixedPaymentConvention") or "Following").strip())
                fixed_conv = _bday((conv.findtext("./FixedConvention") or "ModifiedFollowing").strip())
                fixed_dc = _day_counter((conv.findtext("./FixedDayCounter") or "A360").strip())
                fixed_calendar = index.fixingCalendar()
                rule_name = (conv.findtext("./Rule") or "Backward").strip().lower()
                rule = {"backward": ql.DateGeneration.Backward,
                        "forward": ql.DateGeneration.Forward}.get(rule_name)
                if rule is None:
                    raise UnsupportedInputError(f"unsupported OIS schedule rule {rule_name!r}")
                eom_text = (conv.findtext("./EOM") or "false").strip().lower()
                eom = eom_text in {"true", "1", "yes"}
                helpers.append(ql.OISRateHelper(spot_lag, _period(parts[-1]), quote, index,
                    paymentLag=payment_lag, paymentConvention=payment_conv,
                    paymentFrequency=frequency, paymentCalendar=index.fixingCalendar(),
                    endOfMonth=eom, fixedCalendar=fixed_calendar,
                    convention=fixed_conv, fixedDayCount=fixed_dc, rule=rule))
        if not helpers:
            raise UnsupportedInputError(f"curve {curve_id} has no available supported bootstrap quotes")
        dc = _day_counter((curve_node.findtext("./YieldCurveDayCounter") or "A365F").strip())
        curve = ql.PiecewiseLogLinearDiscount(asof, helpers, dc)
        curve.enableExtrapolation()
        # Force lazy bootstrap here so errors surface at the curve-build boundary.
        curve.discount(curve.maxDate())
        return curve
    finally:
        settings.evaluationDate = old_date


def _make_curve(request: RunRequest, curve_id: str, quote_lines: dict[str, tuple[tuple[str, str, bool], ...]], quote_values: Mapping[str, float]) -> ql.YieldTermStructure:
    config = ET.parse(request.curve_config_file).getroot()
    curve_node = config.find(f"./YieldCurves/YieldCurve[CurveId='{curve_id}']")
    if curve_node is None:
        raise ValueError(f"curve {curve_id!r} is not declared")
    dc_name = (curve_node.findtext("./YieldCurveDayCounter") or "A365F").strip()
    dc = _day_counter(dc_name)
    quote_cfg = quote_lines[curve_id]
    if any(not qid.upper().startswith("ZERO/") for qid, _, _ in quote_cfg):
        return _make_helper_curve(request, curve_node, quote_cfg, quote_values)
    interpolation = (curve_node.findtext("./InterpolationMethod") or "LogLinear").strip()
    variable = (curve_node.findtext("./InterpolationVariable") or "Discount").strip()
    if interpolation.lower() != "loglinear" or variable.lower() != "discount":
        raise UnsupportedInputError(f"curve {curve_id} requires unsupported {variable}/{interpolation} interpolation")

    conventions = ET.parse(request.conventions_file).getroot()
    conv_ids = {node.findtext("./Id").strip(): node for node in conventions.findall("./Zero") if node.findtext("./Id")}
    anchor = _date(request.context.asof)
    dates = [anchor]
    discounts = [1.0]
    for quote_id, tenor, _optional in quote_cfg:
        if quote_id not in quote_values:
            raise ValueError(f"missing raw quote {quote_id!r} required by curve {curve_id}")
        quote = quote_values[quote_id]
        parts = quote_id.split("/")
        conv_id = None
        # Convention ID generally derives from the rate currency (e.g. EUR-ZERO-CONVENTIONS-TENOR-BASED).
        ccy = parts[2].upper()
        conv_id = f"{ccy}-ZERO-CONVENTIONS-TENOR-BASED"
        conv = conv_ids.get(conv_id)
        if conv is None:
            conv = conv_ids.get(f"{ccy}-ZERO-CONVENTIONS")
        if conv is None:
            raise UnsupportedInputError(f"missing zero-rate convention for {ccy}")
        cal_name = (conv.findtext("./TenorCalendar") or "TARGET").strip()
        cal = _calendar(cal_name)
        spot_lag = int((conv.findtext("./SpotLag") or "0").strip())
        spot_cal = _calendar((conv.findtext("./SpotCalendar") or cal_name).strip())
        spot = spot_cal.advance(anchor, spot_lag, ql.Days, ql.Following)
        maturity = cal.advance(spot, _period(tenor), ql.Following)
        quote_dc = _day_counter((parts[4] or dc_name))
        year_fraction = quote_dc.yearFraction(anchor, maturity)
        comp_text = (conv.findtext("./Compounding") or "Continuous").strip().lower()
        if comp_text == "simple":
            df = 1.0 / (1.0 + quote * year_fraction)
        elif comp_text == "continuous":
            df = exp(-quote * year_fraction)
        elif comp_text in {"compounded", "compounding"}:
            freq = (conv.findtext("./CompoundingFrequency") or "Annual").strip().lower()
            frequency = {"annual": ql.Annual, "semiannual": ql.Semiannual,
                         "quarterly": ql.Quarterly, "monthly": ql.Monthly}.get(freq)
            if frequency is None:
                raise UnsupportedInputError(f"unsupported compounding frequency {freq!r}")
            df = (1.0 + quote / frequency) ** (-frequency * year_fraction)
        else:
            raise UnsupportedInputError(f"unsupported zero compounding convention {comp_text!r}")
        dates.append(maturity)
        discounts.append(df)
    # DiscountCurve is log-linear in discount factors and is the declared native
    # interpolation variable. Extrapolation is explicit because these raw test
    # quotes may end before the final swap cashflow date.
    curve = ql.DiscountCurve(dates, discounts, dc, ql.TARGET())
    curve.enableExtrapolation()
    return curve


def _curve_quote_ids(request: RunRequest, selected_curve_ids: set[str] | None = None) -> dict[str, tuple[tuple[str, str, bool], ...]]:
    root = ET.parse(request.curve_config_file).getroot()
    mapping = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("./CurveId") or "").strip()
        if selected_curve_ids is not None and curve_id not in selected_curve_ids:
            continue
        if not curve_id:
            raise ValueError("yield curve is missing CurveId")
        if curve_id in mapping:
            raise ValueError(f"duplicate curve identifier {curve_id!r}")
        qids = []
        for quote in node.findall("./Segments/Direct/Quotes/Quote") + node.findall("./Segments/Simple/Quotes/Quote"):
            qid = (quote.text or "").strip()
            if qid:
                qids.append((qid, qid.split("/")[-1], quote.attrib.get("optional", "false").lower() == "true"))
        if not qids:
            raise UnsupportedInputError(f"yield curve {curve_id} has no supported quote helpers")
        mapping[curve_id] = tuple(qids)
    if selected_curve_ids is not None:
        missing = selected_curve_ids - mapping.keys()
        if missing:
            raise UnsupportedInputError(f"selected yield curve definition(s) missing: {sorted(missing)}")
    return mapping
