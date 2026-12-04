"""QuantLib-backed raw market compilation for the initial EUR swap slice.

QuantLib is intentionally confined to this module.  XML/raw quotes are parsed
here, schedules and curves are constructed here, and the output is immutable
domain data; pricing and report code do not depend on QuantLib.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import exp
from types import MappingProxyType
from typing import Mapping
from pathlib import Path
import re
import xml.etree.ElementTree as ET

try:
    import QuantLib as ql
except ImportError as exc:  # fail clearly when optional runtime dep is missing
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          FXForward, RunRequest, Swap, SwapLeg)


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Immutable raw market/configuration snapshot selected for one valuation."""
    asof: date
    base_currency: str
    quote_values: Mapping[str, float]
    curve_quotes: Mapping[str, tuple[tuple[str, float], ...]]
    currency_discount_curves: Mapping[str, str]
    index_forward_curves: Mapping[str, str]
    fx_spots: Mapping[tuple[str, str], float]

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("snapshot asof must be a date")
        for field in ("quote_values", "curve_quotes", "currency_discount_curves",
                      "index_forward_curves", "fx_spots"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))


def _date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _period(text: str) -> ql.Period:
    match = re.fullmatch(r"\s*(\d+)\s*([DWMY])\s*", text.upper())
    if not match:
        raise UnsupportedInputError(f"unsupported tenor {text!r}")
    n, unit = int(match.group(1)), match.group(2)
    return ql.Period(n, {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[unit])


def _calendar(name: str) -> ql.Calendar:
    if name.upper() == "TARGET":
        return ql.TARGET()
    if name.upper() in {"UK", "UNITEDKINGDOM"}:
        return ql.UnitedKingdom()
    raise UnsupportedInputError(f"unsupported calendar {name!r}; supported calendars are TARGET and UK")


def _bday(name: str) -> int:
    table = {"F": ql.Following, "FOLLOWING": ql.Following,
             "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
             "P": ql.Preceding, "PRECEDING": ql.Preceding,
             "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    try:
        return table[name.upper()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported business-day convention {name!r}") from exc


def _day_counter(name: str) -> ql.DayCounter:
    normalized = name.strip().upper().replace(" ", "")
    if normalized in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    if normalized in {"A365", "A365F", "ACT/365", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    if normalized in {"30/360", "30U/360"}:
        return ql.Thirty360(ql.Thirty360.USA)
    raise UnsupportedInputError(f"unsupported day counter {name!r}")


def _fx_adjusted_value_date(request: RunRequest, trade: FXForward) -> date:
    """Apply the pair's declared FX spot-day calendar to its trade value date."""
    spot_days, calendar = _fx_spot_convention(request, (trade.bought_currency, trade.sold_currency))
    adjusted = calendar.advance(_date(trade.maturity), spot_days, ql.Days, ql.Following)
    return _pydate(adjusted)


def _fx_spot_convention(request: RunRequest, pair: tuple[str, str]) -> tuple[int, ql.Calendar]:
    conventions = ET.parse(request.conventions_file).getroot()
    for node in conventions.findall("./FX"):
        source = (node.findtext("./SourceCurrency") or "").strip().upper()
        target = (node.findtext("./TargetCurrency") or "").strip().upper()
        if {source, target} != set(pair):
            continue
        spot_days = int((node.findtext("./SpotDays") or "0").strip())
        names = [name.strip() for name in (node.findtext("./AdvanceCalendar") or "TARGET").split(",")]
        calendars = [_calendar(name) for name in names]
        calendar = calendars[0]
        for other in calendars[1:]:
            calendar = ql.JointCalendar(calendar, other, ql.JoinHolidays)
        return spot_days, calendar
    raise UnsupportedInputError(f"no explicit FX convention for {pair[0]}/{pair[1]}")


def _make_curve(request: RunRequest, curve_id: str, quote_lines: dict[str, tuple[tuple[str, float], ...]], curve_quotes: dict[str, tuple[float, ...]]) -> ql.YieldTermStructure:
    config = ET.parse(request.curve_config_file).getroot()
    curve_node = config.find(f"./YieldCurves/YieldCurve[CurveId='{curve_id}']")
    if curve_node is None:
        raise ValueError(f"curve {curve_id!r} is not declared")
    dc_name = (curve_node.findtext("./YieldCurveDayCounter") or "A365F").strip()
    dc = _day_counter(dc_name)
    quote_cfg = quote_lines[curve_id]
    if len(quote_cfg) != len(curve_quotes[curve_id]):
        raise ValueError(f"curve quote configuration mismatch for {curve_id}")
    interpolation = (curve_node.findtext("./InterpolationMethod") or "LogLinear").strip()
    variable = (curve_node.findtext("./InterpolationVariable") or "Discount").strip()
    if interpolation.lower() != "loglinear" or variable.lower() != "discount":
        raise UnsupportedInputError(f"curve {curve_id} requires unsupported {variable}/{interpolation} interpolation")

    conventions = ET.parse(request.conventions_file).getroot()
    conv_ids = {node.findtext("./Id").strip(): node for node in conventions.findall("./Zero") if node.findtext("./Id")}
    anchor = _date(request.context.asof)
    dates = [anchor]
    discounts = [1.0]
    for (quote_id, tenor), quote in zip(quote_cfg, curve_quotes[curve_id]):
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


def _curve_quote_ids(request: RunRequest) -> dict[str, tuple[tuple[str, str], ...]]:
    root = ET.parse(request.curve_config_file).getroot()
    mapping = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("./CurveId") or "").strip()
        if not curve_id:
            raise ValueError("yield curve is missing CurveId")
        if curve_id in mapping:
            raise ValueError(f"duplicate curve identifier {curve_id!r}")
        qids = []
        for quote in node.findall("./Segments/Direct/Quotes/Quote"):
            qid = (quote.text or "").strip()
            if qid:
                qids.append((qid, qid.split("/")[-1]))
        if not qids:
            raise UnsupportedInputError(f"yield curve {curve_id} has no supported direct zero quotes")
        mapping[curve_id] = tuple(qids)
    return mapping


def _selected_mappings(request: RunRequest) -> tuple[dict[str, str], dict[str, str], dict[tuple[str, str], str]]:
    root = ET.parse(request.market_config_file).getroot()
    config = request.market_configuration
    discounts: dict[str, str] = {}
    forwards: dict[str, str] = {}
    spots: dict[tuple[str, str], str] = {}
    for section, target in (("DiscountingCurves", discounts), ("IndexForwardingCurves", forwards)):
        node = root.find(f"./{section}[@id='{config}']")
        if node is None:
            continue
        for child in node:
            key = child.attrib.get("currency") if section == "DiscountingCurves" else child.attrib.get("name")
            ref = (child.text or "").strip()
            if not key or not ref.startswith("Yield/"):
                continue
            if key in target:
                raise ValueError(f"duplicate {section} mapping for {key!r} in {config!r}")
            parts = ref.split("/")
            if len(parts) != 3 or not parts[1] or not parts[2]:
                raise UnsupportedInputError(f"unsupported curve reference {ref!r}")
            target[key.upper() if section == "DiscountingCurves" else key] = parts[2]
    spot_node = root.find(f"./FxSpots[@id='{config}']")
    if spot_node is not None:
        for child in spot_node.findall("./FxSpot"):
            pair = (child.attrib.get("pair") or "").strip().upper()
            ref = (child.text or "").strip()
            if len(pair) != 6 or not pair.isalpha() or not ref:
                raise UnsupportedInputError(f"invalid FX spot mapping {ET.tostring(child, encoding='unicode')}")
            key = (pair[:3], pair[3:])
            if key in spots:
                raise ValueError(f"duplicate FX spot mapping {pair!r}")
            spots[key] = ref
    return discounts, forwards, spots


def load_market_snapshot(request: RunRequest) -> MarketSnapshot:
    """Load raw, selected market quotes and explicit curve/FX orientations."""
    discounts, forwards, spot_refs = _selected_mappings(request)
    curve_specs = _curve_quote_ids(request)
    raw: dict[str, float] = {}
    asof_text = request.context.asof.strftime("%Y%m%d")
    for line_no, line in enumerate(request.market_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"invalid market record on line {line_no}: expected date, quote id, value")
        qdate, qid, value_text = fields
        try:
            qdate_obj = datetime.strptime(qdate, "%Y%m%d").date()
        except ValueError as exc:
            raise ValueError(f"invalid market date on line {line_no}: {qdate!r}") from exc
        if qdate_obj.strftime("%Y%m%d") != qdate:
            raise ValueError(f"invalid market date on line {line_no}: {qdate!r}")
        if qdate != asof_text:
            continue
        if qid in raw:
            raise ValueError(f"duplicate market quote {qid!r} for {qdate}")
        try:
            value = float(value_text)
        except ValueError as exc:
            raise ValueError(f"invalid market quote on line {line_no}: {line!r}") from exc
        if not (-float("inf") < value < float("inf")):
            raise ValueError(f"non-finite market quote on line {line_no}: {line!r}")
        raw[qid] = value
    parsed_curves: dict[str, tuple[tuple[str, float], ...]] = {}
    for curve, specs in curve_specs.items():
        entries = []
        for qid, tenor in specs:
            parts = qid.split("/")
            if len(parts) != 6 or parts[0].upper() != "ZERO":
                raise UnsupportedInputError(f"unsupported direct-curve quote identifier {qid!r}")
            if qid not in raw:
                raise ValueError(f"missing raw quote {qid!r} required by curve {curve}")
            entries.append((tenor, raw[qid]))
        parsed_curves[curve] = tuple(entries)
    spots: dict[tuple[str, str], float] = {}
    required_spots = spot_refs.items() if any(isinstance(t, FXForward) for t in request.portfolio) else ()
    for pair, qid in required_spots:
        # ORE's FxSpot configuration refers to the internal FX/CCY1/CCY2
        # object, while raw market files carry the corresponding FX/RATE key.
        raw_id = qid if qid in raw else f"FX/RATE/{pair[0]}/{pair[1]}"
        if raw_id not in raw:
            raise ValueError(f"missing raw FX spot quote for {pair[0]}{pair[1]} ({raw_id})")
        value = raw[raw_id]
        if value <= 0:
            raise ValueError(f"FX spot {raw_id!r} must be positive")
        spots[pair] = value
    return MarketSnapshot(request.context.asof, request.context.base_currency, raw,
                          parsed_curves, discounts, forwards, spots)


def _fixing_lookup(request: RunRequest, index: str, fixing_date: date) -> float | None:
    if request.fixing_data_file is None or not request.fixing_data_file.exists():
        return None
    for line in request.fixing_data_file.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) >= 3 and fields[1] == index and fields[0] == fixing_date.strftime("%Y%m%d"):
            try:
                return float(fields[2])
            except ValueError as exc:
                raise ValueError(f"invalid fixing record {line!r}") from exc
    return None


def _schedules(leg: SwapLeg) -> tuple[list[tuple[date, date, date]], ql.Calendar]:
    calendar = _calendar(leg.calendar)
    schedule = ql.Schedule(_date(leg.start), _date(leg.end), _period(leg.tenor), calendar,
                           _bday(leg.convention), _bday(leg.term_convention),
                           ql.DateGeneration.Forward, False)
    dates = [_pydate(d) for d in schedule]
    periods = []
    payment_convention = _bday(leg.convention)
    for start, end in zip(dates, dates[1:]):
        pay = _pydate(calendar.adjust(_date(end), payment_convention))
        periods.append((start, end, pay))
    return periods, calendar


def compile_cashflow_specs(request: RunRequest) -> tuple[CashflowSpec, ...]:
    """Compile contractual swap schedules without reading or evaluating market quotes."""
    specs: list[CashflowSpec] = []
    for trade in request.portfolio:
        if not isinstance(trade, Swap):
            continue
        for leg_no, leg in enumerate(trade.legs):
            periods, calendar = _schedules(leg)
            dc = _day_counter(leg.day_count)
            for cashflow_no, (start, end, pay) in enumerate(periods, start=1):
                accrual = dc.yearFraction(_date(start), _date(end))
                fixing_date = None
                if leg.leg_type == "float":
                    fixing_date = _pydate(calendar.advance(_date(start), -leg.fixing_days,
                                                          ql.Days, ql.Preceding))
                specs.append(CashflowSpec(
                    trade.trade_id, leg_no, cashflow_no, pay, start, end,
                    accrual, leg.notional, leg.payer, leg.currency,
                    fixed_rate=leg.fixed_rate, index=leg.index,
                    spread=leg.spread, fixing_date=fixing_date,
                ))
    return tuple(specs)


def evaluate_cashflows(
    request: RunRequest,
    specs: tuple[CashflowSpec, ...],
) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    """Apply the selected immutable market state to contractual schedules."""
    snapshot = load_market_snapshot(request)
    curve_cfg = _curve_quote_ids(request)
    curve_quotes = {curve: tuple(value for _, value in entries)
                    for curve, entries in snapshot.curve_quotes.items()}
    curve_names = dict(snapshot.index_forward_curves)
    curve_names.update(snapshot.currency_discount_curves)
    built = {curve_id: _make_curve(request, curve_id, curve_cfg, curve_quotes)
             for curve_id in set(curve_names.values())}
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _date(request.context.asof)
    try:
        config = request.market_configuration
        discounts = snapshot.currency_discount_curves
        fx_spots_asof: dict[tuple[str, str], float] = {}
        for pair, market_spot in snapshot.fx_spots.items():
            spot_days, calendar = _fx_spot_convention(request, pair)
            spot_date = calendar.advance(_date(request.context.asof), spot_days, ql.Days, ql.Following)
            curve_from = discounts.get(pair[0])
            curve_to = discounts.get(pair[1])
            if not curve_from or not curve_to or curve_from not in built or curve_to not in built:
                raise UnsupportedInputError(f"FX spot {pair[0]}/{pair[1]} requires both currency discount curves")
            # ORE spot quotes are settlement-date quotes. Convert the quoted
            # CCY2-per-CCY1 rate to today's value using the two discount curves.
            fx_spots_asof[pair] = market_spot * built[curve_to].discount(spot_date) / built[curve_from].discount(spot_date)
        specs_by_trade_leg: dict[tuple[str, int], list[CashflowSpec]] = {}
        for spec in specs:
            specs_by_trade_leg.setdefault((spec.trade_id, spec.leg_no), []).append(spec)
        flows: list[CompiledCashflow | EvaluatedFXForward] = []
        for trade in request.portfolio:
            if isinstance(trade, FXForward):
                value_date = _fx_adjusted_value_date(request, trade)
                maturity = _date(value_date)
                if value_date <= request.context.asof:
                    raise UnsupportedInputError(f"FX forward {trade.trade_id} must mature after the valuation date")
                def fx_to_base(ccy: str) -> float:
                    if ccy == request.context.base_currency:
                        return 1.0
                    pair = (request.context.base_currency, ccy)
                    reverse = (ccy, request.context.base_currency)
                    if pair in fx_spots_asof:
                        return 1.0 / fx_spots_asof[pair]
                    if reverse in fx_spots_asof:
                        return fx_spots_asof[reverse]
                    raise UnsupportedInputError(f"no explicit FX spot from {ccy} to base {request.context.base_currency}")
                factors: dict[str, float] = {}
                for ccy in (trade.bought_currency, trade.sold_currency):
                    curve_id = discounts.get(ccy)
                    if not curve_id or curve_id not in built:
                        raise UnsupportedInputError(f"no supported discount curve for FX currency {ccy}")
                    factors[ccy] = built[curve_id].discount(maturity)
                notional_currency = min(trade.bought_currency, trade.sold_currency)
                notional = trade.bought_amount if trade.bought_currency == notional_currency else trade.sold_amount
                flows.append(EvaluatedFXForward(
                    trade.trade_id, factors[trade.bought_currency], factors[trade.sold_currency],
                    fx_to_base(trade.bought_currency), fx_to_base(trade.sold_currency),
                    trade.sold_currency, notional_currency, notional, value_date,
                ))
                continue
            for leg_no, leg in enumerate(trade.legs):
                if leg.currency not in discounts:
                    raise ValueError(f"no discounting curve for {leg.currency} in market config {config}")
                disc_id = discounts[leg.currency]
                if disc_id not in built:
                    raise ValueError(f"missing raw discount curve {disc_id}")
                discount_curve = built[disc_id]
                forward_curve = None
                if leg.leg_type == "float":
                    fwd_id = curve_names.get(leg.index or "")
                    if fwd_id is None or fwd_id not in built:
                        raise ValueError(f"no supported forwarding curve configured for index {leg.index!r}")
                    forward_curve = built[fwd_id]
                for spec in specs_by_trade_leg.get((trade.trade_id, leg_no), []):
                    coupon = spec.fixed_rate
                    fixing_value = None
                    if spec.index is not None:
                        fixing_date = spec.fixing_date
                        assert fixing_date is not None and forward_curve is not None
                        fixing_value = _fixing_lookup(request, spec.index, fixing_date)
                        if fixing_date < request.context.asof and fixing_value is None:
                            raise UnsupportedInputError(f"missing historical fixing {spec.index} for {fixing_date.isoformat()}")
                        if fixing_value is None:
                            df_start = forward_curve.discount(_date(spec.accrual_start))
                            df_end = forward_curve.discount(_date(spec.accrual_end))
                            fixing_value = (df_start / df_end - 1.0) / spec.accrual
                        coupon = fixing_value + spec.spread
                    assert coupon is not None
                    discount_factor = discount_curve.discount(_date(spec.pay_date))
                    flows.append(CompiledCashflow(
                        spec.trade_id, spec.leg_no, spec.cashflow_no, spec.pay_date,
                        spec.accrual_start, spec.accrual_end, spec.accrual, spec.notional,
                        coupon, spec.payer, spec.currency, discount_factor,
                        spec.fixing_date, fixing_value,
                    ))
        return tuple(flows)
    finally:
        settings.evaluationDate = old_evaluation_date


def compile_cashflows(request: RunRequest) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    """Compatibility facade: compile contractual schedules then evaluate markets."""
    return evaluate_cashflows(request, compile_cashflow_specs(request))
