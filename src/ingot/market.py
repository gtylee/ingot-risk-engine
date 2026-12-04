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
    raise UnsupportedInputError(f"unsupported calendar {name!r}; initial slice supports TARGET only")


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


def _read_curve_quotes(request: RunRequest) -> tuple[dict[str, tuple[float, ...]], dict[str, float]]:
    """Return zero-quote lines and name->yield-curve IDs from raw files."""
    config = ET.parse(request.curve_config_file).getroot()
    todays = ET.parse(request.market_config_file).getroot()
    quote_specs: dict[str, list[tuple[str, str]]] = {}
    curve_ccy: dict[str, str] = {}
    for curve in config.findall("./YieldCurves/YieldCurve"):
        curve_id = (curve.findtext("./CurveId") or "").strip()
        ccy = (curve.findtext("./Currency") or "").strip().upper()
        if not curve_id or not ccy:
            continue
        if curve_id in curve_ccy:
            raise ValueError(f"duplicate curve identifier {curve_id!r}")
        curve_ccy[curve_id] = ccy
        qids: list[tuple[str, str]] = []
        for quote in curve.findall("./Segments/Direct/Quotes/Quote"):
            if quote.text and quote.text.strip():
                qid = quote.text.strip()
                # Quote ID convention: ZERO/RATE/CCY/NAME/DAYCOUNT/TENOR
                parts = qid.split("/")
                if len(parts) != 6 or parts[0].upper() != "ZERO":
                    raise UnsupportedInputError(f"unsupported direct-curve quote identifier {qid!r}")
                qids.append((qid, parts[-1]))
        if not qids:
            raise UnsupportedInputError(f"yield curve {curve_id} has no supported direct zero quotes")
        quote_specs[curve_id] = qids

    index_curves: dict[str, str] = {}
    config_id = request.market_configuration
    for section_name in ("IndexForwardingCurves", "DiscountingCurves"):
        section = todays.find(f"./{section_name}[@id='{config_id}']")
        if section is None:
            continue
        for elem in list(section):
            key = elem.attrib.get("name") or elem.attrib.get("currency")
            value = (elem.text or "").strip()
            if key and value.startswith("Yield/"):
                bits = value.split("/")
                if len(bits) != 3:
                    raise UnsupportedInputError(f"unsupported yield-curve reference {value!r}")
                index_curves[key] = bits[-1]
    if not index_curves:
        raise ValueError(f"no yield curves found for market configuration {config_id!r}")

    quotes: dict[str, tuple[float, ...]] = {}
    raw: dict[str, float] = {}
    asof_text = request.context.asof.strftime("%Y%m%d")
    for line_no, line in enumerate(request.market_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"invalid market record on line {line_no}: expected date, quote id, value")
        quote_date, qid, raw_value = parts
        try:
            parsed_date = datetime.strptime(quote_date, "%Y%m%d").date()
        except ValueError as exc:
            raise ValueError(f"invalid market date on line {line_no}: {quote_date!r}") from exc
        if parsed_date.strftime("%Y%m%d") != quote_date:
            raise ValueError(f"invalid market date on line {line_no}: {quote_date!r}")
        if quote_date != asof_text:
            continue
        if qid in raw:
            raise ValueError(f"duplicate market quote {qid!r} for {quote_date}")
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"invalid market quote on line {line_no}: {line!r}") from exc
        if not (-float("inf") < value < float("inf")):
            raise ValueError(f"non-finite market quote on line {line_no}: {line!r}")
        raw[qid] = value

    curves: dict[str, tuple[float, ...]] = {}
    for curve_id, qids in quote_specs.items():
        entries = []
        for qid, tenor in qids:
            if qid not in raw:
                raise ValueError(f"missing raw quote {qid!r} required by curve {curve_id}")
            # The initial contract requires quote tenor-based zero rates in the
            # quote currency. Validate rather than silently interpreting alien IDs.
            entries.append((tenor, raw[qid]))
        curves[curve_id] = tuple(entries)  # (tenor, raw zero rate)

    return curves, index_curves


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
    for (quote_id, tenor), (_, quote) in zip(quote_cfg, curve_quotes[curve_id]):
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
        qids = []
        for quote in node.findall("./Segments/Direct/Quotes/Quote"):
            qid = (quote.text or "").strip()
            if qid:
                qids.append((qid, qid.split("/")[-1]))
        if curve_id:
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
    _, curve_names = _read_curve_quotes(request)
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
    curve_lines = _curve_quote_ids(request)
    parsed_curves: dict[str, tuple[tuple[str, float], ...]] = {}
    for curve, specs in curve_lines.items():
        entries = []
        for qid, tenor in specs:
            if qid not in raw:
                raise ValueError(f"missing raw quote {qid!r} required by curve {curve}")
            entries.append((tenor, raw[qid]))
        parsed_curves[curve] = tuple(entries)
    spots: dict[tuple[str, str], float] = {}
    required_spots = spot_refs.items() if any(isinstance(t, FXForward) for t in request.portfolio) else ()
    for pair, qid in required_spots:
        if qid not in raw:
            raise ValueError(f"missing raw FX spot {qid!r} for {pair[0]}{pair[1]}")
        value = raw[qid]
        if value <= 0:
            raise ValueError(f"FX spot {qid!r} must be positive")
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


def compile_cashflows(request: RunRequest) -> tuple[CompiledCashflow, ...]:
    """Compile a supported EUR vanilla swap from raw ORE input files only."""
    snapshot = load_market_snapshot(request)
    curve_cfg = _curve_quote_ids(request)
    curve_quotes, curve_names = _read_curve_quotes(request)
    # Eagerly build all referenced curves so missing raw quotes fail before
    # producing partial analytics. For this first slice, ORE's named daily curve
    # discounts; the named index curve forecasts floating coupons.
    built: dict[str, ql.YieldTermStructure] = {}
    for curve_id in set(curve_names.values()):
        if curve_id not in built:
            built[curve_id] = _make_curve(request, curve_id, curve_cfg, curve_quotes)

    asof = _date(request.context.asof)
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = asof
    todays = ET.parse(request.market_config_file).getroot()
    config = request.market_configuration
    discounts: dict[str, str] = {}
    disc_section = todays.find(f"./DiscountingCurves[@id='{config}']")
    if disc_section is not None:
        for el in disc_section.findall("./DiscountingCurve"):
            ccy = el.attrib.get("currency", "").upper()
            ref = (el.text or "").strip().split("/")[-1]
            if ccy and ref:
                discounts[ccy] = ref

    flows: list[CompiledCashflow | EvaluatedFXForward] = []
    for trade in request.portfolio:
        if isinstance(trade, FXForward):
            maturity = _date(trade.maturity)
            def fx_to_base(ccy: str) -> float:
                if ccy == request.context.base_currency:
                    return 1.0
                pair = (request.context.base_currency, ccy)
                reverse = (ccy, request.context.base_currency)
                if pair in snapshot.fx_spots:
                    return 1.0 / snapshot.fx_spots[pair]
                if reverse in snapshot.fx_spots:
                    return snapshot.fx_spots[reverse]
                raise UnsupportedInputError(f"no explicit FX spot from {ccy} to base {request.context.base_currency}")
            if trade.maturity <= request.context.asof:
                raise UnsupportedInputError(f"FX forward {trade.trade_id} must mature after the valuation date")
            factors: dict[str, float] = {}
            for ccy in (trade.bought_currency, trade.sold_currency):
                curve_id = snapshot.currency_discount_curves.get(ccy)
                if not curve_id or curve_id not in built:
                    raise UnsupportedInputError(f"no supported discount curve for FX currency {ccy}")
                factors[ccy] = built[curve_id].discount(maturity)
            # Native ORE reports FX forward NPVs in the bought currency and notional there.
            flows.append(EvaluatedFXForward(
                trade.trade_id, factors[trade.bought_currency], factors[trade.sold_currency],
                fx_to_base(trade.bought_currency), fx_to_base(trade.sold_currency),
                trade.bought_currency, trade.bought_currency, trade.bought_amount,
            ))
            continue
        for leg_no, leg in enumerate(trade.legs):
            periods, calendar = _schedules(leg)
            if leg.currency not in discounts:
                raise ValueError(f"no discounting curve for {leg.currency} in market config {config}")
            disc_id = discounts[leg.currency]
            if disc_id not in built:
                raise ValueError(f"missing raw discount curve {disc_id}")
            discount_curve = built[disc_id]
            forward_curve = None
            if leg.leg_type == "float":
                index = leg.index or ""
                fwd_id = curve_names.get(index)
                if fwd_id is None:
                    raise ValueError(f"no forwarding curve configured for index {index!r}")
                if fwd_id not in built:
                    raise ValueError(f"missing raw forward curve {fwd_id}")
                forward_curve = built[fwd_id]

            dc = _day_counter(leg.day_count)
            for cashflow_no, (start, end, pay) in enumerate(periods, start=1):
                ql_start, ql_end, ql_pay = _date(start), _date(end), _date(pay)
                accrual = dc.yearFraction(ql_start, ql_end)
                fixing_date = None
                fixing_value = None
                if leg.leg_type == "fixed":
                    assert leg.fixed_rate is not None
                    coupon = leg.fixed_rate
                else:
                    assert forward_curve is not None
                    fixing_date_q = calendar.advance(ql_start, -leg.fixing_days, ql.Days, ql.Preceding)
                    fixing_date = _pydate(fixing_date_q)
                    fixing_value = _fixing_lookup(request, leg.index or "", fixing_date)
                    if fixing_date < request.context.asof and fixing_value is None:
                        raise UnsupportedInputError(
                            f"missing historical fixing {leg.index} for {fixing_date.isoformat()}"
                        )
                    if fixing_value is None:
                        df_start = forward_curve.discount(ql_start)
                        df_end = forward_curve.discount(ql_end)
                        fixing_value = (df_start / df_end - 1.0) / accrual
                    coupon = fixing_value + leg.spread
                discount_factor = discount_curve.discount(ql_pay)
                flows.append(CompiledCashflow(
                    trade.trade_id, leg_no, cashflow_no, pay, start, end,
                    accrual, leg.notional, coupon, leg.payer, leg.currency,
                    discount_factor, fixing_date, fixing_value if leg.leg_type == "float" else None,
                ))
    settings.evaluationDate = old_evaluation_date
    return tuple(flows)
