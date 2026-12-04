"""Compile raw ORE market inputs into immutable deterministic valuation state.

QuantLib is intentionally confined to this module.  XML/raw quotes are parsed
here, schedules and curves are constructed here, and the output is immutable
domain data; pricing and report code do not depend on QuantLib. The supported
curve recipes are deliberately narrow: configured direct zero rates and
overnight deposit/OIS helpers. Contractual schedules are compiled separately
from market evaluation so the same dates can feed deterministic and pathwise
valuation.
"""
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
except ImportError as exc:  # fail clearly when optional runtime dep is missing
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter


def _date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _continuous_day_count_time(reference_date: date, value_date: date,
                               day_counter_name: str) -> float:
    """Convert a calendar date using the explicitly named supported curve clock."""
    if value_date < reference_date:
        raise ValueError("scenario curve mapping cannot precede as-of")
    calendar_days = (value_date - reference_date).days
    day_counter_name = canonical_day_counter(day_counter_name)
    if day_counter_name == "ACT/360":
        return calendar_days / 360.0
    if day_counter_name == "ACT/365F":
        return calendar_days / 365.0
    if day_counter_name == "30/360-US":
        d1, d2 = reference_date.day, value_date.day
        last_feb1 = reference_date.month == 2 and d1 == monthrange(reference_date.year, 2)[1]
        last_feb2 = value_date.month == 2 and d2 == monthrange(value_date.year, 2)[1]
        if d1 == 31 or last_feb1:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if last_feb1 and last_feb2:
            d2 = 30
        return (360 * (value_date.year - reference_date.year)
                + 30 * (value_date.month - reference_date.month) + d2 - d1) / 360.0
    raise UnsupportedInputError(
        f"scenario date mapping does not support source day counter {day_counter_name!r}"
    )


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


def _overnight_index(index_name: str) -> ql.OvernightIndex:
    key = index_name.strip().upper()
    factories = {
        "EUR-EONIA": lambda: ql.Eonia(),
        "EUR-ESTER": lambda: ql.Estr(),
        "EUR-ESTR": lambda: ql.Estr(),
        "GBP-SONIA": lambda: ql.Sonia(),
        "USD-SOFR": lambda: ql.Sofr(),
        "USD-FEDFUNDS": lambda: ql.FedFunds(),
    }
    try:
        return factories[key]()
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported overnight index {index_name!r}") from exc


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


def _curve_quote_ids(request: RunRequest) -> dict[str, tuple[tuple[str, str, bool], ...]]:
    root = ET.parse(request.curve_config_file).getroot()
    mapping = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("./CurveId") or "").strip()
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
    """Read only the selected configuration's raw quotes, mappings and fixings.

    The snapshot is the immutable boundary between source files and curve
    construction. Quotes for unrelated configurations are not silently mixed
    into the selected market.
    """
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
        for qid, tenor, optional in specs:
            parts = qid.split("/")
            supported = ((parts[0].upper() == "ZERO" and len(parts) == 6)
                         or (parts[0].upper() == "MM" and len(parts) in (5, 6))
                         or (parts[0].upper() == "IR_SWAP" and len(parts) in (6, 7)))
            if not supported:
                raise UnsupportedInputError(f"unsupported curve quote identifier {qid!r}")
            if qid not in raw:
                if optional:
                    continue
                raise ValueError(f"missing raw quote {qid!r} required by curve {curve}")
            entries.append((qid, raw[qid]))
        parsed_curves[curve] = tuple(entries)
    spots: dict[tuple[str, str], float] = {}
    required_pairs = set()
    for trade in request.portfolio:
        if isinstance(trade, FXForward):
            for currency in (trade.bought_currency, trade.sold_currency):
                if currency != request.context.base_currency:
                    required_pairs.add((request.context.base_currency, currency))
                    required_pairs.add((currency, request.context.base_currency))
    required_spots = ((pair, qid) for pair, qid in spot_refs.items()
                      if pair in required_pairs)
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



def _project_asof_fixing(index_name: str, asof: date,
                         forwarding_curve: ql.YieldTermStructure) -> float:
    """Project an as-of fixing from an explicitly supported index and curve."""
    handle = ql.YieldTermStructureHandle(forwarding_curve)
    key = index_name.upper()
    if key == "EUR-EURIBOR-3M":
        index = ql.Euribor3M(handle)
    elif key == "EUR-EURIBOR-6M":
        index = ql.Euribor6M(handle)
    elif key in {"USD-LIBOR-3M", "USD-LIBOR-6M"}:
        period = _period(key.rsplit("-", 1)[-1])
        index = ql.USDLibor(period, handle)
    elif key in {"GBP-LIBOR-3M", "GBP-LIBOR-6M"}:
        period = _period(key.rsplit("-", 1)[-1])
        index = ql.GBPLibor(period, handle)
    elif key in {"EUR-EONIA", "EUR-ESTER", "EUR-ESTR", "GBP-SONIA", "USD-SOFR", "USD-FEDFUNDS"}:
        index = _overnight_index(key)
    else:
        raise UnsupportedInputError(f"cannot imply as-of fixing for unsupported index {index_name!r}")
    fixing_date = _date(asof)
    value_date = index.valueDate(fixing_date)
    maturity_date = index.maturityDate(value_date)
    accrual = index.dayCounter().yearFraction(value_date, maturity_date)
    if accrual <= 0:
        raise UnsupportedInputError(f"invalid index accrual for implied fixing {index_name} on {asof}")
    return (forwarding_curve.discount(value_date) /
            forwarding_curve.discount(maturity_date) - 1.0) / accrual


def _read_fixings(request: RunRequest) -> dict[tuple[str, date], float]:
    if request.fixing_data_file is None or not request.fixing_data_file.exists():
        return {}
    result: dict[tuple[str, date], float] = {}
    for line_no, line in enumerate(request.fixing_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"invalid fixing record on line {line_no}")
        try:
            fixing_date = datetime.strptime(fields[0], "%Y%m%d").date()
            value = float(fields[2])
        except ValueError as exc:
            raise ValueError(f"invalid fixing record on line {line_no}: {line!r}") from exc
        key = (fields[1], fixing_date)
        if key in result:
            raise ValueError(f"duplicate fixing for {key[0]} on {key[1]}")
        if not (-float("inf") < value < float("inf")):
            raise ValueError(f"non-finite fixing on line {line_no}")
        result[key] = value
    return result


def _build_market_at_asof(request: RunRequest, snapshot: MarketSnapshot) -> BuiltMarket:
    """Build selected discount/forward curves and as-of FX spots.

    Supports configured direct zeros and simple overnight deposit/OIS helpers.
    Other instrument helper segments fail closed instead of being represented
    by an interpolated proxy.
    """
    if snapshot.asof != request.context.asof:
        raise ValueError("market snapshot asof does not match valuation context")
    if snapshot.base_currency != request.context.base_currency:
        raise ValueError("market snapshot base currency does not match valuation context")
    curve_cfg = _curve_quote_ids(request)
    curve_names = dict(snapshot.index_forward_curves)
    curve_names.update(snapshot.currency_discount_curves)
    curve_ids = set(curve_names.values())
    curves = {curve_id: _make_curve(request, curve_id, curve_cfg, snapshot.quote_values)
              for curve_id in curve_ids}
    discounts: dict[str, ql.YieldTermStructure] = {}
    forwards: dict[str, ql.YieldTermStructure] = {}
    curve_config_digest = sha256(request.curve_config_file.read_bytes()).hexdigest()
    conventions_digest = sha256(request.conventions_file.read_bytes()).hexdigest()
    source_digest = sha256(Path(__file__).read_bytes()).hexdigest()
    provenance: dict[str, dict[str, object]] = {}
    for currency, curve_id in snapshot.currency_discount_curves.items():
        if curve_id not in curves:
            raise UnsupportedInputError(f"missing raw discount curve {curve_id}")
        discounts[currency] = curves[curve_id]
        used_quote_ids = tuple(qid for qid, _, _ in curve_cfg.get(curve_id, ()) if qid in snapshot.quote_values)
        provenance[f"discount:{currency}"] = {
            "curve_id": curve_id, "quote_ids": used_quote_ids,
            "curve_config_sha256": curve_config_digest,
            "conventions_sha256": conventions_digest,
            "compiler_source_sha256": source_digest,
            "recipe": "direct-zero" if all(qid.upper().startswith("ZERO/") for qid in used_quote_ids) else "simple-overnight-deposit-ois",
        }
    for index, curve_id in snapshot.index_forward_curves.items():
        if curve_id not in curves:
            raise UnsupportedInputError(f"missing raw forwarding curve {curve_id}")
        forwards[index] = curves[curve_id]
        used_quote_ids = tuple(qid for qid, _, _ in curve_cfg.get(curve_id, ()) if qid in snapshot.quote_values)
        provenance[f"forward:{index}"] = {
            "curve_id": curve_id, "quote_ids": used_quote_ids,
            "curve_config_sha256": curve_config_digest,
            "conventions_sha256": conventions_digest,
            "compiler_source_sha256": source_digest,
            "recipe": "direct-zero" if all(qid.upper().startswith("ZERO/") for qid in used_quote_ids) else "simple-overnight-deposit-ois",
        }
    fx_asof: dict[tuple[str, str], float] = {}
    fixings = _read_fixings(request)
    requested_indexes = set()
    if request.imply_todays_fixings:
        for trade in request.portfolio:
            if isinstance(trade, CapFloorTrade):
                requested_indexes.add(trade.index)
            elif isinstance(trade, Swap):
                requested_indexes.update(leg.index for leg in trade.legs
                                         if leg.leg_type == "float" and leg.index)
        for index in requested_indexes:
            key = (index, request.context.asof)
            if key in fixings:
                continue
            curve = forwards.get(index)
            if curve is None:
                raise UnsupportedInputError(f"cannot imply as-of fixing for {index}: no forwarding curve")
            fixings[key] = _project_asof_fixing(index, request.context.asof, curve)
            curve_id = snapshot.index_forward_curves[index]
            used_quotes = tuple(qid for qid, _, _ in curve_cfg.get(curve_id, ())
                                if qid in snapshot.quote_values)
            provenance[f"fixing:{index}:{request.context.asof.isoformat()}"] = {
                "origin": "implied-from-forward-curve", "curve_id": curve_id,
                "quote_ids": used_quotes, "curve_config_sha256": curve_config_digest,
                "conventions_sha256": conventions_digest,
                "compiler_source_sha256": source_digest,
            }
    for pair, market_spot in snapshot.fx_spots.items():
        spot_days, calendar = _fx_spot_convention(request, pair)
        spot_date = calendar.advance(_date(request.context.asof), spot_days, ql.Days, ql.Following)
        if pair[0] not in discounts or pair[1] not in discounts:
            raise UnsupportedInputError(f"FX spot {pair[0]}/{pair[1]} requires both currency discount curves")
        # Raw ORE quotes are CCY2 per CCY1 for the pair's spot settlement date.
        fx_asof[pair] = market_spot * discounts[pair[1]].discount(spot_date) / discounts[pair[0]].discount(spot_date)
    return BuiltMarket(snapshot.asof, snapshot.base_currency, discounts, forwards,
                       fx_asof, fixings, provenance)


def build_market(request: RunRequest, snapshot: MarketSnapshot) -> BuiltMarket:
    """Build curves and as-of FX values while restoring QuantLib's global date.

    Raw FX spots are quoted for the pair's spot settlement date. The stored
    as-of spot rolls that value back with ``S_asof = S_spot * DF_quote / DF_base``.
    The ``finally`` block matters because QuantLib evaluation date is process
    global state shared by unrelated callers.
    """
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    settings.evaluationDate = _date(request.context.asof)
    try:
        return _build_market_at_asof(request, snapshot)
    finally:
        settings.evaluationDate = old_date


def build_continuous_curve_view(
    market: BuiltMarket,
    currency: str,
    index: str,
    dates: Sequence[date],
) -> ContinuousCurveView:
    """Expose an explicitly shared discount/projection curve on continuous time.

    The original QuantLib interpolation knots and their log-linear discount
    interpolation are retained in a pure continuous-time view. The event grid
    is only a set of observations; it never becomes a new set of curve knots.
    The returned view holds no QuantLib handle and does not change the global date.
    """
    currency = currency.upper()
    if currency not in market.discount_curves or index not in market.forwarding_curves:
        raise UnsupportedInputError(f"missing discount or forwarding curve for {currency}/{index}")
    discount_provenance = market.provenance.get(f"discount:{currency}")
    forward_provenance = market.provenance.get(f"forward:{index}")
    if not discount_provenance or not forward_provenance:
        raise UnsupportedInputError("continuous scenario curve requires explicit raw curve provenance")
    discount_id = discount_provenance.get("curve_id")
    forward_id = forward_provenance.get("curve_id")
    if not discount_id or discount_id != forward_id:
        raise UnsupportedInputError("single-curve scenario requires matching discount and forwarding CurveId values")
    curve = market.discount_curves[currency]
    if curve is not market.forwarding_curves[index]:
        raise UnsupportedInputError("discount and forwarding curves must be the same built market object")
    if curve.referenceDate() != _date(market.asof):
        raise ValueError("built curve reference date does not match market asof")
    recipes = {discount_provenance.get("recipe"), forward_provenance.get("recipe")}
    if not recipes.issubset({"direct-zero", "simple-overnight-deposit-ois"}):
        raise UnsupportedInputError("continuous scenario adapter supports only log-linear discount curves")
    dates = tuple(dates)
    if not dates or dates[0] != market.asof or any(b <= a for a, b in zip(dates, dates[1:])):
        raise ValueError("scenario curve dates must increase from the market as-of date")
    day_counter = curve.dayCounter()
    day_counter_name = canonical_day_counter(day_counter.name())
    asof = market.asof

    def time_from_date(value_date: date) -> float:
        if isinstance(value_date, datetime) or not isinstance(value_date, date):
            raise ValueError("scenario curve mapping requires calendar dates")
        result = _continuous_day_count_time(asof, value_date, day_counter_name)
        if not isfinite(result) or result < 0:
            raise ValueError("market curve day counter returned an invalid scenario time")
        return result

    times = tuple(time_from_date(value_date) for value_date in dates)
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("scenario dates must map to strictly increasing market curve times")
    horizon = float(curve.maxTime())
    if not isfinite(horizon) or horizon <= 0 or times[-1] > horizon + 1e-12:
        raise ValueError("scenario grid exceeds the explicit source-curve horizon")
    nodes = tuple(curve.nodes())
    node_times = tuple(float(t) for t in curve.times())
    if len(nodes) != len(node_times) or not nodes:
        raise ValueError("source curve must expose matching interpolation nodes and times")
    interpolation_knots = tuple((time, float(node[1]))
                                for time, node in zip(node_times, nodes))
    if (abs(interpolation_knots[0][0]) > 1e-14
            or abs(interpolation_knots[0][1] - 1.0) > 1e-12
            or interpolation_knots[-1][0] > horizon + 1e-12
            or any(not isfinite(t) or not isfinite(df) or df <= 0
                   for t, df in interpolation_knots)):
        raise ValueError("source curve interpolation nodes must be finite, positive, and start at P(0)=1")
    for node, (node_time, _discount) in zip(nodes, interpolation_knots):
        if abs(time_from_date(_pydate(node[0])) - node_time) > 1e-12:
            raise ValueError("source curve node date/time differs from its canonical day-counter mapping")
    if abs(interpolation_knots[-1][0] - horizon) > 1e-12:
        raise ValueError("source curve horizon must equal its final interpolation knot")
    node_times = tuple(time for time, _ in interpolation_knots)
    node_log_discounts = tuple(log(discount) for _, discount in interpolation_knots)

    def discount_time(time: float) -> float:
        time = float(time)
        if not isfinite(time) or time < 0 or time > horizon:
            raise ValueError("scenario discount request is outside the explicit source-curve horizon")
        upper = bisect_left(node_times, time)
        if upper < len(node_times) and node_times[upper] == time:
            return interpolation_knots[upper][1]
        if upper == 0 or upper >= len(node_times):
            raise ValueError("scenario discount request is outside the source interpolation nodes")
        lower = upper - 1
        weight = (time - node_times[lower]) / (node_times[upper] - node_times[lower])
        return exp(node_log_discounts[lower]
                   + weight * (node_log_discounts[upper] - node_log_discounts[lower]))

    provenance_payload = repr((discount_id, tuple(discount_provenance.items()),
                               tuple(forward_provenance.items()), day_counter.name(),
                               "LogLinearDiscount", horizon,
                               tuple((_pydate(node[0]), t, df)
                                     for node, (t, df) in zip(nodes, interpolation_knots))))
    curve_provenance = f"market:{discount_id}:{sha256(provenance_payload.encode()).hexdigest()}"
    return ContinuousCurveView(asof, day_counter.name(), "LogLinearDiscount",
                               horizon, curve_provenance, time_from_date, discount_time,
                               interpolation_knots)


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
    """Compile swap dates and contractual amounts without market evaluation.

    ``accrual`` is the paid coupon's day-count fraction. Floating-index accrual
    is kept separate where the contract has a distinct index convention. The
    resulting immutable specs can be evaluated against a deterministic market
    or reused by the supported pathwise swap pricer.
    """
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
                index_maturity_date = None
                if leg.leg_type == "float":
                    fixing_date = _pydate(calendar.advance(_date(start), -leg.fixing_days,
                                                          ql.Days, ql.Preceding))
                    if leg.index.upper() == "EUR-EURIBOR-6M":
                        index = ql.Euribor6M()
                        value_date = index.valueDate(_date(fixing_date))
                        index_maturity_date = _pydate(index.maturityDate(value_date))
                specs.append(CashflowSpec(
                    trade.trade_id, leg_no, cashflow_no, pay, start, end,
                    accrual, leg.notional, leg.payer, leg.currency,
                    fixed_rate=leg.fixed_rate, index=leg.index,
                    spread=leg.spread, fixing_date=fixing_date,
                    index_maturity_date=index_maturity_date,
                ))
    return tuple(specs)


def compile_capfloor_contracts(context: ValuationContext, trades: tuple[CapFloorTrade, ...]):
    """Compile contractual cap/floor optionlet dates without market quotes.

    Each row retains both index accrual (for the forward rate) and coupon
    accrual (for the paid amount); conflating those fractions changes the
    payoff when the conventions differ.
    """
    from ingot.capfloor import CapFloorContract, CapFloorOptionlet

    contracts = []
    supported_index = {"EUR-EURIBOR-6M": (ql.Euribor6M, ql.Actual360)}
    for trade in trades:
        try:
            index_factory, index_dc_factory = supported_index[trade.index.upper()]
        except KeyError as exc:
            raise UnsupportedInputError(f"unsupported cap/floor index {trade.index!r}") from exc
        calendar = _calendar(trade.calendar)
        schedule = ql.Schedule(_date(trade.start), _date(trade.end), _period(trade.index_period),
            calendar, _bday(trade.convention), _bday(trade.term_convention),
            ql.DateGeneration.Forward, False)
        dates = [_pydate(d) for d in schedule]
        index = index_factory()
        index_dc = index_dc_factory()
        coupon_dc = _day_counter(trade.coupon_day_count)
        rows = []
        for start, end in zip(dates, dates[1:]):
            fixing = _pydate(index.fixingDate(_date(start)))
            pay = _pydate(calendar.adjust(_date(end), _bday(trade.convention)))
            rows.append(CapFloorOptionlet(
                fixing, pay, start, end,
                index_dc.yearFraction(_date(start), _date(end)),
                coupon_dc.yearFraction(_date(start), _date(end)),
                trade.notional, trade.strike, trade.gearing, trade.spread,
            ))
        contracts.append(CapFloorContract(
            trade.trade_id, trade.currency, trade.index, trade.option_type,
            trade.position, tuple(rows), trade.index_day_count,
            trade.coupon_day_count, trade.index_period,
        ))
    return tuple(contracts)


def capfloor_calibration_specs(request: RunRequest):
    """Read explicit supported cap/floor surface settings from curve config."""
    from ingot.capfloor import CapFloorCalibrationSpec

    root = ET.parse(request.curve_config_file).getroot()
    supported = {trade.index.upper() for trade in request.portfolio if isinstance(trade, CapFloorTrade)}
    result = {}
    for node in root.findall("./CapFloorVolatilities/CapFloorVolatility"):
        index = (node.findtext("./IborIndex") or "").strip().upper()
        if index not in supported:
            continue
        curve_id = (node.findtext("./CurveId") or "").strip()
        if not curve_id:
            raise ValueError("cap/floor volatility configuration is missing CurveId")
        volatility_type = (node.findtext("./VolatilityType") or "Normal").strip()
        calendar = (node.findtext("./Calendar") or "").strip()
        bdc = (node.findtext("./BusinessDayConvention") or "").strip()
        dc = (node.findtext("./DayCounter") or "").strip()
        include_atm = (node.findtext("./IncludeAtm") or "false").strip().lower() in {"true", "y", "1"}
        period = index.rsplit("-", 1)[-1]
        interpolate_on = (node.findtext("./InterpolateOn") or "TermVolatilities").strip()
        time_interpolation = (node.findtext("./TimeInterpolation") or "LinearFlat").strip()
        strike_interpolation = (node.findtext("./StrikeInterpolation") or "LinearFlat").strip()
        if interpolate_on.lower() not in {"optionletvolatilities", "optionlet"}:
            raise UnsupportedInputError("cap/floor config must explicitly select OptionletVolatilities")
        if time_interpolation.lower() not in {"linear", "linearflat"} or strike_interpolation.lower() not in {"linear", "linearflat"}:
            raise UnsupportedInputError("only linear cap/floor optionlet time/strike interpolation is supported")
        if (node.findtext("./VolatilityType") or "Normal").strip().lower() != "normal":
            raise UnsupportedInputError("only normal cap/floor volatility is supported")
        result[index] = CapFloorCalibrationSpec(
            index, curve_id, period, calendar, bdc, dc,
            input_type="TermVolatilities", volatility_type=volatility_type,
            interpolate_on=interpolate_on, include_atm=include_atm,
            settlement_days=int((node.findtext("./SettlementDays") or "0").strip()),
            quote_currency=(node.findtext("./Currency") or index[:3]).strip(),
        )
    missing = supported - set(result)
    if missing:
        raise UnsupportedInputError(f"missing explicit cap/floor volatility settings for {', '.join(sorted(missing))}")
    return result


def evaluate_cashflows(
    request: RunRequest,
    specs: tuple[CashflowSpec, ...],
    built_market: BuiltMarket | None = None,
) -> tuple[CompiledCashflow | EvaluatedFXForward, ...]:
    """Evaluate schedules using explicit selected curves, fixings and FX spots.

    A floating coupon uses an observed fixing when available. Missing past
    fixings fail closed; otherwise the simple forward is
    ``(DF(start) / DF(end) - 1) / index_accrual`` and the spread is added only
    after the index rate is determined. Payment discounting uses the currency
    discount curve and contractual pay date.
    """
    snapshot = None if built_market is not None else load_market_snapshot(request)
    market = built_market if built_market is not None else build_market(request, snapshot)
    if market.asof != request.context.asof:
        raise ValueError("built market asof does not match valuation context")
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _date(request.context.asof)
    try:
        config = request.market_configuration
        discounts = (snapshot.currency_discount_curves if snapshot is not None else {
            key.split(":", 1)[1]: str(info["curve_id"])
            for key, info in market.provenance.items()
            if key.startswith("discount:") and "curve_id" in info
        })
        fx_spots_asof = market.fx_spots_asof
        specs_by_trade_leg: dict[tuple[str, int], list[CashflowSpec]] = {}
        for spec in specs:
            specs_by_trade_leg.setdefault((spec.trade_id, spec.leg_no), []).append(spec)
        flows: list[CompiledCashflow | EvaluatedFXForward] = []
        for trade in request.portfolio:
            if isinstance(trade, CapFloorTrade):
                continue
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
                    if not curve_id or ccy not in market.discount_curves:
                        raise UnsupportedInputError(f"no supported discount curve for FX currency {ccy}")
                    factors[ccy] = market.discount_curves[ccy].discount(maturity)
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
                if leg.currency not in market.discount_curves:
                    raise ValueError(f"missing raw discount curve {disc_id}")
                discount_curve = market.discount_curves[leg.currency]
                forward_curve = None
                if leg.leg_type == "float":
                    if leg.index not in market.forwarding_curves:
                        raise ValueError(f"no supported forwarding curve configured for index {leg.index!r}")
                    forward_curve = market.forwarding_curves[leg.index]
                for spec in specs_by_trade_leg.get((trade.trade_id, leg_no), []):
                    coupon = spec.fixed_rate
                    fixing_value = None
                    if spec.index is not None:
                        fixing_date = spec.fixing_date
                        assert fixing_date is not None and forward_curve is not None
                        fixing_value = market.fixings.get((spec.index, fixing_date))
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
