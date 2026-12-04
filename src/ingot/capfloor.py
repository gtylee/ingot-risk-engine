"""Explicit normal-volatility cap/floor stripping and analytic valuation.

The module has no filesystem access.  It consumes the selected quote snapshot
and calibrated market curves assembled by :mod:`ingot.market`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import erf, exp, isfinite, pi, sqrt
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.domain import ValuationContext


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _qldate(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("date values must be calendar dates")
    return ql.Date(value.day, value.month, value.year)


def _period(text: str) -> ql.Period:
    try:
        value = ql.Period(text.strip())
    except Exception as exc:
        raise UnsupportedInputError(f"unsupported cap/floor tenor {text!r}") from exc
    if value.length() <= 0:
        raise UnsupportedInputError(f"unsupported cap/floor tenor {text!r}")
    return value


def _calendar(name: str) -> ql.Calendar:
    key = name.strip().upper()
    if key == "TARGET":
        return ql.TARGET()
    if key in {"UK", "UNITEDKINGDOM"}:
        return ql.UnitedKingdom()
    raise UnsupportedInputError(f"unsupported cap/floor calendar {name!r}")


def _convention(name: str) -> int:
    values = {"F": ql.Following, "FOLLOWING": ql.Following,
              "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
              "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    try:
        return values[name.strip().upper()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported cap/floor business-day convention {name!r}") from exc


def _day_counter(name: str) -> ql.DayCounter:
    key = name.strip().upper().replace(" ", "")
    if key in {"A365F", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    if key in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    raise UnsupportedInputError(f"unsupported cap/floor day counter {name!r}")


@dataclass(frozen=True, slots=True)
class CapFloorCalibrationSpec:
    index: str
    curve_id: str
    rate_period: str
    calendar: str
    business_day_convention: str
    day_counter: str
    settlement_days: int = 0
    input_type: str = "TermVolatilities"
    volatility_type: str = "Normal"
    interpolate_on: str = "OptionletVolatilities"
    include_atm: bool = False
    quote_currency: str | None = None

    def __post_init__(self) -> None:
        for name in ("index", "curve_id", "rate_period", "calendar", "business_day_convention", "day_counter"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
            object.__setattr__(self, name, value.strip())
        if self.settlement_days < 0:
            raise ValueError("settlement_days must be non-negative")
        quote_ccy = (self.quote_currency or self.curve_id[:3]).strip().upper()
        if len(quote_ccy) != 3 or not quote_ccy.isalpha():
            raise ValueError("quote_currency must be a three-letter currency code")
        object.__setattr__(self, "quote_currency", quote_ccy)
        if self.input_type.strip().lower() not in {"termvolatilities", "term volatilities"}:
            raise UnsupportedInputError("only configured cap/floor term volatilities are supported")
        if self.volatility_type.strip().lower() != "normal":
            raise UnsupportedInputError("only normal cap/floor volatility is supported")
        if self.interpolate_on.strip().lower() not in {"optionletvolatilities", "optionlet"}:
            raise UnsupportedInputError("cap/floor volatilities must interpolate on optionlet volatilities")


@dataclass(frozen=True, slots=True)
class NormalOptionletSurface:
    index: str
    fixing_dates: tuple[date, ...]
    fixing_times: tuple[float, ...]
    strikes: tuple[tuple[float, ...], ...]
    volatilities: tuple[tuple[float, ...], ...]
    quote_ids: tuple[tuple[str, ...], ...]
    term_expiry_dates: tuple[date, ...]
    term_quote_ids: tuple[tuple[tuple[float, str], ...], ...]
    provenance: str
    _adapter: object

    def __post_init__(self) -> None:
        if not isinstance(self.index, str) or not self.index.strip():
            raise ValueError("surface index must be non-empty")
        object.__setattr__(self, "index", self.index.strip().upper())
        n = len(self.fixing_dates)
        if not n or not (len(self.fixing_times) == len(self.strikes) == len(self.volatilities) == len(self.quote_ids) == n):
            raise ValueError("optionlet surface rows must be non-empty and have matching lengths")
        if any(len(k) != len(v) or len(k) == 0 for k, v in zip(self.strikes, self.volatilities)):
            raise ValueError("each optionlet row must have matching non-empty strikes and vols")
        if any(tuple(sorted(k)) != k or len(set(k)) != len(k) for k in self.strikes):
            raise ValueError("optionlet strikes must be strictly increasing")
        if any(len(qids) != len(strikes) for qids, strikes in zip(self.quote_ids, self.strikes)):
            raise ValueError("optionlet quote provenance must match strike rows")
        if any(not isfinite(t) for t in self.fixing_times) or any(b <= a for a, b in zip(self.fixing_times, self.fixing_times[1:])):
            raise ValueError("optionlet fixing times must be finite and strictly increasing")
        if any(b <= a for a, b in zip(self.fixing_dates, self.fixing_dates[1:])):
            raise ValueError("optionlet fixing dates must be strictly increasing")
        if len(self.term_expiry_dates) != len(self.term_quote_ids):
            raise ValueError("term quote provenance must match expiry dates")
        if any(not isfinite(v) or v < 0 for row in self.volatilities for v in row):
            raise ValueError("optionlet vols must be finite and non-negative")

    def source_quote_ids(self, fixing_date: date, strike: float) -> tuple[str, ...]:
        """Select the nearest expiry/strike input nodes used for provenance."""
        if not self.term_expiry_dates:
            return ()
        expiry_ix = min(range(len(self.term_expiry_dates)),
                        key=lambda i: abs((self.term_expiry_dates[i] - fixing_date).days))
        row = self.term_quote_ids[expiry_ix]
        if not row:
            return ()
        for node_strike, quote_id in row:
            if abs(node_strike - strike) <= 1e-14:
                return (quote_id,)
        for (low_strike, low_id), (high_strike, high_id) in zip(row, row[1:]):
            if low_strike < strike < high_strike:
                return low_id, high_id
        nearest = min(row, key=lambda pair: abs(pair[0] - strike))
        return (nearest[1],)

    def volatility(self, fixing_date: date, strike: float) -> float:
        """Return stripped normal vol, rejecting any expiry/strike extrapolation."""
        if isinstance(fixing_date, datetime) or not isinstance(fixing_date, date):
            raise ValueError("fixing_date must be a calendar date")
        if not isfinite(strike):
            raise ValueError("strike must be finite")
        if fixing_date < self.fixing_dates[0] or fixing_date > self.fixing_dates[-1]:
            raise UnsupportedInputError(f"fixing date {fixing_date} is outside calibrated optionlet dates for {self.index}")
        hi = next((i for i, node in enumerate(self.fixing_dates) if node >= fixing_date), len(self.fixing_dates) - 1)
        lo = max(0, hi - 1)
        strike_min = max(self.strikes[lo][0], self.strikes[hi][0])
        strike_max = min(self.strikes[lo][-1], self.strikes[hi][-1])
        if strike < strike_min - 1e-14 or strike > strike_max + 1e-14:
            raise UnsupportedInputError(f"strike {strike:g} is outside calibrated optionlet range for {self.index} on {fixing_date}")
        try:
            value = float(self._adapter.volatility(_qldate(fixing_date), float(strike)))
        except UnsupportedInputError:
            raise
        except Exception as exc:
            raise UnsupportedInputError(f"cannot interpolate calibrated normal optionlet for {self.index} on {fixing_date}") from exc
        if not isfinite(value) or value < 0:
            raise ValueError("interpolated optionlet volatility is invalid")
        return value


@dataclass(frozen=True, slots=True)
class CapFloorMarket:
    surfaces: Mapping[str, NormalOptionletSurface]
    provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        normalized = {k.upper(): v for k, v in self.surfaces.items()}
        if any(not isinstance(v, NormalOptionletSurface) or k != v.index for k, v in normalized.items()):
            raise ValueError("cap/floor market surfaces must be keyed by their normalized index")
        object.__setattr__(self, "surfaces", MappingProxyType(normalized))
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    def surface(self, index: str) -> NormalOptionletSurface:
        try:
            return self.surfaces[index.upper()]
        except KeyError as exc:
            raise UnsupportedInputError(f"no calibrated cap/floor surface for index {index!r}") from exc


def _quote_rows(snapshot: object, spec: CapFloorCalibrationSpec) -> tuple[list[str], dict[str, dict[float, tuple[float, str]]]]:
    values: Mapping[str, float] = getattr(snapshot, "quote_values")
    prefix = f"CAPFLOOR/RATE_NVOL/{spec.quote_currency}/"
    rows: dict[str, dict[float, tuple[float, str]]] = {}
    for quote_id, value in values.items():
        key = quote_id.strip().upper()
        if not key.startswith(prefix):
            continue
        parts = key.split("/")
        if len(parts) not in {6, 8, 9}:
            continue
        expiry = parts[3]
        period = parts[4]
        if period != spec.rate_period.upper():
            continue
        if len(parts) == 6:
            strike_txt = parts[5]
        else:
            # ORE standard surface quotes use two zero tags before strike;
            # tagged ATM quotes encode ATM as final field 1.
            is_atm = len(parts) == 9 and parts[-3] == "1" and parts[-2] == "0" and parts[-1] == "1"
            strike_txt = "0" if is_atm else parts[-1]
        try:
            strike = float(strike_txt)
            vol = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid cap/floor quote {quote_id!r}") from exc
        if not isfinite(strike) or not isfinite(vol) or vol < 0:
            raise ValueError(f"invalid cap/floor quote value for {quote_id!r}")
        row = rows.setdefault(expiry, {})
        if strike in row:
            raise ValueError(f"duplicate cap/floor strike {strike:g} for expiry {expiry}")
        row[strike] = (vol, quote_id)
    if not rows:
        raise UnsupportedInputError(f"no selected normal cap/floor quotes for {spec.index}/{spec.rate_period}")
    def tenor_years(text: str) -> float:
        p = _period(text)
        scale = {ql.Days: 1/365.0, ql.Weeks: 7/365.0, ql.Months: 1/12.0, ql.Years: 1.0}.get(p.units())
        if scale is None:
            raise UnsupportedInputError(f"unsupported cap/floor expiry unit in {text!r}")
        return p.length() * scale
    expiries = sorted(rows, key=tenor_years)
    return expiries, rows


def strip_normal_optionlets(snapshot: object, built_market: object, spec: CapFloorCalibrationSpec) -> CapFloorMarket:
    """Strip configured raw cap/floor term vols against the explicit built curves."""
    if getattr(snapshot, "asof", None) != getattr(built_market, "asof", None):
        raise ValueError("snapshot and built market as-of dates differ")
    index_key = spec.index.upper()
    try:
        discount_curve = built_market.discount_curves[spec.index[:3].upper()]
        forward_curve = built_market.forwarding_curves[index_key]
    except KeyError as exc:
        raise UnsupportedInputError(f"missing explicit discount/forward curve for cap/floor index {spec.index!r}") from exc
    calendar, convention, dc = _calendar(spec.calendar), _convention(spec.business_day_convention), _day_counter(spec.day_counter)
    period = _period(spec.rate_period)
    if index_key == "EUR-EURIBOR-6M" and period == ql.Period(6, ql.Months):
        index = ql.Euribor6M(ql.YieldTermStructureHandle(forward_curve))
    elif index_key == "EUR-EURIBOR-3M" and period == ql.Period(3, ql.Months):
        index = ql.Euribor3M(ql.YieldTermStructureHandle(forward_curve))
    elif index_key == "USD-LIBOR-3M" and period == ql.Period(3, ql.Months):
        index = ql.USDLibor(period, ql.YieldTermStructureHandle(forward_curve))
    elif index_key == "USD-LIBOR-6M" and period == ql.Period(6, ql.Months):
        index = ql.USDLibor(period, ql.YieldTermStructureHandle(forward_curve))
    elif index_key == "GBP-LIBOR-3M" and period == ql.Period(3, ql.Months):
        index = ql.GBPLibor(period, ql.YieldTermStructureHandle(forward_curve))
    elif index_key == "GBP-LIBOR-6M" and period == ql.Period(6, ql.Months):
        index = ql.GBPLibor(period, ql.YieldTermStructureHandle(forward_curve))
    else:
        raise UnsupportedInputError(f"unsupported cap/floor index and rate period {spec.index}/{spec.rate_period}")
    expiries, points = _quote_rows(snapshot, spec)
    strikes = sorted({k for row in points.values() for k in row})
    matrix = ql.Matrix(len(expiries), len(strikes))
    for i, expiry in enumerate(expiries):
        row = points[expiry]
        if set(row) != set(strikes):
            raise UnsupportedInputError("cap/floor term-vol grid must be rectangular; missing strike quotes are not filled")
        for j, strike in enumerate(strikes):
            matrix[i][j] = row[strike][0]
    old_eval = ql.Settings.instance().evaluationDate
    eval_date = _qldate(snapshot.asof)
    ql.Settings.instance().evaluationDate = eval_date
    try:
        surface = ql.CapFloorTermVolSurface(spec.settlement_days, calendar, convention,
            [_period(x) for x in expiries], strikes, matrix, dc)
        stripper = ql.OptionletStripper1(surface, index, ql.nullDouble(), 1e-12, 100,
            ql.YieldTermStructureHandle(discount_curve), ql.Normal, 0.0, True)
        adapter = ql.StrippedOptionletAdapter(stripper)
        fixing_dates = tuple(_pydate(d) for d in stripper.optionletFixingDates())
        fixing_times = tuple(float(t) for t in stripper.optionletFixingTimes())
        strike_rows = tuple(tuple(float(x) for x in stripper.optionletStrikes(i)) for i in range(len(fixing_dates)))
        vol_rows = tuple(tuple(float(x) for x in stripper.optionletVolatilities(i)) for i in range(len(fixing_dates)))
        term_expiry_dates = tuple(_pydate(surface.calendar().advance(eval_date, _period(e), convention)) for e in expiries)
        term_quote_ids = tuple(tuple(sorted((strike, qid) for strike, (vol, qid) in points[e].items())) for e in expiries)
        source_rows = tuple(tuple(
            min(term_quote_ids[min(range(len(term_expiry_dates)), key=lambda j: abs((term_expiry_dates[j] - fixing).days))],
                key=lambda pair: abs(pair[0] - strike))[1]
            for strike in strike_row
        ) for fixing, strike_row in zip(fixing_dates, strike_rows))
        provenance = ";".join(qid for row in term_quote_ids for _, qid in row)
        normal = NormalOptionletSurface(index_key, fixing_dates, fixing_times, strike_rows, vol_rows,
                                        source_rows, term_expiry_dates, term_quote_ids, provenance, adapter)
        return CapFloorMarket({index_key: normal}, {index_key: provenance})
    finally:
        ql.Settings.instance().evaluationDate = old_eval


@dataclass(frozen=True, slots=True)
class CapFloorOptionlet:
    fixing_date: date
    pay_date: date
    coupon_start: date
    coupon_end: date
    index_accrual: float
    coupon_accrual: float
    notional: float
    strike: float
    gearing: float = 1.0
    spread: float = 0.0
    fixing_value: float | None = None
    quote_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("fixing_date", "pay_date", "coupon_start", "coupon_end"):
            _qldate(getattr(self, field))
        if self.coupon_end <= self.coupon_start or self.pay_date < self.coupon_end:
            raise ValueError("invalid cap/floor coupon dates")
        for name in ("index_accrual", "coupon_accrual", "notional"):
            x = getattr(self, name)
            if not isfinite(x) or x <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("strike", "gearing", "spread"):
            if not isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.gearing == 0:
            raise UnsupportedInputError("zero gearing cap/floor optionlets are unsupported")
        if self.fixing_value is not None and not isfinite(self.fixing_value):
            raise ValueError("fixing_value must be finite")


@dataclass(frozen=True, slots=True)
class CapFloorContract:
    trade_id: str
    currency: str
    index: str
    option_type: str
    position: float
    optionlets: tuple[CapFloorOptionlet, ...]
    index_day_count: str
    coupon_day_count: str
    index_period: str

    def __post_init__(self) -> None:
        for field in ("trade_id", "currency", "index", "option_type"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise ValueError(f"{field} must be non-empty")
        if self.option_type.strip().lower() not in {"cap", "floor"}:
            raise UnsupportedInputError("only caps and floors are supported")
        if not isfinite(self.position) or self.position == 0:
            raise ValueError("position must be finite and non-zero")
        rows = tuple(self.optionlets)
        if not rows or any(not isinstance(row, CapFloorOptionlet) for row in rows):
            raise ValueError("optionlets must contain at least one CapFloorOptionlet")
        object.__setattr__(self, "optionlets", rows)
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "index", self.index.upper())
        for field in ("index_day_count", "coupon_day_count", "index_period"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be non-empty")
            object.__setattr__(self, field, value.strip())
        _day_counter(self.index_day_count)
        _day_counter(self.coupon_day_count)
        period = _period(self.index_period)
        index_suffix = self.index.rsplit("-", 1)[-1]
        if period != _period(index_suffix):
            raise UnsupportedInputError(
                f"contract index period {self.index_period} does not match index {self.index}"
            )
        if self.currency != self.index[:3]:
            raise UnsupportedInputError("cap/floor currency must match index currency")
        object.__setattr__(self, "option_type", self.option_type.lower())


@dataclass(frozen=True, slots=True)
class CapFloorOptionletValue:
    fixing_date: date
    forward: float
    volatility: float
    option_rate: float
    amount: float
    discount_factor: float
    present_value: float
    quote_ids: tuple[str, ...]
    optionlet_no: int = 0
    position: float = 1.0
    pay_date: date | None = None
    coupon_start: date | None = None
    coupon_end: date | None = None
    coupon_accrual: float | None = None
    index_accrual: float | None = None
    notional: float | None = None
    strike: float | None = None
    fixing_value: float | None = None


@dataclass(frozen=True, slots=True)
class CapFloorValuation:
    trade_id: str
    currency: str
    npv_local: float
    npv_base: float
    optionlets: tuple[CapFloorOptionletValue, ...]


def _normal_option_rate(forward: float, strike: float, stddev: float, is_call: bool) -> float:
    intrinsic = max((forward - strike) if is_call else (strike - forward), 0.0)
    if stddev <= 0:
        return intrinsic
    d = (forward - strike) / stddev
    pdf = exp(-0.5 * d * d) / sqrt(2.0 * pi)
    cdf = 0.5 * (1.0 + erf(d / sqrt(2.0)))
    return (forward - strike) * cdf + stddev * pdf if is_call else (strike - forward) * (1.0 - cdf) + stddev * pdf


def _price_capfloor_at_asof(context: ValuationContext, contract: CapFloorContract, built_market: object,
                            capfloor_market: CapFloorMarket) -> CapFloorValuation:
    if context.asof != built_market.asof:
        raise ValueError("valuation context and built market as-of dates differ")
    try:
        discount = built_market.discount_curves[contract.currency]
        forward_curve = built_market.forwarding_curves[contract.index]
    except KeyError as exc:
        raise UnsupportedInputError(f"missing built curve for cap/floor {contract.trade_id}") from exc
    surface = capfloor_market.surface(contract.index)
    base = context.base_currency
    if contract.currency == base:
        fx = 1.0
    else:
        spots = built_market.fx_spots_asof
        if (contract.currency, base) in spots:
            fx = float(spots[(contract.currency, base)])
        elif (base, contract.currency) in spots:
            fx = 1.0 / float(spots[(base, contract.currency)])
        else:
            raise UnsupportedInputError(f"missing as-of FX spot {contract.currency}/{base}")
    rows: list[CapFloorOptionletValue] = []
    npv = 0.0
    call = contract.option_type == "cap"
    fixings = built_market.fixings
    for optionlet_no, row in enumerate(contract.optionlets, start=1):
        fixing_value = row.fixing_value
        if row.fixing_date <= context.asof:
            market_fixing = fixings.get((contract.index, row.fixing_date))
            if market_fixing is None:
                raise UnsupportedInputError(f"missing fixing for {contract.index} on or before valuation date {row.fixing_date}")
            if not isfinite(float(market_fixing)):
                raise ValueError(f"invalid built-market fixing for {contract.index} on {row.fixing_date}")
            if fixing_value is not None and abs(float(fixing_value) - float(market_fixing)) > 1.0e-12:
                raise ValueError(f"contract fixing disagrees with built-market fixing for {contract.index} on {row.fixing_date}")
            fixing_value = float(fixing_value) if fixing_value is not None else float(market_fixing)
            fwd = fixing_value
            vol = 0.0
        elif fixing_value is not None:
            raise UnsupportedInputError(f"future fixing value is not permitted for {contract.index} on {row.fixing_date}")
        else:
            start, end = _qldate(row.coupon_start), _qldate(row.coupon_end)
            fwd = (float(forward_curve.discount(start)) / float(forward_curve.discount(end)) - 1.0) / row.index_accrual
            # ORE's cashflow report records the projected fixing as fixingValue.
            fixing_value = fwd
            effective_strike = (row.strike - row.spread) / row.gearing
            vol = surface.volatility(row.fixing_date, effective_strike)
        strike = (row.strike - row.spread) / row.gearing
        is_call = call if row.gearing > 0 else not call
        stddev = vol * sqrt(max(0.0, (row.fixing_date - context.asof).days / 365.0))
        option_rate = abs(row.gearing) * _normal_option_rate(fwd, strike, stddev, is_call)
        amount = contract.position * row.notional * row.coupon_accrual * option_rate
        df = float(discount.discount(_qldate(row.pay_date)))
        pv = amount * df
        if not all(isfinite(x) for x in (fwd, vol, option_rate, amount, df, pv)):
            raise ValueError(f"non-finite cap/floor optionlet valuation for {contract.trade_id}")
        source_ids = surface.source_quote_ids(row.fixing_date, strike) if row.fixing_date > context.asof else ()
        ids = tuple(dict.fromkeys((*row.quote_ids, *source_ids)))
        rows.append(CapFloorOptionletValue(
            fixing_date=row.fixing_date, forward=fwd, volatility=vol,
            option_rate=option_rate, amount=amount, discount_factor=df,
            present_value=pv, quote_ids=ids, optionlet_no=optionlet_no,
            position=contract.position, pay_date=row.pay_date,
            coupon_start=row.coupon_start, coupon_end=row.coupon_end,
            coupon_accrual=row.coupon_accrual, index_accrual=row.index_accrual,
            notional=row.notional, strike=row.strike, fixing_value=fixing_value,
        ))
        npv += pv
    return CapFloorValuation(contract.trade_id, contract.currency, npv, npv * fx, tuple(rows))


def price_capfloor(context: ValuationContext, contract: CapFloorContract, built_market: object,
                   capfloor_market: CapFloorMarket) -> CapFloorValuation:
    """Price under the valuation date, restoring QuantLib's global date afterward."""
    if context.asof != built_market.asof:
        raise ValueError("valuation context and built market as-of dates differ")
    settings = ql.Settings.instance()
    old_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _qldate(context.asof)
    try:
        return _price_capfloor_at_asof(context, contract, built_market, capfloor_market)
    finally:
        settings.evaluationDate = old_evaluation_date


__all__ = ["CapFloorCalibrationSpec", "NormalOptionletSurface", "CapFloorMarket",
           "strip_normal_optionlets", "CapFloorOptionlet", "CapFloorContract",
           "CapFloorOptionletValue", "CapFloorValuation", "price_capfloor"]
