"""Bounded raw SpreadCDS bootstrap using ORE's demonstrated helper settings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, log, exp
from bisect import bisect_left
from collections.abc import Mapping, Sequence

import QuantLib as ql

from ingot.adapters.ore_credit_input import RawCreditInputs
from ingot.exposure.kernels import CreditInputs


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _day_count(value: str):
    if value in ("A365", "Actual/365 (Fixed)"):
        return ql.Actual365Fixed(), "Actual/365 (Fixed)"
    if value in ("A360", "Actual/360"):
        return ql.Actual360(), "Actual/360"
    raise ValueError(f"unsupported credit day count {value}")


@dataclass(frozen=True)
class BootstrappedCreditCurve:
    obligor: str
    curve_id: str
    currency: str
    asof: date
    recovery: float
    day_count: str
    discount_curve_id: str
    discount_source_digest: str
    pillar_dates: tuple[date, ...]
    pillar_survival: tuple[float, ...]
    quote_residuals: tuple[float, ...]
    instrument_residuals: tuple[float, ...]
    source_digests: tuple[tuple[str, str], ...]
    extrapolation: bool
    def survival(self, dates: Sequence[date], *, obligor: str) -> tuple[float, ...]:
        if obligor != self.obligor:
            raise ValueError("credit obligor mismatch")
        if any(day < self.asof for day in dates):
            raise ValueError("survival date precedes curve asof")
        dc, _ = _day_count(self.day_count)
        nodes = (self.asof,) + self.pillar_dates
        values = (1.0,) + self.pillar_survival
        result = []
        for day in dates:
            if day > nodes[-1] and not self.extrapolation:
                raise ValueError("survival date exceeds final pillar without extrapolation")
            if day == self.asof:
                result.append(1.0)
                continue
            right = min(max(bisect_left(nodes, day), 1), len(nodes) - 1)
            left = right - 1
            t = dc.yearFraction(_qdate(nodes[left]), _qdate(day))
            width = dc.yearFraction(_qdate(nodes[left]), _qdate(nodes[right]))
            result.append(exp(log(values[left]) + t / width *
                              (log(values[right]) - log(values[left]))))
        result = tuple(result)
        if any(not isfinite(p) or not 0 <= p <= 1 for p in result):
            raise ValueError("invalid survival probability")
        return result


def bootstrap_spread_cds(raw: RawCreditInputs, *, discount_curves: Mapping[str, object],
                         discount_source_digests: Mapping[str, str],
                         quote_tolerance: float = 1e-10) -> BootstrappedCreditCurve:
    if not isinstance(raw, RawCreditInputs):
        raise ValueError("raw SpreadCDS inputs required")
    if not 0 < quote_tolerance <= 1e-8:
        raise ValueError("quote tolerance must be in (0, 1e-8]")
    if raw.discount_curve_id not in discount_curves:
        raise ValueError(f"missing configured discount curve {raw.discount_curve_id}")
    digest = discount_source_digests.get(raw.discount_curve_id)
    if not isinstance(digest, str) or len(digest) != 64 or \
       any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("configured discount curve source digest is required")
    discount = discount_curves[raw.discount_curve_id]
    if not isinstance(discount, ql.YieldTermStructureHandle):
        raise ValueError("configured discount curve must be a QuantLib handle")
    try:
        discount.currentLink()
    except RuntimeError as exc:
        raise ValueError("configured discount curve must be nonempty") from exc
    if _date(discount.referenceDate()) != raw.asof:
        raise ValueError("discount curve reference date must equal credit asof")
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = _qdate(raw.asof)
        conv = dict(raw.convention)
        if conv["Calendar"] != "WeekendsOnly" or conv["Frequency"] != "Quarterly" or \
           conv["PaymentConvention"] != "Following" or conv["Rule"] != "CDS2015":
            raise ValueError("unsupported CDS schedule convention")
        if conv["SettlesAccrual"].lower() not in ("true", "false") or \
           conv["PaysAtDefaultTime"].lower() not in ("true", "false"):
            raise ValueError("invalid CDS settlement flags")
        coupon_dc, _ = _day_count(conv["DayCounter"])
        credit_dc, name = _day_count(raw.curve_day_count)
        settlement = int(conv["SettlementDays"])
        if settlement < 0:
            raise ValueError("negative CDS settlement days")
        helpers = []
        for key, spread in raw.quotes:
            tenor = key.rsplit("/", 1)[-1]
            if not tenor.endswith("Y") or not tenor[:-1].isdigit() or int(tenor[:-1]) <= 0:
                raise ValueError("only positive year CDS tenors are supported")
            helper = ql.SpreadCdsHelper(
                spread, ql.Period(int(tenor[:-1]), ql.Years), settlement,
                ql.WeekendsOnly(), ql.Quarterly, ql.Following, ql.DateGeneration.CDS2015,
                coupon_dc, raw.recovery, discount,
                conv["SettlesAccrual"].lower() == "true",
                conv["PaysAtDefaultTime"].lower() == "true",
                model=ql.CreditDefaultSwap.Midpoint,
            )
            helpers.append(helper)
        helpers.sort(key=lambda h: h.pillarDate().serialNumber())
        pillars = tuple(_date(h.pillarDate()) for h in helpers)
        if len(set(pillars)) != len(pillars) or any(day <= raw.asof for day in pillars):
            raise ValueError("CDS helper pillars must be distinct and after asof")
        curve = ql.PiecewiseFlatHazardRate(_qdate(raw.asof), helpers, credit_dc,
                                           ql.IterativeBootstrap(1e-13))
        probabilities = tuple(float(curve.survivalProbability(_qdate(day))) for day in pillars)
        residuals = tuple(float(h.impliedQuote()) - float(h.quote().value()) for h in helpers)
        if any(abs(x) > quote_tolerance for x in residuals):
            raise ValueError("CDS helper repricing exceeds quote tolerance")
        # Construct separate trade instruments, rather than trusting only the
        # helper's own impliedQuote. Their premium, protection and accrual
        # rebate legs must independently balance at each raw spread.
        probability = ql.DefaultProbabilityTermStructureHandle(curve)
        independent = []
        for key, spread in raw.quotes:
            tenor = ql.Period(int(key.rsplit("/", 1)[-1][:-1]), ql.Years)
            maturity = ql.cdsMaturity(_qdate(raw.asof), tenor, ql.DateGeneration.CDS2015)
            schedule = ql.Schedule(_qdate(raw.asof), maturity, ql.Period(ql.Quarterly),
                                   ql.WeekendsOnly(), ql.Following, ql.Unadjusted,
                                   ql.DateGeneration.CDS2015, False)
            protection_start = ql.WeekendsOnly().advance(_qdate(raw.asof), settlement, ql.Days)
            instrument = ql.CreditDefaultSwap(
                ql.Protection.Buyer, 1.0, spread, schedule, ql.Following,
                coupon_dc, conv["SettlesAccrual"].lower() == "true",
                conv["PaysAtDefaultTime"].lower() == "true", protection_start)
            instrument.setPricingEngine(ql.MidPointCdsEngine(probability, raw.recovery, discount))
            leg_balance = (instrument.couponLegNPV() + instrument.defaultLegNPV() +
                           instrument.accrualRebateNPV())
            if not isfinite(leg_balance) or abs(leg_balance) > quote_tolerance:
                raise ValueError("independent CDS premium/protection legs do not balance")
            independent.append(float(instrument.fairSpread()) - spread)
        if any(abs(x) > quote_tolerance for x in independent):
            raise ValueError("independent premium/protection repricing exceeds quote tolerance")
        if any(not 0 < p <= 1 for p in probabilities) or \
           any(a < b for a, b in zip(probabilities, probabilities[1:])):
            raise ValueError("survival curve must be positive and nonincreasing")
        if raw.extrapolation:
            curve.enableExtrapolation()
        return BootstrappedCreditCurve(raw.obligor, raw.curve_id, raw.currency,
                                       raw.asof, raw.recovery, name, raw.discount_curve_id,
                                       digest, pillars, probabilities,
                                       residuals, tuple(independent), raw.source_digests,
                                       raw.extrapolation)
    finally:
        settings.evaluationDate = previous


def credit_inputs_on_dates(counterparty: BootstrappedCreditCurve,
                           own: BootstrappedCreditCurve, dates: Sequence[date],
                           *, counterparty_obligor: str, own_obligor: str,
                           clock_id: str) -> CreditInputs:
    """Sample two named curves into the existing exposure credit contract."""
    if counterparty_obligor == own_obligor or counterparty.asof != own.asof:
        raise ValueError("distinct obligors with matching credit asof are required")
    if counterparty.currency != own.currency:
        raise ValueError("credit curve currencies must match")
    if not dates or dates[0] != counterparty.asof:
        raise ValueError("credit grid must begin at curve asof")
    return CreditInputs(tuple(dates),
                        counterparty.survival(dates, obligor=counterparty_obligor),
                        own.survival(dates, obligor=own_obligor),
                        counterparty.recovery, own.recovery, clock_id,
                        f"SpreadCDS:{counterparty.currency}:"
                        f"{counterparty.curve_id}:{counterparty.discount_curve_id}:"
                        f"{counterparty.discount_source_digest}:{counterparty.source_digests}:"
                        f"{own.curve_id}:{own.discount_curve_id}:"
                        f"{own.discount_source_digest}:{own.source_digests}")
