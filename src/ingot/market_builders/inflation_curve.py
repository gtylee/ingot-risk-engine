"""Bootstrap configured monthly ZC/YoY inflation curves using QuantLib helpers."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _convention
from ingot.conventions.daycounts import day_counter
from ingot.conventions.inflation import inflation_fixing_scope, inflation_interpolation
from ingot.market.inflation import InflationCurve, InflationSeasonality
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market.inflation_evidence import ZeroInflationCalibrationEvidence
from ingot.market_builders.inflation_evidence import capture_zero_inflation_evidence


@dataclass(frozen=True, slots=True)
class InflationQuote:
    quote_id: str
    tenor: str
    value: float

    def __post_init__(self):
        if (not self.quote_id or ql.Period(self.tenor).length() <= 0
                or isinstance(self.value, bool) or not isfinite(self.value) or self.value <= -1):
            raise ValueError("invalid inflation calibration quote")


@dataclass(frozen=True, slots=True)
class InflationCurveCalibration:
    curve: InflationCurve
    quote_residuals: tuple[tuple[str, float], ...]
    nominal_curve_identity: str
    zero_evidence: ZeroInflationCalibrationEvidence | None = None
    evidence_blocker: str = ""

    @property
    def max_abs_quote_residual(self):
        return max(abs(residual) for _, residual in self.quote_residuals)


def build_inflation_curve(
    *, curve_id: str, index_name: str, currency: str, asof: date, kind: str,
    observation_lag: str, helper_lag: str, day_count: str, helper_day_count: str,
    helper_calendar: str, helper_convention: str, interpolation: str,
    base_rate: float, accuracy: float, quotes: tuple[InflationQuote, ...],
    history: tuple[tuple[date, float], ...], nominal_curve: DatedCurve,
    seasonality: InflationSeasonality | None, extrapolate: bool, provenance: str,
    capture_evidence: bool = False,
) -> InflationCurveCalibration:
    """Build the standard linear monthly ORE helper recipes, then freeze nodes.

    The nominal curve is explicit and separate from the swap discount role.
    ZC has one net maturity exchange so the nominal discount cancels in its
    helper; the source may explicitly select a different-currency nominal
    curve. YoY calibration is a discounted multi-coupon swap and still
    requires the index currency.
    """
    if capture_evidence and kind != "ZC":
        raise ValueError("calibration evidence is currently limited to zero inflation")
    if kind not in {"ZC", "YY"}:
        raise ValueError("inflation recipe kind must be ZC or YY")
    if (not quotes or len({q.quote_id for q in quotes}) != len(quotes)
            or not isfinite(base_rate) or not isfinite(accuracy) or accuracy <= 0
            or accuracy > 1e-8 or (kind == "YY" and nominal_curve.currency != currency)
            or nominal_curve.knots[0][0] != asof):
        raise ValueError("invalid inflation recipe or nominal curve")
    qasof = ql.Date.from_date(asof)
    lag = ql.Period(observation_lag)
    helper_lag_period = ql.Period(helper_lag)
    base = ql.inflationPeriod(qasof - lag, ql.Monthly)[0]
    # Validate base fixing, history, index identity and clocks before touching QL.
    # A temporary contract uses the true first quote as a provisional knot.
    template = InflationCurve(
        curve_id, index_name, currency, asof, kind, base.to_date(), observation_lag,
        day_count, ((base.to_date(), quotes[0].value),
                    ((base + ql.Period("1M")).to_date(), quotes[0].value)),
        history, seasonality, extrapolate, provenance,
    )
    if helper_lag_period.units() not in {ql.Months, ql.Years} or helper_lag_period.length() <= 0:
        raise ValueError("inflation helper lag must be a positive month/year period")
    nominal_dates, nominal_dfs = zip(*nominal_curve.knots)
    nominal = DiscountCurveNodes(nominal_dates, nominal_dfs).to_quantlib(
        day_counter(nominal_curve.day_count), extrapolate=nominal_curve.extrapolate)
    season = seasonality.to_quantlib() if seasonality else None
    evidence, evidence_blocker = None, ""
    with inflation_fixing_scope(asof, index_name, history) as index:
        helpers = []
        curve = helper_index = args = None
        try:
            helper_index = index if kind == "ZC" else ql.YoYInflationIndex(index)
            constructor = ql.ZeroCouponInflationSwapHelper if kind == "ZC" else ql.YearOnYearInflationSwapHelper
            for quote in quotes:
                args = (ql.QuoteHandle(ql.SimpleQuote(quote.value)), helper_lag_period,
                        qasof + ql.Period(quote.tenor), _calendar(helper_calendar),
                        _convention(helper_convention), day_counter(helper_day_count),
                        helper_index, inflation_interpolation(interpolation))
                if kind == "YY":
                    args += (ql.YieldTermStructureHandle(nominal),)
                helpers.append(constructor(*args))
            if kind == "ZC":
                curve = ql.PiecewiseZeroInflation(qasof, base, ql.Monthly,
                                                 day_counter(day_count), helpers, season, accuracy)
            else:
                # ORE builds its YY helper curve without seasonality and applies
                # seasonality afterwards. Annual same-month YY factors cancel.
                curve = ql.PiecewiseYoYInflation(qasof, base, base_rate, ql.Monthly,
                                                day_counter(day_count), helpers, None, accuracy)
            if extrapolate:
                curve.enableExtrapolation()
            knots = tuple((d.to_date(), float(v)) for d, v in curve.nodes())
            residuals = tuple((quote.quote_id, float(helper.impliedQuote() - quote.value))
                              for quote, helper in zip(quotes, helpers))
            if any(not isfinite(r) or abs(r) > max(accuracy * 10, 1e-11) for _, r in residuals):
                raise ValueError("inflation curve helper repricing residual exceeds tolerance")
            if capture_evidence:
                try:
                    evidence = capture_zero_inflation_evidence(
                        curve=curve, index=index, helpers=helpers, quotes=quotes,
                        helper_clock=day_counter(helper_day_count),
                        interpolated=inflation_interpolation(interpolation) == ql.CPI.Linear,
                    )
                except (TypeError, ValueError, RuntimeError, ArithmeticError, AttributeError) as exc:
                    evidence_blocker = str(exc)
        finally:
            # QL helpers observe Settings. Release all bootstrap objects
            # before restoring a possibly much later evaluation date.
            curve = helper_index = args = None
            helpers.clear()
    result = replace(template, knots=knots)
    return InflationCurveCalibration(
        curve=result, quote_residuals=residuals,
        nominal_curve_identity=nominal_curve.resolve(asof).source_identity,
        zero_evidence=evidence, evidence_blocker=evidence_blocker,
    )
