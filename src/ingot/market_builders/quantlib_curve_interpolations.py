"""Exact QuantLib constructors for the bounded ORE curve interpolation slice."""
from __future__ import annotations

from dataclasses import dataclass

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class CurveInterpolation:
    variable: str
    value_representation: str
    label: str
    method: str
    curve_type: type
    interpolator: object


def _cubic(method: str, *, log_space: bool):
    ci = ql.CubicInterpolation
    cls = ql.LogCubic if log_space else ql.Cubic
    if method in ("NaturalCubic", "LogNaturalCubic"):
        return cls(ci.Kruger, True)
    if method in ("FinancialCubic", "LogFinancialCubic"):
        return cls(ci.Kruger, True, ci.SecondDerivative, 0.0, ci.FirstDerivative)
    if method == "Hermite":
        return ql.Cubic(ci.Parabolic)
    if method == "CubicSpline":
        return ql.Cubic(ci.Spline, False, ci.SecondDerivative, 0.0,
                        ci.SecondDerivative, 0.0)
    if method == "LogCubicSpline":
        return ql.LogCubic(ci.Spline, False, ci.SecondDerivative, 0.0,
                           ci.SecondDerivative, 0.0)
    if method == "MonotonicLogCubicSpline":
        return ql.LogCubic(ci.Spline, True, ci.SecondDerivative, 0.0,
                           ci.SecondDerivative, 0.0)
    raise ValueError(f"unsupported cubic interpolation method: {method}")


def resolve_curve_interpolation(source_type: type, requested: str | None) -> CurveInterpolation | None:
    """Resolve only curve layouts whose node meaning and interpolator are known."""
    discount_linear = (ql.DiscountCurve, ql.PiecewiseLogLinearDiscount)
    zero_linear = (ql.ZeroCurve, ql.PiecewiseLinearZero)
    log_cubic = (ql.LogCubicDiscountCurve, ql.PiecewiseLogCubicDiscount)
    cubic_zero = (ql.CubicZeroCurve, ql.PiecewiseCubicZero)
    forward_linear = (ql.LinearForwardCurve, ql.PiecewiseLinearForward)
    forward_cubic = (ql.CubicForwardCurve,)

    if source_type in discount_linear:
        if requested not in (None, "LogLinear"):
            raise ValueError("discount-factor nodes require LogLinear interpolation metadata")
        return CurveInterpolation("discount", "discount_factor_nodes", "LogLinearDiscount",
                                  "LogLinear", ql.DiscountCurve, ql.LogLinear())
    if source_type in zero_linear:
        if requested not in (None, "Linear"):
            raise ValueError("zero-rate nodes require Linear interpolation metadata")
        return CurveInterpolation("zero", "zero_rate_nodes", "LinearZeroRate",
                                  "Linear", ql.ZeroCurve, ql.Linear())
    if source_type in log_cubic:
        allowed = {"LogNaturalCubic", "LogFinancialCubic", "LogCubicSpline",
                   "MonotonicLogCubicSpline"}
        if requested not in allowed:
            raise ValueError("log-cubic curves require an explicit supported ORE interpolation method")
        return CurveInterpolation("discount", "discount_factor_nodes",
                                  f"LogCubicDiscount:{requested}", requested,
                                  ql.LogCubicDiscountCurve, _cubic(requested, log_space=True))
    if source_type in cubic_zero:
        allowed = {"NaturalCubic", "FinancialCubic", "Hermite", "CubicSpline"}
        if requested not in allowed:
            raise ValueError("cubic zero curves require an explicit supported ORE interpolation method")
        return CurveInterpolation("zero", "zero_rate_nodes", f"CubicZeroRate:{requested}",
                                  requested, ql.CubicZeroCurve,
                                  _cubic(requested, log_space=False))
    if source_type in forward_linear:
        if requested not in (None, "Linear"):
            raise ValueError("linear-forward nodes require Linear interpolation metadata")
        return CurveInterpolation("forward", "forward_rate_nodes", "LinearForwardRate",
                                  "Linear", ql.LinearForwardCurve, ql.Linear())
    if source_type in forward_cubic:
        allowed = {"NaturalCubic", "FinancialCubic", "Hermite", "CubicSpline"}
        if requested not in allowed:
            raise ValueError("cubic-forward curves require an explicit supported ORE interpolation method")
        return CurveInterpolation("forward", "forward_rate_nodes", f"CubicForwardRate:{requested}",
                                  requested, ql.CubicForwardCurve,
                                  _cubic(requested, log_space=False))
    return None


def rebuild_node_curve(layout: CurveInterpolation, dates, values, day_counter, calendar,
                       jump_handles, jump_dates):
    """Construct a detached curve using the same node representation and interpolator."""
    if layout.variable == "discount":
        return layout.curve_type(dates, values, day_counter, calendar,
                                 jump_handles, jump_dates, layout.interpolator)
    if layout.variable == "zero":
        return layout.curve_type(dates, values, day_counter, calendar,
                                 jump_handles, jump_dates, layout.interpolator,
                                 ql.Continuous, ql.Annual)
    if layout.variable == "forward":
        return layout.curve_type(dates, values, day_counter, calendar,
                                 jump_handles, jump_dates, layout.interpolator)
    raise ValueError("unsupported node representation")


__all__ = ["CurveInterpolation", "rebuild_node_curve", "resolve_curve_interpolation"]
