"""Native report axes distinguish applied shifts and displayed source sentinels."""
import csv
from io import StringIO

import pytest

from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, render_native_rate_fx_sensitivities,
    render_native_risk_factor_configuration,
)
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.repricing import RepricedFactor, RepricingResult
from ingot.sensitivity.types import ResolvedShift


def _shift(kind, label, qualifier, coordinate, size):
    key = RiskFactorKey(kind, qualifier, coordinate)
    return ResolvedShift(key, OREFactorLabel(label, qualifier, 0),
                         BuiltNodeKey(f"source/{kind}/{qualifier}"), "selection", "decimal",
                         "decimal", "USD", "risk", size, "absolute", "forward")


def _rows(text):
    return list(csv.DictReader(StringIO(text)))


def test_explicit_par_dependency_axis_and_native_shift_sentinel_do_not_change_raw():
    vol = _shift("EQUITY_VOLATILITY", "EquityVolatility", "EQ1",
                 {"expiry": "1Y", "strike": "ATM"}, .01)
    par_dependency = _shift("DISCOUNT_CURVE", "DiscountCurve", "USD", {"pillar": "1Y"}, .0001)
    factors = (RepricedFactor(vol, .01, .01, 33., 2.),)
    result = RepricingResult(101., factors, ())
    trade = NativeRateFxTradeRisk("T1", "USD", 1., result,
                                  {vol.key: 33., par_dependency.key: 42.},
                                  reported_shift_overrides={vol.key: 0.},
                                  par_shifts=(vol, par_dependency))
    raw = _rows(render_native_rate_fx_sensitivities((trade,), "USD", 0., par=False))
    par = _rows(render_native_rate_fx_sensitivities((trade,), "USD", 0., par=True))
    assert len(raw) == 1 and len(par) == 2
    assert raw[0]["Factor_1"] == "EquityVolatility/EQ1/0/1Y/ATM"
    assert raw[0]["ShiftSize_1"] == "0.000000" and raw[0]["Delta"] == "33.00"
    assert result.factors[0].actual_shift == .01
    assert par[0]["Factor_1"] == "DiscountCurve/USD/0/1Y"
    assert par[0]["Delta"] == "42.00" and par[0]["Gamma"] == "#N/A"
    cfg = _rows(render_native_risk_factor_configuration(
        result, {vol.key: .24}, reported_shift_overrides={vol.key: 0.}))
    assert cfg[0]["ShiftSize"] == "0.00000000"
    with pytest.raises(ValueError, match="axes"):
        NativeRateFxTradeRisk("T1", "USD", 1., result,
                             {vol.key: 33., par_dependency.key: 42.})
