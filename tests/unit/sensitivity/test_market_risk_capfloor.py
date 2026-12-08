"""Original normal optionlet source grid and native cap/floor risk parity."""
from pathlib import Path
import csv

import pytest

from ingot.adapters.risk_inputs.market_risk_capfloor import reprice_market_risk_capfloor

SOURCE=Path.home()/"Documents/Engine/Examples/MarketRisk/Input/ore_sensi.xml"
REFERENCE=SOURCE.parent.parent/"ExpectedOutput/Sensi/sensitivity.csv"
pytestmark=pytest.mark.skipif(not SOURCE.is_file() or not REFERENCE.is_file(),reason="raw source/native reference unavailable")


@pytest.fixture(scope="module")
def result():
    return reprice_market_risk_capfloor(SOURCE)


def _label(shift):
    label=shift.label; key=shift.key
    if key.kind=="OPTIONLET_VOLATILITY":
        suffix=f"{key.coordinate_value('expiry')}/{key.coordinate_value('strike')}"
    else:
        suffix="spot" if key.kind=="FX_SPOT" else key.coordinate_value("pillar") or key.coordinate_value("tenor")
    return f"{label.ore_type}/{label.name}/{label.index}/{suffix}"


def test_source_normal_optionlet_grid_and_native_display(result):
    assert len(result.surfaces)==2
    assert sum(len(v.source_quote_keys) for v in result.surfaces)==372
    assert sum(len(v.source_grid.fixing_dates) for v in result.surfaces)==118
    assert max(abs(row[2]-row[3]) for v in result.surfaces for row in v.source_grid.quote_residuals)<1e-12
    assert sum(len(v.shifts) for v in result.surfaces)==60
    target=REFERENCE.with_name("sensitivity_config.csv")
    if not target.is_file():
        # The saved fixture can predate native's extra sensitivity config report.
        return
    native={r["Factor"]:r for r in csv.DictReader(target.open())}
    for surface in result.surfaces:
        for shift in surface.shifts:
            row=native[_label(shift)]
            assert surface.reported_shift_overrides[shift.key]==pytest.approx(float(row["ShiftSize"]),abs=1e-12)
            assert surface.reported_base_overrides[shift.key]==pytest.approx(float(row["BaseValue"]),abs=5.1e-9)


def test_original_capfloor_raw_risk_native_precision(result):
    by_trade={t.trade_id:t for t in result.trades}
    assert set(by_trade)=={"CAP_EUR","CAP_USD","FLOOR_EUR","FLOOR_USD"}
    actual={}
    for t in result.trades:
        labels={f.shift.key:_label(f.shift) for f in t.repricing.factors}
        for f in t.repricing.factors:
            if abs(f.delta_pnl)>1e-6 or abs(f.gamma_pnl or 0.)>1e-6:
                actual[(t.trade_id,labels[f.shift.key],"")]=(f.delta_pnl,f.gamma_pnl)
        for c in t.repricing.crosses:
            if abs(c.cross_gamma_pnl)>1e-6:
                actual[(t.trade_id,*(labels[k] for k in c.factors))]=(0.,c.cross_gamma_pnl)
    native=[r for r in csv.DictReader(REFERENCE.open()) if r["#TradeId"] in by_trade]
    assert len(native)==160
    keys={(r["#TradeId"],r["Factor_1"],r["Factor_2"]) for r in native}
    assert all(max(map(abs,actual[key]))<.005 for key in set(actual)-keys)
    for row in native:
        key=(row["#TradeId"],row["Factor_1"],row["Factor_2"])
        trade=by_trade[key[0]]; delta,gamma=actual.get(key,(0.,0.))
        npv=trade.repricing.base_npv; fx=trade.base_to_trade
        for value,field in ((npv,"Base NPV"),(delta,"Delta"),(gamma,"Gamma"),(npv*fx,"Base NPV(Trade)"),
                            (delta*fx,"Delta(Trade)"),(gamma*fx,"Gamma(Trade)")):
            assert value==pytest.approx(float(row[field]),abs=.005001),(key,field)
        factor=next((f.shift for f in trade.repricing.factors if _label(f.shift)==row["Factor_1"]),None)
        if factor and factor.key.kind=="OPTIONLET_VOLATILITY":
            assert result.reported_shift_overrides[factor.key]==pytest.approx(float(row["ShiftSize_1"]),abs=1e-12)
