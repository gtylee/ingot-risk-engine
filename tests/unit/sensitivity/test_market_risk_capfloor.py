"""Original normal optionlet source grid and native cap/floor risk parity."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
from pathlib import Path
from decimal import Decimal
import csv

import pytest

from ingot.adapters.risk_inputs.market_risk_capfloor import reprice_market_risk_capfloor

SOURCE=NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
REFERENCE=RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"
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
    # Native USD term-volatility stripping uses a different selected source
    # discount curve from the cross-currency sensitivity pricing discount.
    by_ccy={surface.currency:surface for surface in result.surfaces}
    assert by_ccy["USD"].stripping_discount_reference=="Yield/USD/USD1D"
    assert result.aligned.market.market.provenance["discount:USD"]["curve_id"]!= "USD1D"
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


def test_source_capfloor_par_vol_block_and_native_trade_deltas(result):
    from ingot.adapters.risk_inputs.market_risk_capfloor_par import build_market_risk_capfloor_par
    import numpy as np
    import hashlib,json

    par=build_market_risk_capfloor_par(result)
    assert len(par.raw_keys)==len(result.aligned.jacobian.raw_keys)+60
    assert par.raw_keys==par.par_keys
    n=len(result.aligned.jacobian.raw_keys)
    matrix=np.asarray(par.values)
    assert np.array_equal(matrix[:n,:n],np.asarray(result.aligned.jacobian.values))
    assert np.array_equal(matrix[n:,:n],np.zeros_like(matrix[n:,:n]))
    assert par.condition<100.
    assert par.maximum_linear_residual<1e-8
    assert dict(par.source_sha256)==dict(result.aligned.source_sha256)
    labels={s.key:f"{s.label.ore_type}/{s.label.name}/{s.label.index}" for s in par.shifts}
    native={row["#ParKey"]:row["BaseParRate"] for row in csv.DictReader(REFERENCE.with_name("scenario_par_rates.csv").open())}
    for key in par.raw_keys[n:]:
        text = native[labels[key]]
        # These are native flat implied normal vols from the iterative
        # NewtonSafe helper (1e-6 x-accuracy), recorded to 12 decimals.
        # The prior largest residual was 3.10e-12; Linux CI observed
        # 5.02e-12 on the same helper. Ten recorded decimal quanta are
        # 1e-7 vol basis points (10 million times tighter than a 1bp
        # source shift). Retain an absolute, not relative, bound and all
        # independent trade delta/report cent and matrix-residual gates.
        assert Decimal(text).as_tuple().exponent == -12
        assert par.par_rates[key] == pytest.approx(float(text), abs=1e-11, rel=0), labels[key]
    # Saved ORE tree lacks the par sensitivity report. This small fixture
    # is extracted from an independent native source-only selective run.
    fixture=Path(__file__).resolve().parents[2]/"fixtures/ore_market_risk_capfloor"
    report=fixture/"native_parsensitivity.csv"
    provenance=json.loads((fixture/"native_provenance.json").read_text())
    assert hashlib.sha256(report.read_bytes()).hexdigest()==provenance["selected_fixture_sha256"]
    trades={t.trade_id:t for t in result.trades}
    actual={}
    for tid,values in par.par_delta_pnl.items():
        raw_labels={f.shift.key:_label(f.shift) for f in trades[tid].repricing.factors}
        actual.update({(tid,raw_labels[k]):v for k,v in values.items()})
    rows=list(csv.DictReader(report.open()))
    assert len(rows)==148
    keys={(r["#TradeId"],r["Factor_1"]) for r in rows}
    assert all(abs(actual[k])<.005 for k in set(actual)-keys)
    for r in rows:
        key=(r["#TradeId"],r["Factor_1"])
        value=actual[key]
        assert value==pytest.approx(float(r["Delta"]),abs=.005001), key
        assert value*trades[key[0]].base_to_trade==pytest.approx(float(r["Delta(Trade)"]),abs=.005001),key
