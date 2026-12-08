"""Independent novel portfolio parity checks and explicit known gaps."""
from __future__ import annotations
import json
import os
import pytest
from .cases import (original_sources, _treasury, _funding, _options, _money_market, _stage,
                    _pair, _rows, _execute, _npv_compare, _matching_cells, FLOW_KEYS, FLOW_TOL)

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="new multi-currency portfolios require selective fresh native ORE comparison")

def test_treasury_three_currencies_and_two_forwards(original_sources, tmp_path):
    trades = _treasury(original_sources)
    a, b, run = _pair(tmp_path/"book", original_sources, "risk", trades, base="GBP")
    assert run.returncode == 0, run.stdout + run.stderr
    errors = _npv_compare(a, b, exclude=("Treasury-GBP",))
    # Full mixed forwards cashflow publication is not in the ordinary route.
    # Request the exact same three IRS alone rather than silently drop FX rows.
    a, b, run = _pair(tmp_path/"rates-only-cashflows", original_sources, "risk",
                      trades[:3], base="GBP", analytics=("npv", "cashflow"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert _npv_compare(a, b, exclude=("Treasury-GBP",)) == {k:v for k,v in errors.items() if k.startswith("Treasury")}
    actual, expected = _matching_cells(a,b,"flows.csv",FLOW_KEYS,FLOW_TOL,
        filter_row=lambda r: not (r["#TradeId"] == "Treasury-GBP" and r["LegNo"] == "1"))
    assert len(actual) == len(expected) == 86
    if abs(errors["Treasury-GBP"]) > 5.1e-7:
        # Preserve the precisely diagnosed gap, not a looser acceptance gate.
        from ingot.adapters.ore_input import read_request
        from ingot.adapters.ore_market_snapshot import load_market_snapshot
        from ingot.market.build import build_market_from_snapshot
        from ingot.market.contracts import compile_cashflow_specs
        from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
        from ingot.conventions.indices import make_index
        import QuantLib as ql
        request = read_request(a/"Input/ore.xml")
        snap = load_market_snapshot(request)
        market = build_market_from_snapshot(request, snap)
        index = make_index("GBP-LIBOR-6M", override=snap.index_overrides.get("GBP-LIBOR-6M"))
        assert index.fixingDays() == 0 and request.use_at_par_coupons_trades
        settings = ql.Settings.instance()
        old = settings.evaluationDate
        settings.evaluationDate = ql.Date.from_date(request.context.asof)
        try:
            curve = market.forwarding_curves["GBP-LIBOR-6M"]
            for spec in compile_cashflow_specs(request, index_overrides=snap.index_overrides):
                if spec.trade_id != "Treasury-GBP" or spec.leg_no != 1:
                    continue
                start, end, accrual = ql_ibor_coupon_projection_period(index,
                    ql.Date.from_date(spec.fixing_date), ql.Date.from_date(spec.accrual_end), fixing_days=2, at_par=True)
                rate = (curve.discount(start)/curve.discount(end)-1)/accrual
                assert abs(rate-float(expected[(spec.trade_id,"1",str(spec.cashflow_no))]["fixingValue"])) <= 5.1e-11
        finally:
            settings.evaluationDate = old
        assert errors["Treasury-GBP"] == pytest.approx(-415.897606, abs=1e-5)
        pytest.xfail("explicit coupon fixing lag differs from index lag: 10 GBP floating rows, £415.90 NPV")
    _matching_cells(a,b,"flows.csv",FLOW_KEYS,FLOW_TOL)


def test_treasury_inverse_spot_shock_does_not_move_disjoint_forward(original_sources, tmp_path):
    from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity
    from ingot.adapters.risk_inputs.ore_market import reprice_raw_request
    from ingot.ore_definitions import parse_sensitivity_xml
    from ingot.risk_factors import (OREFactorLabel, ORELayout, ORELayoutEntry, QuoteKey,
                                    RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
    a,b,run = _pair(tmp_path/"book", original_sources, "risk", _treasury(original_sources), base="GBP")
    assert run.returncode == 0, run.stdout + run.stderr
    key = RiskFactorKey("FX_SPOT", "GBP/EUR")
    quote = QuoteKey("FX/RATE/EUR/GBP")
    registry = RiskFactorRegistry((RiskFactorDefinition(key,"spot","quote_per_base","GBP","fx",quote),),
        (ORELayout("raw-v1",(ORELayoutEntry(OREFactorLabel("FXSpot","GBPEUR",0),key),)),))
    definitions = parse_sensitivity_xml("""<SensitivityAnalysis><FxSpots><FxSpot ccypair='GBPEUR'>
        <ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize><ShiftScheme>Central</ShiftScheme>
        </FxSpot></FxSpots></SensitivityAnalysis>""")
    shifts = resolve_sensitivity(definitions, registry,"raw-v1").shifts
    repriced = reprice_raw_request(a/"Input/ore.xml", shifts=shifts, registry=registry,
                                  layout_version="raw-v1", compute_gamma=True).result
    native = _rows(b,"npv.csv",("#TradeId",))
    totals = [sum(float(r["NPV(Base)"]) for r in native.values())]
    for direction, factor in (("up",1.01),("down",.99)):
        raw = _stage(original_sources,tmp_path/direction,"risk",_treasury(original_sources),base="GBP")
        qfile = raw.parent/"Input/market_20160205.txt"
        rows = qfile.read_text().splitlines()
        matched = 0
        for i,line in enumerate(rows):
            parts=line.split()
            if len(parts)==3 and parts[1]==quote.value:
                rows[i]=f"{parts[0]} {parts[1]} {float(parts[2])/factor:.17g}"
                matched += 1
        assert matched == 1
        qfile.write_text("\n".join(rows)+"\n")
        result = _execute(raw,native=True)
        assert result.returncode==0, result.stdout+result.stderr
        bumped = _rows(raw,"npv.csv",("#TradeId",))
        assert bumped.keys()==native.keys()
        for k in ("Hedge-EURUSD","Hedge-USDGBP","Treasury-USD","Treasury-GBP"):
            assert bumped[(k,)]["NPV(Base)"] == native[(k,)]["NPV(Base)"]
        totals.append(sum(float(r["NPV(Base)"]) for r in bumped.values()))
    base,up,down=totals
    delta,gamma=(up-down)/2,up+down-2*base
    candidate=repriced.factors[0]
    assert delta == pytest.approx(2102.0008065,abs=1e-6)
    assert gamma == pytest.approx(-42.040015,abs=2e-6)
    if abs(candidate.delta_pnl-delta)>3e-6 or abs(candidate.gamma_pnl-gamma)>5e-6:
        assert candidate.delta_pnl == pytest.approx(-11835.82488249,abs=1e-6)
        assert candidate.gamma_pnl == pytest.approx(236.71649765,abs=1e-6)
        pytest.xfail("direct forward FX pair is pruned; disjoint EURUSD forward incorrectly responds to EURGBP quote")
    assert candidate.delta_pnl == pytest.approx(delta,abs=3e-6)
    assert candidate.gamma_pnl == pytest.approx(gamma,abs=5e-6)


def test_new_reset_and_nonreset_funding_xva(original_sources,tmp_path):
    a,b,run=_pair(tmp_path,original_sources,"ccs",_funding(original_sources),
        analytics=("npv","cashflow","simulation","xva"),seed=137)
    assert run.returncode==0,run.stdout+run.stderr
    assert _rows(a,"npv.csv",("#TradeId",)) == _rows(b,"npv.csv",("#TradeId",))
    flows,_=_matching_cells(a,b,"flows.csv",FLOW_KEYS,{**FLOW_TOL,"fixingValue":1.4e-9,
        "PresentValue":1.8e-7,"PresentValue(Base)":1.6e-7})
    assert len(flows)==58
    for filename,count in (("rawcube.csv",30978),("netcube.csv",15489)):
        keys=("#Id","DateIndex","Sample","Depth")
        actual,_=_matching_cells(a,b,filename,keys,{"Value":.004001})
        assert len(actual)==count
    for filename in ("exposure_nettingset_CPTY_A.csv","exposure_trade_Funding-Reset.csv",
                     "exposure_trade_Funding-NonReset.csv"):
        # Native trade profiles round to integer units; net to cents.
        tol=1.000001 if "trade" in filename else .010001
        rows,_=_matching_cells(a,b,filename,("Date",),{k:tol for k in ("EPE","ENE","PFE",
            "ExpectedCollateral","TimeWeightedBaselEPE","TimeWeightedBaselEEPE")})
        assert len(rows)==243
    xva=_rows(a,"xva.csv",("#TradeId","NettingSetId"))
    assert xva == _rows(b,"xva.csv",("#TradeId","NettingSetId"))
    assert xva[("","CPTY_A")]["CVA"]=="15199.59"
    assert json.loads((a/"Output/ingot_original_report_manifest.json").read_text())["complete"]


def _assert_named_scope_gap(a,b,run,reason):
    if run.returncode:
        assert run.returncode==255 and reason in run.stdout+run.stderr
        # Fail closed: no plausible-looking stale NPV report from incomplete book.
        assert not (a/"Output/npv.csv").exists()
        manifest=a/"Output/ingot_original_report_manifest.json"
        if manifest.exists():
            receipt=json.loads(manifest.read_text())
            assert receipt["complete"] is False and receipt["computed_report_files"] == []
        pytest.xfail(reason)
    _npv_compare(a,b)


def test_funding_with_local_irs_hedge(original_sources,tmp_path):
    eur=_treasury(original_sources)[0]
    eur.set("id","Funding-EUR-Hedge")
    a,b,run=_pair(tmp_path,original_sources,"ccs",(*_funding(original_sources),eur),
        analytics=("npv","cashflow","simulation","xva"),seed=137)
    _assert_named_scope_gap(a,b,run,"only initial/final source principal exchanges are supported")
    # Once supported, require complete exposure and XVA as well, not just NPV.
    assert _rows(a,"xva.csv",("#TradeId","NettingSetId")) == _rows(b,"xva.csv",("#TradeId","NettingSetId"))


def test_capfloor_and_foreign_swap_book(original_sources,tmp_path):
    a,b,run=_pair(tmp_path,original_sources,"risk",_options(original_sources),
                   base="EUR",analytics=("npv","cashflow"))
    _assert_named_scope_gap(a,b,run,"cap/floor config must explicitly select OptionletVolatilities")
    _matching_cells(a,b,"flows.csv",FLOW_KEYS,FLOW_TOL)


def test_short_dated_fra_and_usd_ois_two_nettings(original_sources,tmp_path):
    a,b,run=_pair(tmp_path,original_sources,"fra",_money_market(original_sources),
                   analytics=("npv","cashflow","simulation","xva"),seed=271)
    _assert_named_scope_gap(a,b,run,"only the unchanged Exposure FRA entrypoint is supported")
    assert _rows(a,"xva.csv",("#TradeId","NettingSetId")) == _rows(b,"xva.csv",("#TradeId","NettingSetId"))
