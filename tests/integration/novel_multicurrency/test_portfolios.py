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
    errors = _npv_compare(a, b)
    # Full mixed forwards cashflow publication is not in the ordinary route.
    # Request the exact same three IRS alone rather than silently drop FX rows.
    a, b, run = _pair(tmp_path/"rates-only-cashflows", original_sources, "risk",
                      trades[:3], base="GBP", analytics=("npv", "cashflow"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert _npv_compare(a, b) == {k:v for k,v in errors.items() if k.startswith("Treasury")}
    actual, expected = _matching_cells(a,b,"flows.csv",FLOW_KEYS,FLOW_TOL)
    assert len(actual) == len(expected) == 86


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
    assert delta == pytest.approx(2102.0008065,rel=0,abs=1e-6)
    assert gamma == pytest.approx(-42.040015,rel=0,abs=2e-6)
    assert repriced.base_npv == pytest.approx(base,rel=0,abs=3e-6)
    assert candidate.delta_pnl == pytest.approx(delta,rel=0,abs=3e-6)
    assert candidate.gamma_pnl == pytest.approx(gamma,rel=0,abs=5e-6)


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
    assert run.returncode == 0, run.stdout + run.stderr
    assert _rows(a,"npv.csv",("#TradeId",)) == _rows(b,"npv.csv",("#TradeId",))
    flows,_ = _matching_cells(a,b,"flows.csv",FLOW_KEYS,{**FLOW_TOL,"fixingValue":1.4e-9,
        "PresentValue":1.8e-7,"PresentValue(Base)":1.6e-7})
    assert len(flows) == 76
    hedge_flows = [row for row in flows.values() if row["#TradeId"] == "Funding-EUR-Hedge"]
    assert len(hedge_flows) == 18
    assert all(row["FlowType"] != "Notional" for row in hedge_flows)
    additional,_ = _matching_cells(a,b,"additional_results.csv",("#TradeId","ResultId"),
                                   {"ResultValue":5e-7})
    assert len(additional) == 95
    for filename,count,tol in (("rawcube.csv",46467,.004001),("netcube.csv",15489,.015601)):
        actual,_ = _matching_cells(a,b,filename,("#Id","DateIndex","Sample","Depth"),{"Value":tol})
        assert len(actual) == count
    # Every local hedge path exposure equals the native row, and all mixed
    # netting/CCS exposures reconcile at native float storage precision.
    assert _rows(a,"exposure_trade_Funding-EUR-Hedge.csv",("Date",)) == _rows(
        b,"exposure_trade_Funding-EUR-Hedge.csv",("Date",))
    for filename in ("exposure_nettingset_CPTY_A.csv","exposure_trade_Funding-Reset.csv",
                     "exposure_trade_Funding-NonReset.csv"):
        tol = 1.000001 if "trade" in filename else .010001
        rows,_ = _matching_cells(a,b,filename,("Date",),{key:tol for key in (
            "ENE","EPE","PFE","ExpectedCollateral","TimeWeightedBaselEPE","TimeWeightedBaselEEPE")})
        assert len(rows) == 243
    xva = _rows(a,"xva.csv",("#TradeId","NettingSetId"))
    assert xva == _rows(b,"xva.csv",("#TradeId","NettingSetId"))
    assert xva[("","CPTY_A")]["CVA"] == "15158.42"
    assert xva[("Funding-EUR-Hedge","CPTY_A")]["CVA"] == "2723.94"
    assert json.loads((a/"Output/ingot_original_report_manifest.json").read_text())["complete"]



@pytest.mark.parametrize("base", ("EUR", "GBP"))
def test_capfloor_and_foreign_swap_book(original_sources,tmp_path,base):
    a,b,run=_pair(tmp_path,original_sources,"risk",_options(original_sources),
                   base=base,analytics=("npv","cashflow"))
    assert run.returncode==0,run.stdout+run.stderr
    _npv_compare(a,b)
    # Native reports ten decimal places for rates/vols/strikes, whereas the
    # ordinary report retains significant digits. Sub-micro-unit PV residuals
    # from the independently stripped cubic surface are explicitly bounded.
    flows,_=_matching_cells(a,b,"flows.csv",FLOW_KEYS,{**FLOW_TOL,
        "CapStrike":5.1e-11,"FloorStrike":5.1e-11,
        "CapVolatility":5.1e-11,"FloorVolatility":5.1e-11,
        "PresentValue":2e-7,"PresentValue(Base)":2e-7})
    assert len(flows)==70
    # An absent today's raw fixing is forecast from the selected forward
    # curve with zero option time value. Short option notionals are signed.
    first=flows[("Options-Floor","0","1")]
    assert first["FlowType"]=="Interest"
    assert float(first["fixingValue"])==pytest.approx(.000246,abs=5.1e-11)
    assert first["FloorVolatility"]=="#N/A"
    assert float(first["Notional"])==-1_850_000
    if base=="GBP":
        assert float(first["FXRate(Local-Base)"])!=1.0
        assert float(first["PresentValue(Base)"])==pytest.approx(
            float(first["PresentValue"])*float(first["FXRate(Local-Base)"]),abs=1e-8)


def test_short_dated_fra_and_usd_ois_two_nettings(original_sources,tmp_path):
    a,b,run=_pair(tmp_path,original_sources,"fra",_money_market(original_sources),
                   analytics=("npv","cashflow","simulation","xva"),seed=271)
    assert run.returncode==0, run.stdout+run.stderr
    _npv_compare(a,b)
    flows,_=_matching_cells(a,b,"flows.csv",FLOW_KEYS,FLOW_TOL)
    assert len(flows)==25
    assert _rows(a,"xva.csv",("#TradeId","NettingSetId")) == _rows(b,"xva.csv",("#TradeId","NettingSetId"))
    for trade in ("MoneyMarket-FRA","MoneyMarket-USD-OIS"):
        rows,_=_matching_cells(a,b,f"exposure_trade_{trade}.csv",("#TradeId","Date"),{"PFE":.010001})
        assert len(rows)==82
    for net in ("CPTY_A","CPTY_B"):
        rows,_=_matching_cells(a,b,f"exposure_nettingset_{net}.csv",("#NettingSet","Date"),{"PFE":.010001})
        assert len(rows)==82
    # ORE builds may serialize the .gz destination as plain text; compare
    # the complete keyed sparse float32 cube, not its container encoding.
    import csv,gzip
    def cube(case):
        raw=(case/"Output/cube.csv.gz").read_bytes()
        if raw[:2]==b"\x1f\x8b":raw=gzip.decompress(raw)
        rows=list(csv.DictReader(line for line in raw.decode().splitlines() if not line.startswith("# ")))
        result={tuple(row[k] for k in ("#id","date","sample","depth")):float(row["value"]) for row in rows}
        assert len(result)==len(rows)
        return result
    aa,bb=cube(a),cube(b)
    assert aa.keys()==bb.keys() and len(aa)==1154
    # Every serialized mark matches the fresh pinned source stream, not
    # merely aggregate CVA. Static credit is deflated once by common route.
    assert aa==bb
    assert json.loads((a/"Output/ingot_original_report_manifest.json").read_text())["complete"]
