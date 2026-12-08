"""Economically modified genuine source book, compared with fresh native ORE."""
from copy import deepcopy
from pathlib import Path
import csv
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_capfloor_vol import capfloor_calibration_specs
from ingot.capfloor import strip_normal_optionlets
from ingot.engine import run
from ingot.errors import UnsupportedInputError

FIXTURES=Path(__file__).resolve().parents[1]/"fixtures"


def _stage(tmp_path, *, base="GBP", swaps_only=False):
    """Keep actual shared market quotes/conventions; change valid trade terms."""
    examples=tmp_path/"Examples"
    shared=examples/"Input"
    shutil.copytree(FIXTURES/"ore_mpor_predecessor/Examples/Input",shared)
    folder=examples/"RegionalBook/Input";folder.mkdir(parents=True)
    source=FIXTURES/"ore_market_risk_credit"
    shutil.copyfile(source/"pricingengine.xml",folder/"pricingengine.xml")
    tree=ET.parse(source/"ore_sensi.xml")
    root=tree.getroot()
    for name,value in (("portfolioFile","regional_book.xml"),("outputPath","Output"),
                       ("marketConfigFile","../../Input/todaysmarket.xml")):
        root.find(f"Setup/Parameter[@name='{name}']").text=value
    for item in root.findall("Markets/Parameter"):
        item.text="collateral_inccy"  # original shared source role, not xois_eur
    for item in root.findall("Analytics/Analytic"):
        kind=item.get("type")
        item.find("Parameter[@name='active']").text="Y" if (
            kind=="npv" or (kind=="cashflow" and swaps_only)) else "N"
        if kind=="npv":
            item.find("Parameter[@name='baseCurrency']").text=base
    entrypoint=folder/"regional_pricing.xml";tree.write(entrypoint)
    portfolio=ET.parse(source/"portfolio_parsensi.xml").getroot()
    swap=deepcopy(portfolio.find("Trade[@id='SWAP_USD']"))
    swap.set("id","Rates-book-A")
    swap.find("Envelope/CounterParty").text="CPTY_B"
    swap.find("Envelope/NettingSetId").text="CPTY_B"
    for notional in swap.findall(".//Notional"):
        notional.text=str(float(notional.text)*1.37)
    swap.find("SwapData/LegData/FixedLegData/Rates/Rate").text="0.018805"
    book=ET.Element("Portfolio");book.append(swap)
    if not swaps_only:
        forward=deepcopy(portfolio.find("Trade[@id='FXFWD_EURUSD_10Y']"))
        forward.set("id","FX-book-A")
        forward.find("Envelope/CounterParty").text="CPTY_C"
        forward.find("Envelope/NettingSetId").text="CPTY_C"
        data=forward.find("FxForwardData")
        for name,value in (("BoughtCurrency","GBP"),("BoughtAmount","1750000"),
                           ("SoldCurrency","USD"),("SoldAmount","2500000")):
            data.find(name).text=value
        reverse=deepcopy(forward);reverse.set("id","FX-book-B")
        data=reverse.find("FxForwardData")
        for name,value in (("BoughtCurrency","USD"),("BoughtAmount","2500000"),
                           ("SoldCurrency","GBP"),("SoldAmount","1750000")):
            data.find(name).text=value
        book.extend((forward,reverse))
    ET.ElementTree(book).write(folder/"regional_book.xml")
    return entrypoint,shared


@pytest.mark.parametrize("base,swap_base,fx_base",[
    ("GBP",185584.474280,8484.782039),
    ("USD",258817.997006,11832.963403),
])
def test_renamed_regional_book_matches_fresh_native_in_two_reporting_currencies(tmp_path,base,swap_base,fx_base):
    entrypoint,_=_stage(tmp_path,base=base)
    request=read_request(entrypoint)
    snapshot=load_market_snapshot(request)
    # These actual source role curves are sufficient. Unused CHF/JPY and
    # unrelated indices must not be bootstrapped for the ordinary book.
    assert dict(snapshot.currency_discount_curves)=={"GBP":"GBP1D","USD":"USD1D"}
    assert dict(snapshot.index_forward_curves)=={"USD-LIBOR-3M":"USD3M"}
    assert set(snapshot.curve_specs)=={"GBP1D","USD1D","USD3M"}
    assert set(snapshot.fx_spots)=={("GBP","USD")}
    assert snapshot.selected_market_role.selected_configuration=="collateral_inccy"
    result=run(entrypoint)
    vals={v.trade_id:v for v in result.valuations}
    assert vals["Rates-book-A"].npv_local==pytest.approx(258817.997006,abs=1e-6)
    assert vals["Rates-book-A"].npv_base==pytest.approx(swap_base,abs=1e-6)
    assert vals["Rates-book-A"].notional==pytest.approx(13_700_000,abs=1e-8)
    assert vals["Rates-book-A"].npv_currency=="USD"
    assert vals["FX-book-A"].npv_base==pytest.approx(fx_base,abs=1e-6)
    assert vals["FX-book-B"].npv_base==pytest.approx(-fx_base,abs=1e-6)
    assert vals["FX-book-A"].npv_currency=="USD" and vals["FX-book-B"].npv_currency=="GBP"
    with (request.output_dir/"npv.csv").open() as stream:
        rows={r["#TradeId"]:r for r in csv.DictReader(stream)}
    assert rows["Rates-book-A"]["CounterParty"]==rows["Rates-book-A"]["NettingSet"]=="CPTY_B"
    assert rows["FX-book-A"]["CounterParty"]=="CPTY_C"
    assert rows["Rates-book-A"]["BaseCurrency"]==base


def test_nonbase_swap_cashflow_reports_keep_local_and_translated_values(tmp_path):
    entrypoint,_=_stage(tmp_path,swaps_only=True)
    result=run(entrypoint)
    vals=result.valuations[0]
    conversion=vals.notional_base/vals.notional
    assert vals.npv_local==pytest.approx(258817.997006,abs=1e-6)
    assert vals.npv_base==pytest.approx(185584.474280,abs=1e-6)
    assert len(result.cashflows)==60
    assert {f.flow.currency for f in result.cashflows}=={"USD"}
    assert sum(f.present_value for f in result.cashflows)==pytest.approx(vals.npv_local)
    assert sum(f.present_value_base for f in result.cashflows)==pytest.approx(vals.npv_base)
    assert all(f.present_value_base==pytest.approx(f.present_value*conversion)
               for f in result.cashflows)
    report=entrypoint.parent.parent/"Output/flows.csv"
    with report.open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==60
    for row in rows:
        assert row["Currency"]=="USD" and row["BaseCurrency"]=="GBP"
        assert float(row["FXRate(Local-Base)"])==pytest.approx(conversion)
        assert float(row["PresentValue(Base)"])==pytest.approx(float(row["PresentValue"])*conversion)


@pytest.mark.parametrize("missing",["projection","spot"])
def test_valid_foreign_reporting_book_fails_closed_when_bound_dependency_removed(tmp_path,missing):
    entrypoint,shared=_stage(tmp_path,swaps_only=True)
    path=shared/"todaysmarket.xml";tree=ET.parse(path);root=tree.getroot()
    if missing=="projection":
        section=root.find("IndexForwardingCurves[@id='default']")
        section.remove(section.find("Index[@name='USD-LIBOR-3M']"))
        error="no forwarding curve for required index USD-LIBOR-3M"
    else:
        section=root.find("FxSpots[@id='default']")
        section.remove(section.find("FxSpot[@pair='GBPUSD']"))
        error="no direct or inverse FX spot"
    tree.write(path)
    with pytest.raises(UnsupportedInputError,match=error):
        run(entrypoint)
    assert not (entrypoint.parent.parent/"Output").exists()


def test_capfloor_snapshot_retains_only_selected_normal_vol_grid(tmp_path):
    folder=tmp_path/"Input"
    shutil.copytree(FIXTURES/"eur_cap_floor/Input",folder)
    request=read_request(folder/"ore.xml")
    raw=request.market_data_file
    original=raw.read_text()
    # Unused expiry, strike, tenor and currency must not contaminate stripping.
    raw.write_text(original+"\n20160205 CAPFLOOR/RATE_NVOL/EUR/3Y/6M/0/0/0.01 0.99\n"
                  "20160205 CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0/0/0.04 0.99\n"
                  "20160205 CAPFLOOR/RATE_NVOL/EUR/1Y/3M/0/0/0.01 0.99\n"
                  "20160205 CAPFLOOR/RATE_NVOL/USD/1Y/6M/0/0/0.01 0.99\n")
    snapshot=load_market_snapshot(request)
    assert len([key for key in snapshot.quote_values if key.startswith("CAPFLOOR/")])==9
    market=build_source_bound_market(request,snapshot)
    spec=capfloor_calibration_specs(request)["EUR-EURIBOR-6M"]
    surface=strip_normal_optionlets(snapshot,market,spec).surface("EUR-EURIBOR-6M")
    assert len(surface.term_expiry_dates)==3
    raw.write_text("\n".join(line for line in original.splitlines()
                   if "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0/0/0.01" not in line)+"\n")
    with pytest.raises(UnsupportedInputError,match="missing configured normal cap/floor quotes"):
        load_market_snapshot(request)


def _mixed_foreign_fx_risk(tmp_path):
    """Real source GBP reporting: USD swap, separate EUR/GBP forward and FX node."""
    from ingot.adapters.risk_inputs.ore_sensitivity import resolve_sensitivity
    from ingot.ore_definitions import parse_sensitivity_xml
    from ingot.risk_factors import (OREFactorLabel, ORELayout, ORELayoutEntry, QuoteKey,
                                    RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)

    entrypoint, shared = _stage(tmp_path, base="GBP")
    file = entrypoint.parent / "regional_book.xml"
    book = ET.parse(file)
    forward = book.getroot().find("Trade[@id='FX-book-A']/FxForwardData")
    for name, value in (("BoughtCurrency", "EUR"), ("BoughtAmount", "1750000"),
                        ("SoldCurrency", "GBP"), ("SoldAmount", "1300000")):
        forward.find(name).text = value
    book.getroot().remove(book.getroot().find("Trade[@id='FX-book-B']"))
    book.write(file)
    key = RiskFactorKey("FX_SPOT", "GBP/EUR")
    quote_id = "FX/RATE/EUR/GBP"  # source's inverse node orientation
    registry = RiskFactorRegistry((RiskFactorDefinition(
        key, "spot", "quote_per_base", "GBP", "fx", QuoteKey(quote_id)),),
        (ORELayout("raw-v1", (ORELayoutEntry(OREFactorLabel("FXSpot", "GBPEUR", 0), key),)),))
    definitions = parse_sensitivity_xml("""<SensitivityAnalysis><FxSpots>
        <FxSpot ccypair="GBPEUR"><ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
        <ShiftScheme>Central</ShiftScheme></FxSpot></FxSpots></SensitivityAnalysis>""")
    shifts = resolve_sensitivity(definitions, registry, "raw-v1").shifts
    return entrypoint, shared, registry, shifts


def test_fx_risk_view_retains_foreign_swap_conversion_unrelated_to_shifted_pair(tmp_path):
    from dataclasses import replace
    from ingot.adapters.risk_inputs.ore_fx_risk_market import load_fx_risk_market_snapshot
    from ingot.adapters.risk_inputs.ore_market import reprice_raw_request
    from ingot.market import compile_cashflow_specs, evaluate_cashflows
    from ingot.market.build import build_market_from_snapshot
    from ingot.pricing import price

    entrypoint, _, registry, shifts = _mixed_foreign_fx_risk(tmp_path)
    request = read_request(entrypoint)
    snapshot = load_market_snapshot(request, risk_factor_keys=(shifts[0].key,))
    assert set(snapshot.fx_spots) == {("EUR", "GBP"), ("GBP", "USD")}
    result = reprice_raw_request(entrypoint, shifts=shifts, registry=registry,
                                 layout_version="raw-v1", compute_gamma=True)
    risk, bindings = load_fx_risk_market_snapshot(entrypoint, request, snapshot, shifts)
    assert set(risk.fx_spots) == set(snapshot.fx_spots)
    assert risk.fx_spots[("GBP", "USD")] == snapshot.fx_spots[("GBP", "USD")]
    assert risk.fx_spot_references[("GBP", "USD")] == "FX/GBP/USD"
    assert risk.fx_spot_conventions[("GBP", "USD")] == snapshot.fx_spot_conventions[("GBP", "USD")]
    binding = bindings[shifts[0].key]
    source_id = binding.source_key.value
    node = binding.node_value_from_source(snapshot.quote_values[source_id])
    factor = result.result.factors[0]

    def independently_price(value):
        raw = {**snapshot.quote_values, source_id: value}
        spots = {pair: raw[f"FX/RATE/{pair[0]}/{pair[1]}"] for pair in snapshot.fx_spots}
        market = build_market_from_snapshot(request, replace(snapshot, quote_values=raw, fx_spots=spots))
        flows = evaluate_cashflows(request, compile_cashflow_specs(request), market)
        return price(request.context, request.portfolio, flows, market).npvs

    base = independently_price(binding.source_value_from_node(node))
    up = independently_price(binding.source_value_from_node(node + factor.actual_shift))
    down = independently_price(binding.source_value_from_node(node - factor.actual_shift))
    # USD swap's own GBP conversion is unchanged by a disjoint EUR/GBP node.
    assert up["Rates-book-A"] == pytest.approx(base["Rates-book-A"], abs=1e-9)
    assert down["Rates-book-A"] == pytest.approx(base["Rates-book-A"], abs=1e-9)
    assert base["Rates-book-A"] == pytest.approx(185584.474280, abs=1e-6)
    assert result.result.base_npv == pytest.approx(sum(base.values()), abs=1e-8)
    scale = factor.target_shift / factor.actual_shift
    assert factor.delta_pnl != 0.0
    assert factor.delta_pnl == pytest.approx((sum(up.values()) - sum(down.values())) / 2 * scale, abs=1e-8)
    assert factor.gamma_pnl == pytest.approx((sum(up.values()) - 2 * sum(base.values()) + sum(down.values())) * scale**2, abs=1e-8)
    # Independent native ORE ordinary repricings of the same three raw
    # quote states (base, inverse node +1%, inverse node -1%).
    assert result.result.base_npv == pytest.approx(382524.910435, rel=0, abs=1e-6)
    assert factor.delta_pnl == pytest.approx(-13641.192666, rel=0, abs=1e-6)
    assert factor.gamma_pnl == pytest.approx(272.823852, rel=0, abs=2e-6)


def test_fx_risk_rejects_missing_foreign_swap_conversion_in_selected_sensitivity_role(tmp_path):
    from ingot.adapters.risk_inputs.ore_market import reprice_raw_request
    from ingot.sensitivity.types import UnsupportedSensitivityError

    entrypoint, shared, registry, shifts = _mixed_foreign_fx_risk(tmp_path)
    path = shared / "todaysmarket.xml"
    tree = ET.parse(path)
    root = tree.getroot()
    source_spots = root.find("FxSpots[@id='default']")
    pricing_spots = deepcopy(source_spots); pricing_spots.set("id", "pricing-regional")
    root.append(pricing_spots)
    source_spots.remove(source_spots.find("FxSpot[@pair='GBPUSD']"))
    selected = root.find("Configuration[@id='collateral_inccy']")
    ET.SubElement(selected, "FxSpotsId").text = "pricing-regional"
    risk = deepcopy(selected);risk.set("id", "risk-regional")
    risk.find("FxSpotsId").text = "default"
    root.append(risk);tree.write(path)
    tree = ET.parse(entrypoint)
    selector = tree.getroot().find("Markets/Parameter[@name='sensitivity']")
    if selector is None:
        selector = ET.SubElement(tree.getroot().find("Markets"), "Parameter", name="sensitivity")
    selector.text = "risk-regional"
    tree.write(entrypoint)
    request = read_request(entrypoint)
    # Ordinary market remains complete; raw FX quote is present but is NOT
    # selected under the risk role, so no pricing-role fallback is permitted.
    snapshot = load_market_snapshot(request)
    assert ("GBP", "USD") in snapshot.fx_spots
    assert "FX/RATE/GBP/USD" in snapshot.quote_values
    with pytest.raises(UnsupportedSensitivityError, match="sensitivity market lacks an FX conversion spot for USD"):
        reprice_raw_request(entrypoint, shifts=shifts, registry=registry,
                            layout_version="raw-v1", compute_gamma=True)
