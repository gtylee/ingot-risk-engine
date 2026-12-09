"""Raw-only cap/floor branches and ORE C++ numerical receipts (Dec 2026)."""
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.ore_capfloor_vol import capfloor_calibration_specs
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.capfloor import CapFloorCalibrationSpec, strip_normal_optionlets
from ingot.conventions.indices import make_index
from ingot.engine import run
from ingot.errors import UnsupportedInputError

FIXTURE = Path(__file__).parents[1] / "fixtures/eur_cap_floor/Input"


def staged(tmp_path):
    copytree(FIXTURE, tmp_path / "Input")
    return read_request(tmp_path / "Input/ore.xml")


def mutate(request, name, value):
    tree = ET.parse(request.curve_config_file)
    node = tree.find("./CapFloorVolatilities/CapFloorVolatility")
    child = node.find(name)
    if child is None:
        child = ET.SubElement(node, name)
    child.text = value
    tree.write(request.curve_config_file)


@pytest.mark.parametrize("field,value,expected", [
    ("InputType", "Unrecognised", "InputType"),
    ("OutputVolatilityType", "Unrecognised", "OutputVolatilityType"),
    ("Extrapolation", "Unsupported", "Extrapolation"),
    ("TimeInterpolation", "Cubic", "linear"),
    ("StrikeInterpolation", "CubicFlat", "linear"),
    ("OptionalQuotes", "true", "sparse"),
    ("SettlementDays", "2", "settlement-day"),
    ("RateComputationPeriod", "3M", "overnight"),
    ("ONCapSettlementDays", "2", "overnight"),
    ("ModelShift", "nan", "ModelShift"),
    ("OutputShift", "-.01", "OutputShift"),
    ("Index", "EUR-EURIBOR-3M", "Index"),
])
def test_unsupported_source_modes_fail_before_loading_or_pricing(tmp_path,field,value,expected):
    request = staged(tmp_path)
    mutate(request, field, value)
    with pytest.raises(UnsupportedInputError, match=expected):
        load_market_snapshot(request)
    with pytest.raises(UnsupportedInputError, match=expected):
        capfloor_calibration_specs(request)
    assert not (tmp_path/"Output").exists()


def _read_surface(request):
    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request,snapshot)
    spec = capfloor_calibration_specs(request)["EUR-EURIBOR-6M"]
    surface = strip_normal_optionlets(snapshot,market,spec).surface(spec.index)
    return snapshot, market, spec, surface


def _npvs(request):
    import csv
    entrypoint = request.curve_config_file.parent/"ore.xml"
    run(entrypoint)
    with (entrypoint.parent.parent/"Output/npv.csv").open() as stream:
        return tuple(float(row["NPV"]) for row in csv.DictReader(stream))


def test_direct_optionlet_input_honours_modern_index_fixing_geometry_and_quote_nodes(tmp_path):
    request = staged(tmp_path)
    mutate(request,"InputType","OptionletVolatilities")
    # ORE ignores InterpolateOn when the actual input type is optionlet vols.
    mutate(request,"InterpolateOn","TermVolatilities")
    tree=ET.parse(request.curve_config_file)
    tree.find("./CapFloorVolatilities/CapFloorVolatility/IborIndex").tag="Index"
    tree.write(request.curve_config_file)
    snapshot,market,spec,surface = _read_surface(request)
    assert spec.input_type=="OptionletVolatilities"
    assert spec.interpolate_on=="OptionletVolatilities"
    assert len(surface.fixing_dates)==3
    previous=ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate=ql.Date.from_date(snapshot.asof)
        index=make_index(spec.index,forwarding_curve=market.forwarding_curves[spec.index])
        for i,expiry in enumerate(("1Y","2Y","5Y")):
            # Native ORE populateFixingDates: last coupon of a default cap.
            dummy=ql.MakeCapFloor(ql.CapFloor.Cap,ql.Period(expiry),index,.04)
            fixing=ql.as_floating_rate_coupon(dummy.floatingLeg()[-1]).fixingDate().to_date()
            assert surface.fixing_dates[i]==fixing
            for strike in (.01,.02,.03):
                key=f"CAPFLOOR/RATE_NVOL/EUR/{expiry}/6M/0/0/{strike:g}"
                assert surface.volatility(fixing,strike)==snapshot.quote_values[key]
    finally:
        ql.Settings.instance().evaluationDate=previous
    # Independent fresh native CLI reported these two raw-input values.
    np.testing.assert_allclose(_npvs(request),(54575.319657,34203.848471),rtol=0.,atol=5.1e-7)


@pytest.mark.parametrize("mode,tag,expected", [
    ("Lognormal","RATE_LNVOL",(45764.260044,14848.289918)),
    ("ShiftedLognormal","RATE_SLNVOL",(116622.348433,69929.635973)),
])
def test_lognormal_term_quotes_strip_to_normal_against_native(tmp_path,mode,tag,expected):
    request=staged(tmp_path)
    mutate(request,"VolatilityType",mode)
    mutate(request,"OutputVolatilityType","Normal")
    rows=[]
    for line in request.market_data_file.read_text().splitlines():
        if "CAPFLOOR/RATE_NVOL" in line:
            fields=line.split()
            fields[1]=fields[1].replace("RATE_NVOL",tag)
            fields[2]=str(float(fields[2])*40.)
            line=" ".join(fields)
        rows.append(line)
    if mode=="ShiftedLognormal":
        rows.append("20160205 CAPFLOOR/SHIFT/EUR/6M 0.02")
    request.market_data_file.write_text("\n".join(rows)+"\n")
    snapshot,_,spec,surface=_read_surface(request)
    assert spec.volatility_type==mode and spec.output_volatility_type=="Normal"
    assert all(tag in q for row in surface.term_quote_ids for _,q in row)
    assert 0<max(v for row in surface.volatilities for v in row)<.1
    np.testing.assert_allclose(_npvs(request),expected,rtol=0.,atol=5.1e-7)
    if mode=="ShiftedLognormal":
        assert "CAPFLOOR/SHIFT/EUR/6M" in surface.provenance
        assert "CAPFLOOR/SHIFT/EUR/6M" in surface.source_quote_ids(surface.fixing_dates[0],.02)
        request.market_data_file.write_text("\n".join(rows[:-1])+"\n")
        with pytest.raises(UnsupportedInputError,match="missing configured"):
            load_market_snapshot(request)


def test_optionlet_source_linear_flat_policies_do_not_silently_alias(tmp_path):
    request=staged(tmp_path)
    mutate(request,"InputType","OptionletVolatilities")
    _,_,_,linear=_read_surface(request)
    mutate(request,"TimeInterpolation","LinearFlat")
    mutate(request,"StrikeInterpolation","LinearFlat")
    _,_,_,flat=_read_surface(request)
    assert flat.allow_extrapolation  # native final adapter enables extrapolation
    last=linear.fixing_dates[-1]
    before=linear.fixing_dates[0]
    assert linear.volatility(last,.04)!=flat.volatility(last,.04)
    assert flat.volatility(last,.04)==flat.volatilities[-1][-1]
    from datetime import timedelta
    near=before-timedelta(days=80)
    assert linear.volatility(near,.02)!=flat.volatility(near,.02)
    assert flat.volatility(near,.02)==flat.volatilities[0][1]
    with pytest.raises(UnsupportedInputError,match="precedes surface reference"):
        flat.volatility(before-timedelta(days=400),.02)




def test_non_eur_direct_optionlet_source_has_native_index_fixing_geometry():
    from datetime import date
    asof=date(2024,2,29)
    qd=ql.Date.from_date(asof)
    curve=ql.FlatForward(qd,.035,ql.Actual365Fixed())
    curve.enableExtrapolation()
    index_name="GBP-LIBOR-3M"
    quotes={f"CAPFLOOR/RATE_NVOL/GBP/{e}/3M/0/0/{k:g}":.007+i*.001+j*.002
            for i,e in enumerate(("1Y","2Y","3Y")) for j,k in enumerate((.02,.04))}
    snapshot=SimpleNamespace(asof=asof,quote_values=quotes)
    market=SimpleNamespace(asof=asof,discount_curves={"GBP":curve},forwarding_curves={index_name:curve})
    spec=CapFloorCalibrationSpec(index_name,"test-source","3M","UK","Following","A365F",
                                  input_type="OptionletVolatilities",allow_extrapolation=True)
    surface=strip_normal_optionlets(snapshot,market,spec).surface(index_name)
    assert surface.strikes==((.02,.04),)*3
    assert surface.volatilities[0]==(.007,.009000000000000001)
    assert len(surface.fixing_dates)==3
    previous=ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate=qd
        index=make_index(index_name,forwarding_curve=curve)
        for expiry,fixing in zip(("1Y","2Y","3Y"),surface.fixing_dates,strict=True):
            dummy=ql.MakeCapFloor(ql.CapFloor.Cap,ql.Period(expiry),index,.04)
            assert ql.as_floating_rate_coupon(dummy.floatingLeg()[-1]).fixingDate()==ql.Date.from_date(fixing)
    finally:
        ql.Settings.instance().evaluationDate=previous


def _stage_gbp_direct(tmp_path):
    root=tmp_path/"Input"
    copytree(FIXTURE,root)
    for name in ("curveconfig.xml","todaysmarket.xml","portfolio_swap.xml","ore.xml","market_20160205_flat.txt"):
        path=root/name
        raw=path.read_text().replace("EUR-ZERO-CONVENTIONS-TENOR-BASED","GBP-CAPFLOOR-TEST-ZERO")
        raw=raw.replace("EUR-EURIBOR-6M","GBP-LIBOR-6M").replace("EUR-EONIA","GBP-SONIA")
        path.write_text(raw.replace("EUR","GBP").replace("TARGET","UK"))
    path=root/"conventions.xml"
    tree=ET.parse(path)
    orig=next(n for n in tree.findall("Zero") if n.findtext("Id")=="EUR-ZERO-CONVENTIONS-TENOR-BASED")
    other=ET.fromstring(ET.tostring(orig))
    other.find("Id").text="GBP-CAPFLOOR-TEST-ZERO"
    other.find("TenorCalendar").text=other.find("SpotCalendar").text="UK"
    tree.getroot().append(other)
    tree.write(path)
    path=root/"portfolio_swap.xml"
    tree=ET.parse(path)
    for node in tree.findall(".//FloatingLegData/FixingDays"):
        node.text="0"
    for node in tree.findall(".//LegData/DayCounter"):
        node.text="ACT/365"
    tree.write(path)
    request=read_request(root/"ore.xml")
    mutate(request,"InputType","OptionletVolatilities")
    tree=ET.parse(request.curve_config_file)
    tree.find("./CapFloorVolatilities/CapFloorVolatility/IborIndex").tag="Index"
    tree.write(request.curve_config_file)
    return request


def test_gbp_direct_production_source_matches_native(tmp_path):
    request=_stage_gbp_direct(tmp_path)
    spec=capfloor_calibration_specs(request)["GBP-LIBOR-6M"]
    assert spec.projection_reference=="Yield/GBP/GBP6M"
    assert spec.stripping_discount_reference=="Yield/GBP/GBP1D"
    # Fresh native ORE GBP source fixture; no EUR-specific schedule/rate code.
    np.testing.assert_allclose(_npvs(request),(56390.567655,32218.203761),rtol=0.,atol=5.1e-7)


def test_source_bound_projection_rejects_wrong_reference_even_if_handle_exists(tmp_path):
    request=staged(tmp_path)
    snapshot,market,spec,_=_read_surface(request)
    assert spec.projection_reference=="Yield/EUR/EUR6M"
    with pytest.raises(UnsupportedInputError,match="projection reference does not bind"):
        strip_normal_optionlets(snapshot,market,replace(spec,projection_reference="Yield/EUR/EUR1D"))


def test_declared_index_quote_layout_is_authoritative(tmp_path):
    request=staged(tmp_path)
    mutate(request,"InputType","OptionletVolatilities")
    mutate(request,"QuoteIncludesIndexName","true")
    original=request.market_data_file.read_text()
    with pytest.raises(UnsupportedInputError,match="missing configured"):
        load_market_snapshot(request)
    request.market_data_file.write_text(original+"\n"+"\n".join(
        line.replace("CAPFLOOR/RATE_NVOL/EUR/","CAPFLOOR/RATE_NVOL/EUR/EUR-EURIBOR-6M/")
        for line in original.splitlines() if "CAPFLOOR/RATE_NVOL" in line)+"\n")
    snapshot,_,_,surface=_read_surface(request)
    keys=[k for k in snapshot.quote_values if k.startswith("CAPFLOOR/")]
    assert len(keys)==9 and all("EUR-EURIBOR-6M" in k for k in keys)


def test_three_distinct_selected_curves_match_native_and_source_provenance(tmp_path):
    request=staged(tmp_path)
    tree=ET.parse(request.curve_config_file)
    root=tree.getroot()
    node=root.find("./CapFloorVolatilities/CapFloorVolatility")
    node.find("DiscountCurve").text="Yield/EUR/IR-STRIPPING"
    existing=next(n for n in root.findall("./YieldCurves/YieldCurve") if n.findtext("CurveId")=="EUR1D")
    separate=ET.fromstring(ET.tostring(existing))
    separate.find("CurveId").text="IR-STRIPPING"
    quote="ZERO/RATE/EUR/IR-STRIPPING/A360/1Y"
    separate.find("./Segments/Direct/Quotes/Quote").text=quote
    root.find("YieldCurves").append(separate)
    tree.write(request.curve_config_file)
    request.market_data_file.write_text(request.market_data_file.read_text()+f"\n20160205 {quote} .045\n")
    # Native ORE won't build the third curve until the selected TodayMarket
    # supplies it (a raw yield definition alone isn't a loaded market role).
    with pytest.raises(UnsupportedInputError,match="not selected in the source market"):
        load_market_snapshot(request)
    market_tree=ET.parse(request.market_config_file)
    section=ET.SubElement(market_tree.getroot(),"YieldCurves",{"id":"default"})
    ET.SubElement(section,"YieldCurve",{"name":"IR-STRIPPING"}).text="Yield/EUR/IR-STRIPPING"
    market_tree.write(request.market_config_file)
    snapshot,market,spec,_=_read_surface(request)
    index=spec.index
    assert snapshot.currency_discount_curves["EUR"]=="EUR1D"
    assert snapshot.index_forward_curves[index]=="EUR6M"
    assert snapshot.capfloor_stripping_curves[index]=="IR-STRIPPING"
    assert quote in snapshot.quote_values
    assert market.capfloor_stripping_curves[index] is not market.discount_curves["EUR"]
    assert market.capfloor_stripping_curves[index] is not market.forwarding_curves[index]
    assert market.provenance[f"capfloor-stripping:{index}"]["object_reference"]==spec.stripping_discount_reference
    assert market.provenance[f"capfloor-stripping:{index}"]["quote_ids"]==(quote,)
    assert market.provenance[f"capfloor-stripping:{index}"]["source_roles"]==(("YieldCurves","IR-STRIPPING","default"),)
    np.testing.assert_allclose(_npvs(request),(53315.710940,33028.528027),rtol=0.,atol=2e-6)
    with pytest.raises(UnsupportedInputError,match="does not bind"):
        strip_normal_optionlets(snapshot,market,replace(spec,stripping_discount_reference="Yield/EUR/EUR1D"))


@pytest.mark.parametrize("mode,input_type,expected", [
    ("Lognormal","TermVolatilities",(45513.935982,15011.931806)),
    ("Lognormal","OptionletVolatilities",(46605.236895,15560.499622)),
    ("ShiftedLognormal","TermVolatilities",(116227.787017,69808.776988)),
    ("ShiftedLognormal","OptionletVolatilities",(118607.695948,71933.528609)),
])
def test_black_and_shifted_black_optionlet_output_matches_native(tmp_path,mode,input_type,expected):
    from ingot.capfloor import build_optionlet_market, NormalOptionletSurface
    request=staged(tmp_path)
    mutate(request,"VolatilityType",mode)
    mutate(request,"InputType",input_type)
    # For direct optionlets the default output setting remains Normal but
    # ORE's non-parametric surface retains actual input volatility convention.
    mutate(request,"OutputVolatilityType",mode if input_type=="TermVolatilities" else "Normal")
    tag="RATE_SLNVOL" if mode=="ShiftedLognormal" else "RATE_LNVOL"
    raw=[]
    for line in request.market_data_file.read_text().splitlines():
        if "CAPFLOOR/RATE_NVOL" in line:
            fields=line.split()
            fields[1]=fields[1].replace("RATE_NVOL",tag)
            fields[2]=str(float(fields[2])*40.)
            line=" ".join(fields)
        raw.append(line)
    if mode=="ShiftedLognormal":
        raw.append("20160205 CAPFLOOR/SHIFT/EUR/6M 0.02")
    request.market_data_file.write_text("\n".join(raw)+"\n")
    snapshot=load_market_snapshot(request)
    market=build_source_bound_market(request,snapshot)
    spec=capfloor_calibration_specs(request)["EUR-EURIBOR-6M"]
    surface=build_optionlet_market(snapshot,market,spec).surface(spec.index)
    assert not isinstance(surface,NormalOptionletSurface)
    assert surface.volatility_type==mode
    assert surface.displacement==(.02 if mode=="ShiftedLognormal" else 0.)
    with pytest.raises(UnsupportedInputError,match="normal-only"):
        strip_normal_optionlets(snapshot,market,spec)
    np.testing.assert_allclose(_npvs(request),expected,rtol=0.,atol=5.1e-7)


def test_normal_source_term_vols_can_strip_to_lognormal_output(tmp_path):
    request=staged(tmp_path)
    mutate(request,"OutputVolatilityType","Lognormal")
    np.testing.assert_allclose(_npvs(request),(53983.931063,35152.594894),rtol=0.,atol=5.1e-7)


def test_default_untagged_quote_layout_has_no_tagged_fallback(tmp_path):
    request=staged(tmp_path)
    original=request.market_data_file.read_text()
    tagged=original.replace("CAPFLOOR/RATE_NVOL/EUR/","CAPFLOOR/RATE_NVOL/EUR/EUR-EURIBOR-6M/")
    request.market_data_file.write_text(tagged)
    with pytest.raises(UnsupportedInputError,match="missing configured"):
        load_market_snapshot(request)
    request.market_data_file.write_text(original+"\n"+"\n".join(
        line for line in tagged.splitlines() if "CAPFLOOR/RATE_NVOL" in line)+"\n")
    snapshot,_,spec,surface=_read_surface(request)
    assert spec.quote_includes_index_name is False
    assert len([k for k in snapshot.quote_values if k.startswith("CAPFLOOR/")])==9
    assert all("EUR-EURIBOR-6M" not in k for row in surface.term_quote_ids for _,k in row)


def _stage_overnight_gbp(tmp_path):
    request=_stage_gbp_direct(tmp_path)
    mutate(request,"Index","GBP-SONIA")
    mutate(request,"RateComputationPeriod","6M")
    mutate(request,"SettlementDays","2")
    mutate(request,"ONCapSettlementDays","3")
    tree=ET.parse(request.market_config_file)
    forwards=tree.find("./IndexForwardingCurves")
    next(n for n in forwards if n.get("name")=="GBP-LIBOR-6M").set("name","GBP-SONIA")
    for node in list(forwards):
        if node.get("name")=="GBP-SONIA" and node.text.endswith("GBP1D"):
            forwards.remove(node)
    tree.write(request.market_config_file)
    request.market_data_file.write_text(request.market_data_file.read_text().replace("/6M/0/0/","/1D/0/0/"))
    path=request.curve_config_file.parent/"portfolio_swap.xml"
    tree=ET.parse(path)
    for node in tree.findall(".//FloatingLegData/Index"):
        node.text="GBP-SONIA"
    for node in tree.findall(".//FloatingLegData/IsInArrears"):
        node.text="true"
    tree.write(path)
    path=request.curve_config_file.parent/"pricingengine.xml"
    tree=ET.parse(path)
    product=ET.SubElement(tree.getroot(),"Product",{"type":"CapFlooredOvernightIndexedCouponLeg"})
    ET.SubElement(product,"Model").text="BlackOrBachelier"
    ET.SubElement(product,"ModelParameters")
    ET.SubElement(product,"Engine").text="BlackOvernightIndexedCouponPricer"
    ET.SubElement(product,"EngineParameters")
    tree.write(path)
    return read_request(request.curve_config_file.parent/"ore.xml")


def test_overnight_direct_source_geometry_and_native_pricer(tmp_path):
    from datetime import date
    import csv
    if not hasattr(ql,"BlackCompoundingOvernightIndexedCouponPricer"):
        pytest.skip("QL wheel lacks native overnight optionlet pricer")
    request=_stage_overnight_gbp(tmp_path)
    snapshot=load_market_snapshot(request)
    spec=capfloor_calibration_specs(request)["GBP-SONIA"]
    assert (spec.rate_period,spec.rate_computation_period,spec.settlement_days,spec.on_cap_settlement_days)==("1D","6M",2,3)
    market=build_source_bound_market(request,snapshot)
    surface=strip_normal_optionlets(snapshot,market,spec).surface(spec.index)
    # Native MakeOISCapFloor uses backwards 6M coupons, a two-business-day
    # settlement start, and the FIRST fixing of the last coupon.
    assert surface.fixing_dates==(date(2016,8,9),date(2017,8,9),date(2020,8,10))
    # Underlying StrippedOptionlet clocks are on the settled reference date,
    # while final adapter queries are based on the as-of clock.
    assert surface.fixing_times[0]==pytest.approx((date(2016,8,9)-date(2016,2,9)).days/365.)
    assert surface.volatility(date(2016,2,9),.025)==pytest.approx(.00859753424657534,abs=1e-15)
    np.testing.assert_allclose(_npvs(request),(63023.669254,36329.220911),rtol=0.,atol=5.1e-7)
    with (tmp_path/"Output/flows.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==12
    first=rows[0]
    assert first["fixingDate"]=="2016-08-08"
    assert float(first["PresentValue"])==pytest.approx(1325.2003861373,abs=5.1e-11)
    assert float(first["CapVolatility"])==pytest.approx(.0085975342,abs=5.1e-11)
    assert float(first["EffectiveCapVolatility"])==pytest.approx(.0050699780,abs=5.1e-11)
    # ONCapSettlementDays is a term stripping control, not the direct
    # source geometry; changing it must not alter direct optionlet dates.
    mutate(request,"ONCapSettlementDays","7")
    snap2=load_market_snapshot(request)
    spec2=capfloor_calibration_specs(request)["GBP-SONIA"]
    surface2=strip_normal_optionlets(snap2,build_source_bound_market(request,snap2),spec2).surface(spec.index)
    assert surface2.fixing_dates==surface.fixing_dates
    assert surface2.fixing_times==surface.fixing_times


@pytest.mark.parametrize("tag,value",[("InputType","TermVolatilities"),("RateComputationPeriod","3M"),
                                        ("ONCapSettlementDays","-1")])
def test_unrepresented_overnight_source_controls_fail_closed(tmp_path,tag,value):
    if not hasattr(ql,"BlackCompoundingOvernightIndexedCouponPricer"):
        pytest.skip("QL wheel lacks native overnight optionlet pricer")
    request=_stage_overnight_gbp(tmp_path)
    mutate(request,tag,value)
    with pytest.raises(UnsupportedInputError,match="overnight"):
        load_market_snapshot(request)


@pytest.mark.parametrize("field,value,expected",[
    ("IsInArrears","false","in-arrears"), ("FixingDays","2","fixing lag"),
    ("Lookback","2D","Lookback"), ("PaymentLag","2","PaymentLag"),
    ("StartDate","20160201","missing historical fixing"),
])
def test_unrepresented_overnight_trade_controls_fail_closed(tmp_path,field,value,expected):
    if not hasattr(ql,"BlackCompoundingOvernightIndexedCouponPricer"):
        pytest.skip("QL wheel lacks native overnight optionlet pricer")
    request=_stage_overnight_gbp(tmp_path)
    path=request.curve_config_file.parent/"portfolio_swap.xml"
    tree=ET.parse(path)
    if field=="PaymentLag":
        nodes=tree.findall(".//LegData")
    elif field=="StartDate":
        nodes=tree.findall(".//ScheduleData/Rules")
    else:
        nodes=tree.findall(".//FloatingLegData")
    for node in nodes:
        child=node.find(field)
        if child is None:
            child=ET.SubElement(node,field)
        child.text=value
    tree.write(path)
    with pytest.raises(UnsupportedInputError,match=expected):
        run(request.curve_config_file.parent/"ore.xml")
    assert not (tmp_path/"Output").exists()


@pytest.mark.parametrize("source_model,source_output,expected_shift,expected",[
    (None,.02,0.,(53983.931063,35152.594894)),
    (.02,None,.02,(53392.537510,33328.293421)),
    (.02,.03,.02,(53392.537510,33328.293421)),
])
def test_explicit_shift_fields_follow_pinned_native_parser(tmp_path,source_model,source_output,expected_shift,expected):
    from ingot.capfloor import build_optionlet_market
    req=staged(tmp_path)
    mutate(req,"OutputVolatilityType","ShiftedLognormal")
    if source_model is not None:
        mutate(req,"ModelShift",str(source_model))
    if source_output is not None:
        mutate(req,"OutputShift",str(source_output))
    snapshot=load_market_snapshot(req)
    market=build_source_bound_market(req,snapshot)
    spec=capfloor_calibration_specs(req)["EUR-EURIBOR-6M"]
    assert (spec.source_model_shift,spec.source_output_shift)==(source_model,source_output)
    surface=build_optionlet_market(snapshot,market,spec).surface(spec.index)
    assert surface.displacement==expected_shift
    np.testing.assert_allclose(_npvs(req),expected,rtol=0.,atol=5.1e-7)


def test_started_overnight_source_cap_and_floor_match_fresh_native_receipt(tmp_path):
    """ORE bf423b2, same raw input: four known SONIA observations, projected rest."""
    import csv
    request = _stage_overnight_gbp(tmp_path)
    path = request.curve_config_file.parent / "portfolio_swap.xml"
    tree = ET.parse(path)
    for node in tree.findall(".//ScheduleData/Rules/StartDate"):
        node.text = "20160201"
    tree.write(path)
    request.fixing_data_file.write_text(
        "20160201 GBP-SONIA 0.04\n20160202 GBP-SONIA 0.03\n"
        "20160203 GBP-SONIA 0.025\n20160204 GBP-SONIA 0.018\n"
    )
    np.testing.assert_allclose(_npvs(request), (63052.008862, 36333.518269), rtol=0., atol=5.1e-7)
    with (tmp_path / "Output/flows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 14  # The earlier start adds a short final stub per trade.
    for row, expected_pv, expected_accrued, expected_vol, expected_eff_vol, label in (
        (rows[0], 1161.9542708423, 25.7637, .0085991781, .0048537939, "Cap"),
        (rows[7], 110.1774353250, 2.4429, .0078739726, .0044444527, "Floor"),
    ):
        assert row["FlowType"] == "InterestProjected"
        assert row["fixingDate"] == "2016-07-29"
        assert float(row["fixingValue"]) == pytest.approx(.0213357235, abs=5.1e-11)
        assert float(row["PresentValue"]) == pytest.approx(expected_pv, abs=1e-8)
        assert float(row["AccruedAmount"]) == pytest.approx(expected_accrued, abs=5.1e-5)
        assert float(row[label + "Volatility"]) == pytest.approx(expected_vol, abs=5.1e-11)
        assert float(row["Effective" + label + "Volatility"]) == pytest.approx(expected_eff_vol, abs=5.1e-11)
