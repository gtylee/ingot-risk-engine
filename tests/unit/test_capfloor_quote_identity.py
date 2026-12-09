"""The exact same source quote semantics guard closure and stripping."""
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_capfloor_vol import capfloor_calibration_specs
from ingot.capfloor.quotes import CapFloorCalibrationSpec,_quote_rows,decode_normal_capfloor_quote
from ingot.errors import UnsupportedInputError

FIXTURE=Path(__file__).parents[1]/"fixtures/eur_cap_floor/Input"
KEY="CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0/0/0.01"
SPEC=CapFloorCalibrationSpec("EUR-EURIBOR-6M","arbitrary-curve-id","6M","TARGET","Following","A365F")


def _stage(tmp_path):
    target=tmp_path/"Input";copytree(FIXTURE,target)
    return target/"ore.xml"


@pytest.mark.parametrize("substitute",(
    "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0/1/0.01", # relative strike
    "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/1/0/0.01", # ATM placeholder
    "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/invalid/0/0.01", # malformed ATM flag
    "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0/?/0.01", # malformed relative flag
    "CAPFLOOR/RATE_NVOL/EUR/GBP-LIBOR-6M/1Y/6M/0/0/0.01", # wrong explicit index
    "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0.01", # non-native compact key
    "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0/0/0.01/F", # unrepresented type suffix
))
def test_substituted_quote_tags_fail_source_closure_and_bootstrap(tmp_path,substitute):
    ore=_stage(tmp_path)
    request=read_request(ore)
    path=request.market_data_file
    raw=path.read_text();assert KEY in raw
    path.write_text(raw.replace(KEY,substitute))
    with pytest.raises(UnsupportedInputError,match="cap/floor quote"):
        load_market_snapshot(request)
    with pytest.raises(UnsupportedInputError,match="cap/floor quote"):
        _quote_rows(SimpleNamespace(quote_values={substitute:.0075}),SPEC)


@pytest.mark.parametrize("flag",("true","1","Y","malformed",""))
def test_source_include_atm_rejects_unsupported_or_malformed_flag(tmp_path,flag):
    ore=_stage(tmp_path);request=read_request(ore)
    config=request.curve_config_file
    tree=ET.parse(config)
    tree.getroot().find("./CapFloorVolatilities/CapFloorVolatility/IncludeAtm").text=flag
    tree.write(config)
    with pytest.raises(UnsupportedInputError,match="ATM|IncludeAtm"):
        load_market_snapshot(request)
    with pytest.raises(UnsupportedInputError,match="ATM|IncludeAtm"):
        capfloor_calibration_specs(request)


def test_explicit_index_absolute_quote_preserves_exact_coordinate_and_duplicate_rejected(tmp_path):
    ore=_stage(tmp_path);request=read_request(ore)
    indexed=KEY.replace("/1Y/","/EUR-EURIBOR-6M/1Y/")
    assert decode_normal_capfloor_quote(indexed,currency="EUR",index="EUR-EURIBOR-6M",rate_period="6M")==("1Y",.01)
    assert SPEC.quote_currency=="EUR" # curve ID has no currency prefix
    path=request.market_data_file;raw=path.read_text()
    tree=ET.parse(request.curve_config_file)
    config=tree.getroot().find("./CapFloorVolatilities/CapFloorVolatility")
    ET.SubElement(config,"QuoteIncludesIndexName").text="True"
    tree.write(request.curve_config_file)
    # Every selected quote must now use the tagged source family, no fallback.
    tagged=raw.replace("CAPFLOOR/RATE_NVOL/EUR/","CAPFLOOR/RATE_NVOL/EUR/EUR-EURIBOR-6M/")
    path.write_text(tagged+"\n"+"\n".join(line for line in raw.splitlines()
                    if "CAPFLOOR/RATE_NVOL" in line)+"\n")
    snapshot=load_market_snapshot(request)
    assert indexed in snapshot.quote_values and KEY not in snapshot.quote_values
    _,rows=_quote_rows(snapshot,SPEC)
    assert rows["1Y"][.01][1]==indexed
    duplicate=indexed[:-4]+"0.01000"
    path.write_text(tagged+f"\n20160205 {duplicate} .0075\n")
    with pytest.raises(UnsupportedInputError,match="duplicate selected cap/floor quote coordinate"):
        load_market_snapshot(request)
    with pytest.raises(ValueError,match="duplicate cap/floor strike"):
        _quote_rows(SimpleNamespace(quote_values={KEY:.0075,indexed:.0075}),SPEC)


def test_wrong_currency_or_index_tenor_configuration_not_reinterpreted(tmp_path):
    ore=_stage(tmp_path);request=read_request(ore)
    tree=ET.parse(request.curve_config_file);node=tree.getroot().find("./CapFloorVolatilities/CapFloorVolatility")
    ET.SubElement(node,"Currency").text="GBP";tree.write(request.curve_config_file)
    with pytest.raises(UnsupportedInputError,match="currency"):
        load_market_snapshot(request)
    with pytest.raises(UnsupportedInputError,match="currency"):
        capfloor_calibration_specs(request)
    with pytest.raises(UnsupportedInputError,match="currency"):
        CapFloorCalibrationSpec("EUR-EURIBOR-6M","whatever","6M","TARGET","Following","A365F",quote_currency="GBP")

    with pytest.raises(UnsupportedInputError,match="index/tenor"):
        CapFloorCalibrationSpec("EUR-EURIBOR-6M","whatever","3M","TARGET","Following","A365F")


def test_source_capfloor_original_strip_binding_preserves_actual_report(tmp_path):
    import csv
    from dataclasses import replace
    from ingot.adapters.ore_market_build import build_source_bound_market
    from ingot.capfloor import strip_normal_optionlets
    from ingot.engine import run

    ore=_stage(tmp_path);request=read_request(ore)
    snapshot=load_market_snapshot(request)
    market=build_source_bound_market(request,snapshot)
    spec=capfloor_calibration_specs(request)["EUR-EURIBOR-6M"]
    assert spec.stripping_discount_reference=="Yield/EUR/EUR1D"
    assert market.provenance["discount:EUR"]["object_reference"]==spec.stripping_discount_reference
    assert strip_normal_optionlets(snapshot,market,spec).surface(spec.index).term_expiry_dates
    # A caller's stale or unrelated typed market cannot bypass the source
    # discount role binding, even if the currency and curve handle agree.
    with pytest.raises(UnsupportedInputError,match="does not bind"):
        strip_normal_optionlets(snapshot,market,replace(spec,stripping_discount_reference="Yield/EUR/EUR6M"))
    provenance=dict(market.provenance)
    provenance["discount:EUR"]={**provenance["discount:EUR"],"curve_id":"another-curve"}
    with pytest.raises(UnsupportedInputError,match="does not bind"):
        strip_normal_optionlets(snapshot,replace(market,provenance=provenance),spec)
    run(ore)
    with (ore.parent.parent/"Output/npv.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    assert [(row["#TradeId"],row["NPV"]) for row in rows]==[
        ("EUR_CAP_3Y","53347.4186293188"),("EUR_FLOOR_3Y","33057.4174173845")]


@pytest.mark.parametrize("mutation,expected",(
    ("missing","explicit and unique"),
    ("empty","explicit and unique"),
    ("duplicate","explicit and unique"),
    ("Yield/EUR/NO_SUCH_CURVE","missing or ambiguous"),
    ("Yield/GBP/EUR1D","invalid role or currency"),
    ("Index/EUR/EUR1D","invalid role or currency"),
    ("duplicate_definition","missing or ambiguous"),
    ("wrong_definition_currency","currency differs"),
))
def test_changed_capfloor_strip_role_does_not_publish_unrelated_prices(tmp_path,mutation,expected):
    from ingot.engine import run
    ore=_stage(tmp_path);request=read_request(ore)
    tree=ET.parse(request.curve_config_file);root=tree.getroot()
    node=root.find("./CapFloorVolatilities/CapFloorVolatility")
    discount=node.find("DiscountCurve")
    if mutation=="missing": node.remove(discount)
    elif mutation=="empty": discount.text=""
    elif mutation=="duplicate": ET.SubElement(node,"DiscountCurve").text=discount.text
    elif mutation in {"duplicate_definition","wrong_definition_currency"}:
        curve=next(row for row in root.findall("./YieldCurves/YieldCurve") if row.findtext("CurveId")=="EUR1D")
        if mutation=="duplicate_definition":root.find("YieldCurves").append(ET.fromstring(ET.tostring(curve)))
        else:curve.find("Currency").text="GBP"
    else: discount.text=mutation
    tree.write(request.curve_config_file)
    with pytest.raises(UnsupportedInputError,match=expected):
        capfloor_calibration_specs(request)
    # Some invalid curve definitions are rejected even earlier at the
    # selected yield market boundary; all are still fail-closed.
    with pytest.raises((UnsupportedInputError,ValueError)):
        load_market_snapshot(request)
    with pytest.raises((UnsupportedInputError,ValueError)):
        run(ore)
    assert not (ore.parent.parent/"Output").exists()


def test_configured_bicubic_term_stripping_requires_source_method(tmp_path):
    ore = _stage(tmp_path)
    request = read_request(ore)
    tree = ET.parse(request.curve_config_file)
    node = tree.getroot().find("./CapFloorVolatilities/CapFloorVolatility")
    # The pinned ORE default absent InterpolateOn or InterpolationMethod is
    # TermVolatilities / BicubicSpline, not the synthetic linear branch.
    for field in ("InterpolateOn", "InterpolationMethod", "TimeInterpolation", "StrikeInterpolation"):
        node.remove(node.find(field))
    node.find("Extrapolation").text = "Linear"
    tree.write(request.curve_config_file)
    spec = capfloor_calibration_specs(request)["EUR-EURIBOR-6M"]
    assert spec.interpolate_on == "TermVolatilities"
    assert spec.at_par_coupons is True

    method = ET.SubElement(node, "InterpolationMethod")
    method.text = "Bilinear"
    tree.write(request.curve_config_file)
    with pytest.raises(UnsupportedInputError, match="bicubic"):
        capfloor_calibration_specs(request)
    method.text = "BicubicSpline"
    node.find("Extrapolation").text = "Flat"
    tree.write(request.curve_config_file)
    with pytest.raises(UnsupportedInputError, match="Linear extrapolation"):
        capfloor_calibration_specs(request)
    node.find("Extrapolation").text = "Linear"
    ET.SubElement(node, "StrikeInterpolation").text = "Linear"
    tree.write(request.curve_config_file)
    with pytest.raises(UnsupportedInputError, match="explicit optionlet interpolation"):
        capfloor_calibration_specs(request)
