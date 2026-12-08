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
    path.write_text(raw.replace(KEY,indexed))
    snapshot=load_market_snapshot(request)
    assert indexed in snapshot.quote_values and KEY not in snapshot.quote_values
    _,rows=_quote_rows(snapshot,SPEC)
    assert rows["1Y"][.01][1]==indexed
    path.write_text(raw+f"\n20160205 {indexed} .0075\n")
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
