"""ORE ATM quote coordinates must be source-exact, not legacy-defaulted."""
from datetime import date
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_surface_market import _swaption_surface


ASOF = date(2024, 1, 31)
REFERENCE = "SwaptionVolatility/USD/USD_SW_N"
HASHES = {"curveConfigFile": "a" * 64, "marketDataFile": "b" * 64}


def _config(*, quote_tag="SOFR", extra=""):
    return ET.fromstring(
        "<CurveConfiguration><SwaptionVolatilities><SwaptionVolatility>"
        "<CurveId>USD_SW_N</CurveId><Dimension>ATM</Dimension>"
        "<VolatilityType>Normal</VolatilityType>"
        "<ShortSwapIndexBase>USD-CMS-1Y</ShortSwapIndexBase>"
        "<SwapIndexBase>USD-CMS-30Y</SwapIndexBase>"
        "<OptionTenors>2M,6M</OptionTenors><SwapTenors>1Y,5Y</SwapTenors>"
        "<Calendar>USD</Calendar><BusinessDayConvention>Following</BusinessDayConvention>"
        "<DayCounter>A360</DayCounter><Extrapolation>Flat</Extrapolation>"
        + (f"<QuoteTag>{quote_tag}</QuoteTag>" if quote_tag else "") + extra +
        "</SwaptionVolatility></SwaptionVolatilities></CurveConfiguration>"
    )


def _quotes(tmp_path, *, include_tagged=True):
    path = tmp_path / "market.txt"
    lines = []
    for oi, option in enumerate(("2M", "6M")):
        for si, term in enumerate(("1Y", "5Y")):
            lines.append(f"20240131 SWAPTION/RATE_NVOL/USD/{option}/{term}/ATM 0.01\n")
            if include_tagged:
                vol = 0.02 + 0.003 * oi + 0.001 * si
                lines.append(f"20240131 SWAPTION/RATE_NVOL/USD/SOFR/{option}/{term}/ATM {vol}\n")
    path.write_text("".join(lines))
    return path


def test_tagged_surface_selects_only_source_tag_and_retains_native_surface_clock(tmp_path):
    path = _quotes(tmp_path)
    selected = _swaption_surface(REFERENCE, _config(), path, ASOF, HASHES)
    legacy = _swaption_surface(REFERENCE, _config(quote_tag=""), path, ASOF, HASHES)
    assert selected.quote_tag == "SOFR"
    assert set(selected.quote_keys).isdisjoint(legacy.quote_keys)
    assert all("/SOFR/" in key for key in selected.quote_keys)
    assert selected.quote_values == pytest.approx((0.02, 0.021, 0.023, 0.024))
    assert legacy.quote_values == (0.01,) * 4
    assert selected.surface.dayCounter().name() == "Actual/360"
    assert selected.surface.volatility(
        selected.surface.optionDateFromTenor(ql.Period("2M")), ql.Period("5Y"), 0.0
    ) == pytest.approx(0.021)
    assert selected.max_abs_quote_residual < 1e-12


def test_missing_tagged_quote_does_not_fall_back_to_legacy(tmp_path):
    path = _quotes(tmp_path, include_tagged=False)
    with pytest.raises(ExposureCcsMarketError, match="missing: SWAPTION/RATE_NVOL/USD/SOFR/"):
        _swaption_surface(REFERENCE, _config(), path, ASOF, HASHES)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("VolatilityType", "ShiftedLognormal", "selected CCS market quote is missing"),
    ("OutputVolatilityType", "Lognormal", "OutputVolatilityType conversion"),
    ("Interpolation", "SABR", "unsupported swaption interpolation"),
    ("ModelShift", "0.01", "ModelShift/OutputShift"),
    ("OutputShift", "0.01", "ModelShift/OutputShift"),
    ("QuoteTag", "SOFR/legacy", "one exact source quote coordinate"),
])
def test_unsupported_source_surface_transformations_fail_closed(tmp_path, field, value, message):
    root = _config()
    node = root.find("./SwaptionVolatilities/SwaptionVolatility")
    child = node.find(field)
    if child is None:
        child = ET.SubElement(node, field)
    child.text = value
    with pytest.raises(ExposureCcsMarketError, match=message):
        _swaption_surface(REFERENCE, root, _quotes(tmp_path), ASOF, HASHES)


def test_tagged_shifted_source_requires_explicit_per_tenor_displacements(tmp_path):
    root = _config()
    root.find(".//VolatilityType").text = "ShiftedLognormal"
    path = _quotes(tmp_path)
    with path.open("a") as stream:
        for expiry in ("2M", "6M"):
            for term in ("1Y", "5Y"):
                stream.write(f"20240131 SWAPTION/RATE_SLNVOL/USD/SOFR/{expiry}/{term}/ATM .2\n")
        stream.write("20240131 SWAPTION/SHIFT/USD/SOFR/1Y 0.0\n")
        # A different tag must not be accepted as the selected displacement.
        stream.write("20240131 SWAPTION/SHIFT/USD/LEGACY/5Y .04\n")
    with pytest.raises(ExposureCcsMarketError, match="missing: SWAPTION/SHIFT/USD/SOFR/5Y"):
        _swaption_surface(REFERENCE, root, path, ASOF, HASHES)
    with path.open("a") as stream:
        stream.write("20240131 SWAPTION/SHIFT/USD/SOFR/5Y .03\n")
    result = _swaption_surface(REFERENCE, root, path, ASOF, HASHES)
    assert result.quote_type == "ShiftedLognormal"
    assert result.shift_quote_keys == (
        "SWAPTION/SHIFT/USD/SOFR/1Y", "SWAPTION/SHIFT/USD/SOFR/5Y",
    )
    assert result.shift_quote_values == (0., .03)
    for expiry in ("2M", "6M"):
        assert result.surface.shift(ql.Period(expiry), ql.Period("5Y")) == pytest.approx(.03)
