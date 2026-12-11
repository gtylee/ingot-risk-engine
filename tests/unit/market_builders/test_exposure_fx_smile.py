from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from tests.fixtures.test_source_roots import PYTHONORE_EXAMPLES
from ingot.adapters.market_inputs.exposure_fx_vol import ExposureFxVolSources
from ingot.adapters.market_inputs.exposure_fx_vol import build_exposure_fx_vol
from ingot.adapters.market_inputs.exposure_fx_smile import (
    ExposureFxVolSourceError, build_exposure_fx_bfrr_surface,
    build_exposure_fx_smile_quote,
)
from ingot.errors import UnsupportedInputError
import QuantLib as ql


BASE = PYTHONORE_EXAMPLES / "Products"
SOURCES = ExposureFxVolSources(
    BASE / "Input/ore.xml",
    BASE / "Input/curveconfig.xml",
    BASE / "Input/todaysmarket.xml",
    BASE / "Input/marketdata.csv",
)


@pytest.fixture(scope="module")
def smile_quote():
    if not SOURCES.ore.exists():
        pytest.skip("staged pinned Products example unavailable")
    return build_exposure_fx_smile_quote(
        SOURCES, "EURCHF", "1M", 0.25,
        domestic_discount_factor=0.999,
        foreign_discount_factor=0.998,
        domestic_discount_reference="Yield/CHF/CHF-IN-USD",
        foreign_discount_reference="Yield/EUR/EUR-IN-USD",
    )


def test_raw_ore_bfrr_quote_binding_and_delta_smile(smile_quote):
    assert smile_quote.curve_id == "EURCHF"
    assert smile_quote.expiry.isoformat() == "2025-03-10"
    assert smile_quote.convention_id == "EUR-CHF-FXOPTION"
    assert smile_quote.atm_convention == "AtmDeltaNeutral"
    assert smile_quote.delta_convention == "PaSpot"
    assert smile_quote.quote_ids == (
        "FX_OPTION/RATE_LNVOL/EUR/CHF/1M/ATM",
        "FX_OPTION/RATE_LNVOL/EUR/CHF/1M/25BF",
        "FX_OPTION/RATE_LNVOL/EUR/CHF/1M/25RR",
    )
    assert smile_quote.quote_values == pytest.approx((0.05161875, 0.00123073, -0.00565519))
    assert len(smile_quote.nodes) == 3
    assert smile_quote.nodes[0][0] < smile_quote.nodes[1][0] < smile_quote.nodes[2][0]
    assert smile_quote.nodes[0][1] == pytest.approx(0.055677075)
    assert smile_quote.nodes[1][1] == pytest.approx(0.05161875)
    assert smile_quote.nodes[2][1] == pytest.approx(0.050021885)


def test_bfrr_spot_duplicate_uses_ore_first_quote_and_keeps_diagnostics():
    if not SOURCES.ore.exists():
        pytest.skip("staged pinned Products example unavailable")
    quote = build_exposure_fx_smile_quote(
        SOURCES, "EURUSD", "1M", 0.25,
        domestic_discount_factor=1.0, foreign_discount_factor=1.0,
        domestic_discount_reference="Yield/USD/USD-SOFR",
        foreign_discount_reference="Yield/EUR/EUR-IN-USD")
    assert quote.spot == pytest.approx(1.03181717)
    duplicate, = quote.quote_duplicates
    assert duplicate.quote_id == "FX/RATE/EUR/USD"
    assert (duplicate.kept_value, duplicate.skipped_value) == pytest.approx(
        (1.03181717, 1.02615295))
    assert duplicate.kept_line < duplicate.skipped_line


def test_unconfigured_delta_and_wrong_curve_binding_fail_closed():
    if not SOURCES.ore.exists():
        pytest.skip("staged pinned Products example unavailable")
    with pytest.raises(ExposureFxVolSourceError, match="not configured"):
        build_exposure_fx_smile_quote(
            SOURCES, "EURCHF", "1M", 0.20,
            domestic_discount_factor=0.999, foreign_discount_factor=0.998,
            domestic_discount_reference="Yield/CHF/CHF-IN-USD",
            foreign_discount_reference="Yield/EUR/EUR-IN-USD",
        )
    with pytest.raises(ExposureFxVolSourceError, match="do not identify"):
        build_exposure_fx_smile_quote(
            SOURCES, "EURCHF", "1M", 0.25,
            domestic_discount_factor=0.999, foreign_discount_factor=0.998,
            domestic_discount_reference="Yield/CHF/OTHER",
            foreign_discount_reference="Yield/EUR/EUR-IN-USD",
        )


def test_tenor_switch_and_multiple_delta_quote_ids():
    if not SOURCES.ore.exists():
        pytest.skip("staged pinned Products example unavailable")
    long_term = build_exposure_fx_smile_quote(
        SOURCES, "EURCHF", "5Y", 0.10,
        domestic_discount_factor=0.95,
        foreign_discount_factor=0.97,
        domestic_discount_reference="Yield/CHF/CHF-IN-USD",
        foreign_discount_reference="Yield/EUR/EUR-IN-USD",
    )
    assert long_term.delta_convention == "PaFwd"
    assert long_term.quote_ids[-1].endswith("/10RR")
    assert long_term.quote_ids[-2].endswith("/10BF")
    assert long_term.nodes[0][0] < long_term.nodes[1][0] < long_term.nodes[2][0]


def test_full_configured_surface_interpolates_strikes_and_expiries():
    if not SOURCES.ore.exists():
        pytest.skip("staged pinned Products example unavailable")
    asof = ql.Date(10, 2, 2025)
    ql.Settings.instance().evaluationDate = asof
    dc = ql.Actual365Fixed()
    calendar = ql.TARGET()
    domestic = ql.FlatForward(asof, 0.025, dc)
    foreign = ql.FlatForward(asof, 0.012, dc)
    surface = build_exposure_fx_bfrr_surface(
        SOURCES, "EURCHF", domestic_curve=domestic, foreign_curve=foreign,
        domestic_discount_reference="Yield/CHF/CHF-IN-USD",
        foreign_discount_reference="Yield/EUR/EUR-IN-USD",
    )
    assert len(surface.pillars) > 3
    assert surface.pillars[0].expiry < surface.pillars[-1].expiry
    # ATM and two wing strikes at a quoted pillar, plus a time off-pillar.
    expiry = surface.pillars[2].expiry
    vols = [surface.black_vol(expiry, strike) for strike in (0.80, 0.94, 1.10)]
    off_pillar = surface.black_vol(date(2025, 7, 10), 0.94)
    assert all(0 < v < 1 for v in vols)
    assert len(set(round(v, 8) for v in vols)) == 3
    assert 0 < off_pillar < 1



def test_selected_bfrr_dispatch_returns_market_pricing_surface():
    if not SOURCES.ore.exists():
        pytest.skip("staged pinned Products example unavailable")
    config = ET.parse(SOURCES.curveconfig).getroot()
    node = next(row for row in config.findall("./FXVolatilities/FXVolatility")
                if row.findtext("CurveId") == "EURCHF")
    foreign, domestic = node.findtext("FXForeignCurveID"), node.findtext("FXDomesticCurveID")
    asof = ql.Date(10, 2, 2025)
    curve = ql.FlatForward(asof, 0.01, ql.Actual365Fixed())
    volatility = build_exposure_fx_vol(
        SOURCES, "EURCHF", curve_objects={foreign: curve, domestic: curve})
    assert volatility.dimension == "Smile"
    assert len(volatility.surface.pillars) > 3
    expiry = volatility.surface.pillars[2].expiry
    assert 0 < volatility.black_vol(expiry, 0.94) < 1

def test_full_surface_rejects_unsupported_time_weighting():
    from ingot.market.fx_bfrr import FxBfrrPillar, FxBfrrSurface

    ql.Settings.instance().evaluationDate = ql.Date(10, 2, 2025)
    qd = ql.Date(10, 2, 2025)
    curve = ql.FlatForward(qd, 0.01, ql.Actual365Fixed())
    with pytest.raises(UnsupportedInputError, match="time weighting"):
        FxBfrrSurface(
            asof=date(2025, 2, 10),
            pillars=(FxBfrrPillar(date(2026, 2, 10), .10, (.01,), (0.0,),
                                   "Forward", "AtmForward", "Forward"),),
            deltas=(.25,), spot=1.0, domestic_curve=curve, foreign_curve=curve,
            surface_calendar=ql.TARGET(), day_counter=ql.Actual365Fixed(),
            spot_calendar=ql.TARGET(), spot_days=2, switch_date=date(2025, 2, 10),
            long_delta_type="Forward", long_atm_type="AtmForward", time_weighting="Gaussian",
        )
