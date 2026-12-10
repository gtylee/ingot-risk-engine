from pathlib import Path

import pytest

from tests.fixtures.test_source_roots import PYTHONORE_EXAMPLES
from ingot.adapters.market_inputs.exposure_fx_vol import ExposureFxVolSources
from ingot.adapters.market_inputs.exposure_fx_smile import (
    ExposureFxVolSourceError, build_exposure_fx_smile_quote,
)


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
