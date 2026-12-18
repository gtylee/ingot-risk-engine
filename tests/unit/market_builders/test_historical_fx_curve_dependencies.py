"""Source dependency bootstrap for the public historical FX market."""
from collections import Counter
from datetime import date

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.errors import UnsupportedInputError
from ingot.sensitivity.types import UnsupportedSensitivityError
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


def test_historical_fx_uses_mixed_eur3m_projection_in_resettable_usd_discount():
    source = NATIVE_EXAMPLES / "MarketRisk/Input/HistSimVar"
    if not source.is_dir():
        pytest.skip("pinned public historical market inputs are unavailable")

    asof = date(2019, 12, 30)
    market_file = source / "market.txt"
    spot_key = "FX/RATE/EUR/USD"
    quotes, duplicates = read_ore_market_quotes(market_file, asof, {spot_key})
    assert not duplicates
    assert quotes[spot_key] == 1.1199
    spot = CcsFxSpot("FX/EUR/USD", "EURUSD", spot_key, quotes[spot_key])
    curves = {}

    def build(reference):
        return build_ccs_source_yield_curve(
            reference=reference, asof=asof, curve_config_file=source / "curveconfig.xml",
            conventions_file=source / "conventions.xml", market_file=market_file,
            fixings_file=source / "fixings.txt", available_curves=curves,
            selected_spots={spot.reference: spot},
        )

    for reference in ("Yield/EUR/EUR-EONIA", "Yield/USD/USD-FedFunds",
                      "Yield/EUR/EUR-EURIBOR-6M", "Yield/USD/USD-LIBOR-3M"):
        curves[reference] = build(reference).curve

    eur_ref = "Yield/EUR/EUR-EURIBOR-3M"
    usd_ref = "Yield/USD/USD-IN-EUR"
    with pytest.raises(UnsupportedSensitivityError, match="EUR-EURIBOR-3M"):
        build(usd_ref)

    eur = build(eur_ref)
    curves[eur_ref] = eur.curve
    usd = build(usd_ref)
    assert Counter(p.quote_key.split("/")[0] for p in eur.pillars) == {
        "MM": 1, "FRA": 12, "BASIS_SWAP": 14,
    }
    assert Counter(p.quote_key.split("/")[0] for p in usd.pillars) == {
        "FXFWD": 18, "CC_BASIS_SWAP": 14,
    }
    assert max(abs(p.residual) for p in eur.pillars) <= 1e-8
    assert max(abs(p.residual) for p in usd.pillars) <= 1e-8

    # Pinned ORE 2019-12-30 opening calibration values, at CSV precision.
    for recipe, quote_key, maturity, discount in (
        (eur, "FRA/RATE/EUR/18M/3M", date(2021, 10, 4), 1.00661016),
        (eur, "BASIS_SWAP/BASIS_SPREAD/3M/6M/EUR/2Y", date(2022, 1, 3), 1.00731208),
        (usd, "FXFWD/RATE/EUR/USD/1W", date(2020, 1, 9), 0.99950846),
        (usd, "CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/2Y", date(2022, 1, 4), 0.96622396),
    ):
        pillar = next(p for p in recipe.pillars if p.quote_key == quote_key)
        assert pillar.maturity == maturity
        assert recipe.curve.discount(ql.Date.from_date(maturity)) == pytest.approx(
            discount, rel=0, abs=5.1e-9,
        )

    del curves["Yield/EUR/EUR-EURIBOR-6M"]
    with pytest.raises(UnsupportedInputError, match="requires selected curve 'Yield/EUR/EUR-EURIBOR-6M'"):
        build(eur_ref)
