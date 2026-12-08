from __future__ import annotations

import pytest

from ingot.market.fx import (fx_spot_conversion_factor, fx_spot_conversion_path_factor,
                             resolve_fx_spot_conversion_path)


def test_spot_conversion_uses_direct_or_inverse_selected_quote():
    quotes = {("EUR", "USD"): 1.2}
    assert fx_spot_conversion_factor(quotes, "EUR", "USD") == pytest.approx(1.2)
    assert fx_spot_conversion_factor(quotes, "USD", "EUR") == pytest.approx(1 / 1.2)
    assert fx_spot_conversion_factor({}, "CAD", "CAD") == 1.0


def test_spot_conversion_fails_closed_without_a_direct_quote_or_with_bad_quotes():
    with pytest.raises(ValueError, match="no direct or inverse FX spot"):
        fx_spot_conversion_factor({("EUR", "USD"): 1.2}, "GBP", "USD")
    with pytest.raises(ValueError, match="positive and finite"):
        fx_spot_conversion_factor({("EUR", "USD"): 0.0}, "USD", "EUR")
    with pytest.raises(ValueError, match="direct and inverse FX spots disagree"):
        fx_spot_conversion_factor(
            {("EUR", "USD"): 1.2, ("USD", "EUR"): 0.9}, "USD", "EUR",
        )


def test_selected_spot_graph_converts_through_configured_intermediary():
    quotes = {("EUR", "USD"): 1.1, ("USD", "SEK"): 10.0}
    assert fx_spot_conversion_path_factor(quotes, "SEK", "EUR") == pytest.approx(1 / 11)
    assert fx_spot_conversion_path_factor(quotes, "EUR", "SEK") == pytest.approx(11.0)


def test_selected_spot_graph_uses_shortest_route_and_rejects_ambiguity():
    assert fx_spot_conversion_path_factor(
        {("EUR", "USD"): 1.1, ("EUR", "GBP"): .8, ("GBP", "USD"): 1.375},
        "USD", "EUR",
    ) == pytest.approx(1 / 1.1)
    with pytest.raises(ValueError, match="equally short configured FX paths disagree"):
        fx_spot_conversion_path_factor(
            {("USD", "GBP"): .8, ("EUR", "GBP"): 1.25,
             ("USD", "JPY"): 100, ("EUR", "JPY"): 160}, "USD", "EUR",
        )
    with pytest.raises(ValueError, match="no configured FX conversion path"):
        fx_spot_conversion_path_factor({("EUR", "USD"): 1.1}, "SEK", "EUR")

def test_selected_fx_path_provenance_distinguishes_direct_inverse_and_cross_quotes():
    quotes = {("EUR","GBP"):.8, ("EUR","USD"):1.12, ("USD","GBP"):.7}
    route = resolve_fx_spot_conversion_path(quotes, "GBP","USD")
    assert route.factor == pytest.approx(1/.7)
    assert route.source_pairs == (("USD","GBP"),)
    del quotes[("USD","GBP")]
    via_reporting = resolve_fx_spot_conversion_path(quotes, "GBP","USD")
    assert via_reporting.factor == pytest.approx(1.12/.8)
    assert via_reporting.source_pairs == (("EUR","GBP"),("EUR","USD"))
