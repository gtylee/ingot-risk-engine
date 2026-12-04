from __future__ import annotations

from decimal import Decimal

import pytest

from ingot.risk_factors import (
    AmbiguousRiskFactorError,
    BuiltNodeKey,
    DuplicateRiskFactorError,
    OREFactorLabel,
    ORELayout,
    ORELayoutEntry,
    QuoteKey,
    RiskFactorDefinition,
    RiskFactorKey,
    RiskFactorRegistry,
    UnknownRiskFactorError,
)


def definition(key: RiskFactorKey, source: QuoteKey | BuiltNodeKey | None = None) -> RiskFactorDefinition:
    return RiskFactorDefinition(key, "forward_rate", "decimal", "EUR", "interest_rate",
                                source or BuiltNodeKey("curve:EUR-OIS"))


def test_key_canonicalizes_coordinates_and_preserves_fx_orientation() -> None:
    first = RiskFactorKey("ir-swaption-volatility", "EUR-EURIBOR-6M",
                          {"Tenor": "5Y", "expiry": "10Y", "strike": 0.02})
    second = RiskFactorKey("IR_SWAPTION_VOLATILITY", "EUR-EURIBOR-6M",
                           (("strike", 0.02), ("expiry", "10Y"), ("tenor", "5Y")))
    assert first == second
    assert first.coordinate == (("expiry", "10Y"), ("strike", "0.02"), ("tenor", "5Y"))
    assert first.coordinate_type("strike") == "number"
    assert RiskFactorKey("FX_SPOT", "EURUSD") == RiskFactorKey("FX_SPOT", "EUR/USD")
    assert RiskFactorKey("FX_SPOT", "EUR/USD") != RiskFactorKey("FX_SPOT", "USD/EUR")
    assert QuoteKey("EUR/market") != BuiltNodeKey("EUR/market")


def test_numeric_coordinates_normalize_by_type_and_coordinate_only_resolution_filters() -> None:
    integer = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M", {"strike": 2})
    floating = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M", {"strike": 2.0})
    decimal = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M", {"strike": Decimal("2.000")})
    text = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M", {"strike": "2"})
    assert integer == floating == decimal
    assert integer != text
    assert integer.coordinate_type("strike") == "number"
    assert text.coordinate_type("strike") == "text"
    typed_registry = RiskFactorRegistry([definition(integer), definition(text)])
    assert typed_registry.resolve("SWAPTION_VOLATILITY", coordinate={"strike": 2.0}).key == integer
    assert typed_registry.resolve("SWAPTION_VOLATILITY", coordinate={"strike": "2"}).key == text

    ten_year = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M",
                             {"expiry": "10Y", "tenor": "5Y"})
    five_year = RiskFactorKey("SWAPTION_VOLATILITY", "USD-SOFR-3M",
                              {"expiry": "5Y", "tenor": "5Y"})
    registry = RiskFactorRegistry([definition(ten_year), definition(five_year)])
    assert registry.resolve("SWAPTION_VOLATILITY", coordinate={"expiry": "10Y"}).key == ten_year
    another_ten_year = RiskFactorKey("SWAPTION_VOLATILITY", "GBP-SONIA-1M",
                                     {"expiry": "10Y", "tenor": "10Y"})
    ambiguous_registry = RiskFactorRegistry([definition(ten_year), definition(another_ten_year)])
    with pytest.raises(AmbiguousRiskFactorError):
        ambiguous_registry.resolve("SWAPTION_VOLATILITY", coordinate={"expiry": "10Y"})


def test_registry_order_digest_and_ore_round_trip_are_deterministic() -> None:
    eur_curve = RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": "5Y"})
    index_curve = RiskFactorKey("INDEX_CURVE", "EUR-EURIBOR-6M", {"pillar": "2Y"})
    swaption = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M",
                             {"expiry": "10Y", "tenor": "5Y", "strike": "ATM"})
    fx = RiskFactorKey("FX_SPOT", "EUR/USD")
    definitions = [definition(key, QuoteKey(f"quote:{key.qualifier}")) for key in
                   (eur_curve, index_curve, swaption, fx)]
    entries = [
        ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), eur_curve),
        ORELayoutEntry(OREFactorLabel("IndexCurve", "EUR-EURIBOR-6M", 3), index_curve),
        ORELayoutEntry(OREFactorLabel("SwaptionVolatility", "EUR-EURIBOR-6M", 17), swaption),
        ORELayoutEntry(OREFactorLabel("FXSpot", "EURUSD", 0), fx),
    ]
    first = RiskFactorRegistry(definitions, [ORELayout("ore-layout-v1", entries)])
    second = RiskFactorRegistry(reversed(definitions), [ORELayout("ore-layout-v1", reversed(entries))])

    assert first.order == second.order == tuple(sorted((eur_curve, index_curve, swaption, fx), key=lambda k: k.sort_key))
    assert first.digest == second.digest
    assert first.encode(swaption) == OREFactorLabel("SwaptionVolatility", "EUR-EURIBOR-6M", 17)
    decoded = first.decode("IndexCurve", "EUR-EURIBOR-6M", 3, "ore-layout-v1")
    assert decoded.key == index_curve
    assert decoded.key.qualifier == "EUR-EURIBOR-6M"
    assert first.decode("SwaptionVolatility", "EUR-EURIBOR-6M", 17,
                        "ore-layout-v1").key.coordinate_value("expiry") == "10Y"


def test_unknown_duplicate_and_ambiguous_queries_fail_closed() -> None:
    a = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M", {"expiry": "5Y", "tenor": "2Y"})
    b = RiskFactorKey("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M", {"expiry": "10Y", "tenor": "2Y"})
    registry = RiskFactorRegistry([definition(a), definition(b)])
    with pytest.raises(AmbiguousRiskFactorError):
        registry.resolve("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M")
    assert registry.resolve("SWAPTION_VOLATILITY", "EUR-EURIBOR-6M",
                            {"expiry": "10Y", "tenor": "2Y"}).key == b
    with pytest.raises(UnknownRiskFactorError):
        registry.resolve(RiskFactorKey("DISCOUNT_CURVE", "GBP"))
    with pytest.raises(DuplicateRiskFactorError):
        RiskFactorRegistry([definition(a), definition(a)])
    with pytest.raises(ValueError, match="duplicate ORE label"):
        ORELayout("bad", [ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), a),
                           ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), b)])


def test_multiple_layouts_require_explicit_version_and_unknown_labels_are_rejected() -> None:
    key = RiskFactorKey("DISCOUNT_CURVE", "EUR")
    layouts = [
        ORELayout("v1", [ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 0), key)]),
        ORELayout("v2", [ORELayoutEntry(OREFactorLabel("DiscountCurve", "EUR", 2), key)]),
    ]
    registry = RiskFactorRegistry([definition(key)], layouts)
    with pytest.raises(AmbiguousRiskFactorError):
        registry.encode(key)
    with pytest.raises(AmbiguousRiskFactorError):
        registry.decode("DiscountCurve", "EUR", 0)
    assert registry.encode(key, "v2").index == 2
    with pytest.raises(UnknownRiskFactorError):
        registry.decode("DiscountCurve", "EUR", 99, "v2")
    with pytest.raises(DuplicateRiskFactorError):
        RiskFactorRegistry([definition(key)], [layouts[0], layouts[0]])
