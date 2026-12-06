"""Bounded ORE adapters for the original MinimalSetup EUR and GBP/FX markets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path

import QuantLib as ql

from ingot.adapters.minimal_setup_market_source import _assemble_source_market
from ingot.curve_views import ModelClockCurveView
from ingot.errors import UnsupportedInputError
from ingot.market_builders.curve_views import build_two_node_quantlib_model_view
from ingot.market_types import BuiltMarket, MarketSnapshot


_EUR_SOURCE_SELECTOR = "libor"
_GBP_SOURCE_SELECTOR = "default"
_PINNED_GBP_SOURCE = {
    "ore.xml": "6c70f82ec28c02051b352f4c63b859e8fa15c4341b41347802f9fae74f4f0f98",
    "curveconfig.xml": "3570f2ab573292cc58311ba88c9f0c50972c6925614217984ec79fe659a01022",
    "conventions.xml": "0df963e4eb840944a7a1c4e8a48f11840cf56f52cccf111863cb7fef3c881f62",
    "todaysmarket.xml": "782a7b6a9bc7ee6ef9fe2bdf586a84ba9824f84d54634d379056749e811d44d3",
    "market_20160205_flat.txt": "8fcf97652cf938b692a777c05525d8664d46ab6cb1a973ececce4dfd5d66b85a",
}


@dataclass(frozen=True, slots=True)
class MinimalSetupEurClosure:
    """Source-bound closure for the original EUR direct-zero market roles."""

    snapshot: MarketSnapshot
    market: BuiltMarket
    selected_configuration: str
    resolved_configuration: str
    graph_digest: str
    source_hashes: tuple[tuple[str, str], ...]
    quote_residuals: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class MinimalSetupGbpFxClosure:
    """Source-bound GBP curves and raw EUR/GBP spot from original ORE inputs."""

    asof: date
    gbp1d: ql.YieldTermStructure
    gbp6m: ql.YieldTermStructure
    gbp_per_eur: float
    maturity: date
    quote_values: tuple[tuple[str, float], ...]
    quote_residuals: tuple[tuple[str, float], ...]
    named_roles: tuple[tuple[str, str], ...]
    source_hashes: tuple[tuple[str, str], ...]
    selected_configuration: str


def _validate_eur_zero_recipe(assembly: _SourceMarketAssembly) -> None:
    selected_ids = set(assembly.snapshot.currency_discount_curves.values()) | {
        assembly.snapshot.index_forward_curves["EUR-EURIBOR-6M"]}
    for curve_id in selected_ids:
        spec = assembly.snapshot.curve_specs[curve_id]
        convention = spec.zero_convention
        if (convention is None or convention.day_counter != "A360"
                or convention.compounding.lower() != "simple"
                or convention.tenor_calendar != "TARGET" or convention.spot_lag != 2
                or convention.spot_calendar != "TARGET"
                or convention.roll_convention.lower() != "following"
                or convention.end_of_month):
            raise UnsupportedInputError("selected EUR direct-zero convention differs from supported source")
        quote = spec.quote_specs[0]
        if quote.tenor != "1Y":
            raise UnsupportedInputError("selected EUR direct-zero source requires a one-year pillar")


def build_minimal_setup_eur_closure(source_input: Path, *,
                                    required_currencies: tuple[str, ...] = ("EUR",)
                                    ) -> MinimalSetupEurClosure:
    """Resolve the original EUR source roles through the ORE pricing selector."""
    if required_currencies != ("EUR",):
        raise UnsupportedInputError("bounded MinimalSetup EUR source closure requires explicit EUR")
    assembly = _assemble_source_market(
        source_input, required_currencies=("EUR",),
        required_indices=("EUR-EONIA", "EUR-EURIBOR-6M"),
        expected_selector=_EUR_SOURCE_SELECTOR, expected_resolved_configuration="default")
    if (assembly.pricing_role.selected_configuration != "default"
            or assembly.snapshot.index_forward_curves["EUR-EONIA"]
            != assembly.snapshot.currency_discount_curves["EUR"]
            or assembly.snapshot.index_forward_curves["EUR-EURIBOR-6M"]
            == assembly.snapshot.currency_discount_curves["EUR"]):
        raise UnsupportedInputError("selected EUR pricing roles differ from supported source topology")
    _validate_eur_zero_recipe(assembly)
    return MinimalSetupEurClosure(
        assembly.snapshot, assembly.market,
        assembly.pricing_role.requested_configuration,
        assembly.pricing_role.selected_configuration, assembly.graph_digest,
        assembly.source_hashes, assembly.quote_residuals)


def build_minimal_setup_gbp_fx_closure(source_input: Path) -> MinimalSetupGbpFxClosure:
    """Resolve the pinned GBP curves and EUR/GBP spot through ORE role mappings."""
    assembly = _assemble_source_market(
        source_input, required_currencies=("EUR", "GBP"),
        required_indices=("GBP-SONIA", "GBP-LIBOR-6M", "GBP-LIBOR-3M"),
        required_fx_pairs=(("EUR", "GBP"),),
        expected_selector=_GBP_SOURCE_SELECTOR,
        expected_resolved_configuration="default", pinned_source=_PINNED_GBP_SOURCE)
    snapshot = assembly.snapshot
    gbp_discount = snapshot.currency_discount_curves["GBP"]
    gbp_projection = snapshot.index_forward_curves["GBP-LIBOR-6M"]
    if (snapshot.index_forward_curves["GBP-SONIA"] != gbp_discount
            or snapshot.index_forward_curves["GBP-LIBOR-3M"] != gbp_projection
            or gbp_projection == gbp_discount):
        raise UnsupportedInputError("selected GBP discount and projection roles differ from supported topology")
    gbp_curve = assembly.market.discount_curves["GBP"]
    projection_curve = assembly.market.forwarding_curves["GBP-LIBOR-6M"]
    maturity = gbp_curve.nodes()[-1][0]
    maturity_date = date(maturity.year(), maturity.month(), maturity.dayOfMonth())
    quote_values = tuple((quote_id, value) for quote_id, value in snapshot.quote_values.items()
                         if quote_id.startswith("ZERO/RATE/GBP/") or quote_id == "FX/RATE/EUR/GBP")
    quote_residuals = tuple((quote_id, residual) for quote_id, residual in assembly.quote_residuals
                            if "/GBP/" in quote_id)
    role_values = (
        ("discount:GBP", f"Yield/GBP/{gbp_discount}"),
        ("forward:GBP-SONIA", snapshot.selected_market_role.objects[
            "IndexForwardingCurves"].values["GBP-SONIA"]),
        ("forward:GBP-LIBOR-6M", snapshot.selected_market_role.objects[
            "IndexForwardingCurves"].values["GBP-LIBOR-6M"]),
        ("forward:GBP-LIBOR-3M", snapshot.selected_market_role.objects[
            "IndexForwardingCurves"].values["GBP-LIBOR-3M"]),
        ("fx:EURGBP", snapshot.selected_market_role.objects["FxSpots"].values["EURGBP"]),
    )
    return MinimalSetupGbpFxClosure(
        snapshot.asof, gbp_curve, projection_curve,
        snapshot.fx_spots[("EUR", "GBP")], maturity_date,
        quote_values, quote_residuals, role_values,
        assembly.source_hashes, assembly.pricing_role.selected_configuration)


def minimal_setup_model_views(closure: MinimalSetupEurClosure, *, through_date: date):
    """Build source-clock views through the reusable QuantLib curve-view kernel."""
    if not isinstance(closure, MinimalSetupEurClosure):
        raise TypeError("actual MinimalSetup EUR source closure required")
    if isinstance(through_date, datetime) or not isinstance(through_date, date):
        raise ValueError("through_date must be a calendar date")
    if through_date <= closure.snapshot.asof:
        raise ValueError("explicit future through_date required")
    discount_curve = closure.market.discount_curves["EUR"]
    projection_curve = closure.market.forwarding_curves["EUR-EURIBOR-6M"]
    discount = build_two_node_quantlib_model_view(
        discount_curve, through_date=through_date,
        source_identity=sha256(repr((closure.graph_digest, closure.source_hashes,
                                     "discount:EUR")).encode()).hexdigest())
    projection = build_two_node_quantlib_model_view(
        projection_curve, through_date=through_date,
        source_identity=sha256(repr((closure.graph_digest, closure.source_hashes,
                                     "forward:EUR-EURIBOR-6M")).encode()).hexdigest())
    return discount, projection


__all__ = ["MinimalSetupEurClosure", "MinimalSetupGbpFxClosure",
           "build_minimal_setup_eur_closure", "build_minimal_setup_gbp_fx_closure",
           "minimal_setup_model_views"]
