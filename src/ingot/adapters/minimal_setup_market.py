"""Bounded ORE adapters for the original MinimalSetup EUR and GBP/FX markets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.minimal_setup_market_source import (
    _SourceMarketAssembly, _assemble_source_market,
)
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.curve_views import ModelClockCurveView
from ingot.errors import UnsupportedInputError
from ingot.market_builders.curve_views import build_two_node_quantlib_model_view
from ingot.market_types import BuiltMarket, MarketSnapshot


_EUR_SOURCE_SELECTOR = "libor"
_GBP_SOURCE_SELECTOR = "default"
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


@dataclass(frozen=True, slots=True)
class MinimalSetupRoleMarketContext:
    """Economics resolved once for one explicitly selected ORE market role."""

    role_name: str
    role_signature: tuple
    eur: MinimalSetupEurClosure
    gbp_fx: MinimalSetupGbpFxClosure

    def __post_init__(self) -> None:
        if (not self.role_name or not self.role_signature
                or self.eur.snapshot.asof != self.gbp_fx.asof
                or dict(self.eur.source_hashes) != dict(self.gbp_fx.source_hashes)
                or self.eur.snapshot.selected_market_role is None
                or self.eur.snapshot.selected_market_role.role != self.role_name
                or self.gbp_fx.selected_configuration != self.eur.resolved_configuration):
            raise ValueError("MinimalSetup role context has inconsistent market economics")


@dataclass(frozen=True, slots=True)
class MinimalSetupRunMarketContext:
    """Immutable run-scoped resolved markets, kept separate by selected role."""

    entrypoint: Path
    source_sha256: tuple[tuple[str, str], ...]
    roles: Mapping[str, MinimalSetupRoleMarketContext]

    def __post_init__(self) -> None:
        source = tuple(sorted((str(name), str(digest)) for name, digest in self.source_sha256))
        roles = dict(self.roles)
        source_by_name = dict(source)
        if (not source or len({name for name, _ in source}) != len(source)
                or any(len(digest) != 64 for _, digest in source)
                or not roles or set(roles) != {value.role_name for value in roles.values()}
                or any(dict(value.eur.source_hashes) != dict(value.gbp_fx.source_hashes)
                       for value in roles.values())
                or any(source_by_name.get(name) != digest
                       for value in roles.values()
                       for name, digest in value.eur.source_hashes)):
            raise ValueError("MinimalSetup run market context is incomplete")
        object.__setattr__(self, "entrypoint", Path(self.entrypoint).resolve())
        object.__setattr__(self, "source_sha256", source)
        object.__setattr__(self, "roles", MappingProxyType(roles))

    def validate(self, request: MinimalSetupRequest) -> None:
        request.validate_source_files()
        if (request.ore_file != self.entrypoint
                or tuple(sorted(request.source_sha256.items())) != self.source_sha256):
            raise ValueError("MinimalSetup run market context belongs to different source bytes")
        for name, context in self.roles.items():
            selected = request.resolved_market_roles.get(name)
            if selected is None or _role_signature(selected) != context.role_signature:
                raise ValueError(f"MinimalSetup market role changed after resolution: {name}")

    def role(self, role_name: str) -> MinimalSetupRoleMarketContext:
        try:
            return self.roles[role_name]
        except KeyError as exc:
            raise ValueError(f"MinimalSetup run context has no selected {role_name!r} market role") from exc

def _role_signature(role) -> tuple:
    return (role.role, role.requested_configuration, role.selected_configuration,
            tuple((section, mapping.selected_id,
                   tuple(sorted(mapping.values.items())),
                   tuple(sorted(mapping.source_ids.items())))
                  for section, mapping in sorted(role.objects.items())))


def _validate_eur_zero_recipe(assembly: _SourceMarketAssembly) -> None:
    selected_ids = {
        assembly.snapshot.currency_discount_curves["EUR"],
        assembly.snapshot.index_forward_curves["EUR-EURIBOR-6M"],
    }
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


def _eur_closure_from_assembly(assembly: _SourceMarketAssembly) -> MinimalSetupEurClosure:
    snapshot = assembly.snapshot
    if (snapshot.index_forward_curves["EUR-EONIA"]
            != snapshot.currency_discount_curves["EUR"]
            or snapshot.index_forward_curves["EUR-EURIBOR-6M"]
            == snapshot.currency_discount_curves["EUR"]):
        raise UnsupportedInputError("selected EUR pricing roles differ from supported source topology")
    _validate_eur_zero_recipe(assembly)
    role = assembly.pricing_role
    return MinimalSetupEurClosure(
        snapshot, assembly.market, role.requested_configuration,
        role.selected_configuration, assembly.graph_digest,
        assembly.source_hashes, assembly.quote_residuals)


def _gbp_fx_closure_from_assembly(
    assembly: _SourceMarketAssembly,
) -> MinimalSetupGbpFxClosure:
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
        snapshot.asof, gbp_curve, projection_curve, snapshot.fx_spots[("EUR", "GBP")],
        maturity_date, quote_values, quote_residuals, role_values,
        assembly.source_hashes, assembly.pricing_role.selected_configuration)


def build_minimal_setup_run_market_context(
    request: MinimalSetupRequest,
    *, role_names: tuple[str, ...] = ("pricing", "lgmcalibration", "fxcalibration"),
) -> MinimalSetupRunMarketContext:
    """Resolve one full source market per selected role for a single ORE run.

    Each role is built independently from its selected mappings. EUR and GBP
    views within a role share one parsed snapshot and one QL market build.
    """
    if not isinstance(request, MinimalSetupRequest):
        raise TypeError("a resolved MinimalSetupRequest is required")
    request.validate_source_files()
    if not role_names or len(set(role_names)) != len(role_names):
        raise ValueError("MinimalSetup run context requires unique explicit market roles")
    contexts: dict[str, MinimalSetupRoleMarketContext] = {}
    for role_name in role_names:
        role = request.resolved_market_roles.get(role_name)
        if role is None:
            raise UnsupportedInputError(f"MinimalSetup has no resolved {role_name!r} market role")
        assembly = _assemble_source_market(
            request,
            required_currencies=("EUR", "GBP"),
            required_indices=("EUR-EONIA", "EUR-EURIBOR-6M", "GBP-SONIA",
                              "GBP-LIBOR-6M", "GBP-LIBOR-3M"),
            required_fx_pairs=(("EUR", "GBP"),),
            expected_selector=None,
            expected_resolved_configuration=role.selected_configuration,
            market_role_name=role_name,
        )
        contexts[role_name] = MinimalSetupRoleMarketContext(
            role_name, _role_signature(role), _eur_closure_from_assembly(assembly),
            _gbp_fx_closure_from_assembly(assembly))
    return MinimalSetupRunMarketContext(
        request.ore_file, tuple(sorted(request.source_sha256.items())), contexts)


def build_minimal_setup_eur_closure(source_input: Path | MinimalSetupRequest, *,
                                    required_currencies: tuple[str, ...] = ("EUR",),
                                    market_role_name: str = "pricing",
                                    ) -> MinimalSetupEurClosure:
    """Resolve the original EUR source roles through the ORE pricing selector."""
    if required_currencies != ("EUR",):
        raise UnsupportedInputError("bounded MinimalSetup EUR source closure requires explicit EUR")
    direct_request = isinstance(source_input, MinimalSetupRequest)
    assembly = _assemble_source_market(
        source_input, required_currencies=("EUR",),
        required_indices=("EUR-EONIA", "EUR-EURIBOR-6M"),
        expected_selector=None if direct_request else _EUR_SOURCE_SELECTOR,
        expected_resolved_configuration="default",
        market_role_name=market_role_name)
    if assembly.pricing_role.selected_configuration != "default":
        raise UnsupportedInputError("selected EUR pricing roles differ from supported source topology")
    return _eur_closure_from_assembly(assembly)


def build_minimal_setup_gbp_fx_closure(
    source_input: Path | MinimalSetupRequest,
    *, market_role_name: str = "pricing",
) -> MinimalSetupGbpFxClosure:
    """Resolve the pinned GBP curves and EUR/GBP spot through ORE role mappings."""
    direct_request = isinstance(source_input, MinimalSetupRequest)
    assembly = _assemble_source_market(
        source_input, required_currencies=("EUR", "GBP"),
        required_indices=("GBP-SONIA", "GBP-LIBOR-6M", "GBP-LIBOR-3M"),
        required_fx_pairs=(("EUR", "GBP"),),
        expected_selector=None if direct_request else _GBP_SOURCE_SELECTOR,
        expected_resolved_configuration="default", market_role_name=market_role_name)
    return _gbp_fx_closure_from_assembly(assembly)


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
        discount_curve, role="discount", through_date=through_date,
        source_identity=sha256(repr((closure.graph_digest, closure.source_hashes,
                                     "discount:EUR")).encode()).hexdigest(),
        jump_factors=())
    projection = build_two_node_quantlib_model_view(
        projection_curve, role="projection", through_date=through_date,
        source_identity=sha256(repr((closure.graph_digest, closure.source_hashes,
                                     "forward:EUR-EURIBOR-6M")).encode()).hexdigest(),
        jump_factors=())
    return discount, projection


__all__ = ["MinimalSetupEurClosure", "MinimalSetupGbpFxClosure",
           "MinimalSetupRoleMarketContext", "MinimalSetupRunMarketContext",
           "build_minimal_setup_run_market_context",
           "build_minimal_setup_eur_closure", "build_minimal_setup_gbp_fx_closure",
           "minimal_setup_model_views"]
