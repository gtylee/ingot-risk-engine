"""Source-bound MinimalSetup market closure for the configured model currencies."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.minimal_setup_market_source import (
    _SourceMarketAssembly, _assemble_source_market,
)
from ingot.adapters.model_inputs.minimal_setup import (
    MinimalSetupRunModelContext, resolve_minimal_setup_run_model_context,
)
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.conventions.indices import resolve_index
from ingot.curve_views import ModelClockCurveView
from ingot.errors import UnsupportedInputError
from ingot.market_builders.quantlib_curve_mapping import (
    QuantLibCurveMapping, map_quantlib_yield_curve,
)
from ingot.market_types import BuiltMarket, MarketSnapshot, ResolvedMarketRole


def _configured_role(source_root: Path, role_name: str) -> ResolvedMarketRole:
    try:
        root = ET.parse(source_root / "ore.xml").getroot()
        return resolve_market_roles(root, source_root / "todaysmarket.xml")[role_name]
    except (KeyError, ET.ParseError, OSError, ValueError) as exc:
        raise UnsupportedInputError(
            f"MinimalSetup selected market role {role_name!r} is unavailable: {exc}") from exc


def _curve_economics(curve) -> tuple:
    reference = curve.referenceDate()
    maximum = curve.maxDate()
    start, end = reference.serialNumber(), maximum.serialNumber()
    nodes = tuple((item.serialNumber(), float(value)) for item, value in curve.nodes())
    daily_discounts = tuple(
        (serial, float(curve.discount(ql.Date(serial))))
        for serial in range(start, end + 1)
    )
    try:
        beyond_max = float(curve.discount(ql.Date(end + 1)))
    except RuntimeError:
        beyond_max = None
    return (curve.dayCounter().name(), start, end, nodes,
            bool(curve.allowsExtrapolation()), daily_discounts, beyond_max)


def _market_economics(market: BuiltMarket) -> tuple:
    return (
        market.asof, market.base_currency,
        tuple((name, _curve_economics(curve))
              for name, curve in market.discount_curves.items()),
        tuple((name, _curve_economics(curve))
              for name, curve in market.forwarding_curves.items()),
        tuple(market.fx_spots_asof.items()),
        tuple(market.fixings.items()),
        tuple(market.index_overrides.items()),
        market.provenance,
    )


@dataclass(frozen=True, slots=True)
class MinimalSetupCurrencyCurveViews:
    """Discount and projection mappings bound to one selected currency/index role."""

    currency: str
    index_name: str
    discount_reference: str
    projection_reference: str
    role: ResolvedMarketRole
    source_hashes: tuple[tuple[str, str], ...]
    simulation_sha256: str
    discount_mapping: QuantLibCurveMapping
    projection_mapping: QuantLibCurveMapping

    def __post_init__(self) -> None:
        hashes = tuple(sorted(self.source_hashes))
        discount = self.role.objects["DiscountingCurves"].values.get(self.currency)
        projection = self.role.objects["IndexForwardingCurves"].values.get(self.index_name)
        identity = sha256(repr((hashes, self.simulation_sha256, self.role, self.discount_reference,
                                self.index_name, self.projection_reference)).encode()).hexdigest()
        if (discount != self.discount_reference or projection != self.projection_reference
                or self.discount_mapping.role != "discount"
                or self.projection_mapping.role != "projection"
                or self.discount_mapping.snapshot.source_identity
                   != f"minimal-setup:{identity}:{self.discount_reference}"
                or self.projection_mapping.snapshot.source_identity
                   != f"minimal-setup:{identity}:{self.projection_reference}"
                or self.discount_mapping.snapshot.reference_date
                   != self.projection_mapping.snapshot.reference_date
                or self.discount_mapping.snapshot.through_date
                   != self.projection_mapping.snapshot.through_date
                or resolve_index(self.index_name).currency != self.currency
                or not hashes
                or len(self.simulation_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.simulation_sha256)
                or any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
                       for _, value in hashes)):
            raise ValueError("MinimalSetup currency curve views differ from selected market roles")
        object.__setattr__(self, "source_hashes", hashes)

    @property
    def discount_curve(self) -> ModelClockCurveView:
        return self.discount_mapping.view

    @property
    def projection_curve(self) -> ModelClockCurveView:
        return self.projection_mapping.view

    def validate(self, market: "MinimalSetupConfiguredMarket") -> None:
        market.validate()
        if (market.selected_role != self.role
                or tuple(sorted(market.source_hashes)) != self.source_hashes
                or market.simulation_sha256 != self.simulation_sha256
                or f"Yield/{self.currency}/{market.discount_curve_ids.get(self.currency)}"
                   != self.discount_reference
                or f"Yield/{self.currency}/{market.projection_curve_ids.get(self.index_name)}"
                   != self.projection_reference):
            raise ValueError("currency curve views belong to another configured market")
        self.discount_mapping.assert_source_unchanged(
            market.market.discount_curves[self.currency])
        self.projection_mapping.assert_source_unchanged(
            market.market.forwarding_curves[self.index_name])


@dataclass(frozen=True, slots=True)
class MinimalSetupConfiguredMarket:
    """Validated curve closure selected by one ORE market role and model currency order."""

    source_root: Path
    simulation_sha256: str
    role_name: str
    selected_role: ResolvedMarketRole
    currency_order: tuple[str, ...]
    fx_pairs: tuple[tuple[str, str], ...]
    snapshot: MarketSnapshot
    market: BuiltMarket
    source_hashes: tuple[tuple[str, str], ...]
    quote_residuals: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        hashes = tuple(sorted((str(name), str(value)) for name, value in self.source_hashes))
        discounts = dict(self.snapshot.currency_discount_curves)
        forwards = dict(self.snapshot.index_forward_curves)
        expected_pairs = tuple(self.snapshot.fx_spots)
        selected = self.snapshot.selected_market_role
        if (len(self.simulation_sha256) != 64 or not self.role_name
                or len(self.currency_order) != 2
                or len(set(self.currency_order)) != 2
                or tuple(discounts) != self.currency_order
                or not forwards
                or set(discounts) != set(self.currency_order)
                or any(not any(index.startswith(f"{currency}-")
                               for index in forwards)
                       for currency in self.currency_order)
                or expected_pairs != self.fx_pairs
                or self.fx_pairs != ((self.currency_order[0], self.currency_order[1]),)
                or selected is None
                or selected.role != self.role_name
                or selected != self.selected_role
                or len(hashes) != len({name for name, _ in hashes})
                or not hashes
                or any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
                       for _, value in hashes)
                or any(not isfinite(value) for _, value in self.quote_residuals)):
            raise ValueError("configured MinimalSetup market closure is internally inconsistent")
        object.__setattr__(self, "source_root", Path(self.source_root).resolve())
        object.__setattr__(self, "currency_order", tuple(self.currency_order))
        object.__setattr__(self, "fx_pairs", tuple(self.fx_pairs))
        object.__setattr__(self, "source_hashes", hashes)
        object.__setattr__(self, "quote_residuals", tuple(self.quote_residuals))

    @property
    def discount_curve_ids(self) -> Mapping[str, str]:
        return self.snapshot.currency_discount_curves

    @property
    def projection_curve_ids(self) -> Mapping[str, str]:
        return self.snapshot.index_forward_curves

    def currency_curve_views(
        self, currency: str, index_name: str, *, through_date: date,
    ) -> MinimalSetupCurrencyCurveViews:
        """Map selected QL roles to shared ACT/365F model-clock views."""
        self.validate()
        code = currency.strip().upper()
        index = index_name.strip().upper()
        if code not in self.currency_order:
            raise UnsupportedInputError(f"configured market has no currency {code!r}")
        if index not in self.snapshot.index_forward_curves:
            raise UnsupportedInputError(f"configured market has no selected index {index!r}")
        if resolve_index(index).currency != code:
            raise UnsupportedInputError("selected projection index belongs to another currency")
        discount_reference = f"Yield/{code}/{self.discount_curve_ids[code]}"
        projection_reference = f"Yield/{code}/{self.projection_curve_ids[index]}"
        identity = sha256(repr((self.source_hashes, self.simulation_sha256, self.selected_role,
                                discount_reference, index, projection_reference)).encode()).hexdigest()
        discount_source = self.market.discount_curves[code]
        projection_source = self.market.forwarding_curves[index]
        discount = map_quantlib_yield_curve(
            discount_source, role="discount", through_date=through_date,
            source_identity=f"minimal-setup:{identity}:{discount_reference}",
            allow_extrapolation=bool(discount_source.allowsExtrapolation()),
            jump_factors=(),
        )
        projection = map_quantlib_yield_curve(
            projection_source, role="projection", through_date=through_date,
            source_identity=f"minimal-setup:{identity}:{projection_reference}",
            allow_extrapolation=bool(projection_source.allowsExtrapolation()),
            jump_factors=(),
        )
        return MinimalSetupCurrencyCurveViews(
            code, index, discount_reference, projection_reference,
            self.selected_role, self.source_hashes, self.simulation_sha256,
            discount, projection,
        )

    def validate(self, model_context: MinimalSetupRunModelContext | None = None) -> None:
        context = (resolve_minimal_setup_run_model_context(self.source_root)
                   if model_context is None else model_context)
        context.validate_source_input(self.source_root)
        if (context.source_simulation_sha256 != self.simulation_sha256
                or context.model.cross_asset.currencies != self.currency_order):
            raise ValueError("configured market closure belongs to another source model")
        for name, expected in self.source_hashes:
            path = self.source_root / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"configured market source is not a regular file: {name}")
            try:
                actual = sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ValueError(f"configured market source disappeared: {name}") from exc
            if actual != expected:
                raise ValueError(f"configured market source changed after resolution: {name}")
        if _configured_role(self.source_root, self.role_name) != self.selected_role:
            raise ValueError(f"configured market role changed after resolution: {self.role_name}")
        source_role = self.selected_role
        fresh = _assemble_source_market(
            self.source_root, required_currencies=self.currency_order,
            required_indices=tuple(self.snapshot.index_forward_curves),
            required_fx_pairs=self.fx_pairs,
            expected_selector=source_role.requested_configuration,
            expected_resolved_configuration=source_role.selected_configuration,
            market_role_name=self.role_name,
        )
        if (fresh.snapshot != self.snapshot
                or tuple(sorted(fresh.source_hashes)) != self.source_hashes
                or fresh.quote_residuals != self.quote_residuals
                or _market_economics(fresh.market) != _market_economics(self.market)):
            raise ValueError("configured market economics differ from the selected raw source")


def build_minimal_setup_configured_market(
    source_root: str | Path, *, market_role_name: str = "pricing",
    model_context: MinimalSetupRunModelContext | None = None,
) -> MinimalSetupConfiguredMarket:
    """Build source-selected discount, projection, and FX roles for a two-currency model.

    The supported curve recipe remains the source adapter's direct-zero recipe.
    Currency order, index identifiers, FX orientation, market selector, and curve
    identifiers come from the bound simulation and ORE market configuration.
    """
    root = Path(source_root).resolve()
    context = (resolve_minimal_setup_run_model_context(root)
               if model_context is None else model_context)
    context.validate_source_input(root)
    model = context.model.cross_asset
    role = _configured_role(root, market_role_name)
    currencies = model.currencies
    mapped_indices = role.objects["IndexForwardingCurves"].values
    required_indices: list[str] = []
    for name in mapped_indices:
        if not name.startswith(tuple(f"{currency}-" for currency in currencies)):
            continue
        try:
            index_currency = resolve_index(name).currency
        except ValueError as exc:
            raise UnsupportedInputError(
                f"selected model index {name!r} has no supported QuantLib convention") from exc
        if index_currency not in currencies:
            raise UnsupportedInputError(
                f"selected model index {name!r} resolves to another currency")
        required_indices.append(name)
    if not required_indices:
        raise UnsupportedInputError("selected market role has no supported model index mappings")
    required_pairs = tuple(
        (model.domestic_currency, fx.foreign_currency) for fx in model.fx_models
    )
    assembly = _assemble_source_market(
        root, required_currencies=currencies,
        required_indices=tuple(sorted(required_indices)),
        required_fx_pairs=required_pairs, expected_selector=None,
        expected_resolved_configuration=role.selected_configuration,
        market_role_name=market_role_name,
    )
    return MinimalSetupConfiguredMarket(
        root, context.source_simulation_sha256, market_role_name,
        assembly.snapshot.selected_market_role, currencies, required_pairs,
        assembly.snapshot, assembly.market, assembly.source_hashes,
        assembly.quote_residuals,
    )


__all__ = ["MinimalSetupConfiguredMarket", "MinimalSetupCurrencyCurveViews",
           "build_minimal_setup_configured_market"]
