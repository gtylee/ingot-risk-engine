"""Build the scoped raw-only volatility objects requested by known consumers."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_swap_index_terms
from ingot.adapters.market_inputs.exposure_ccs_surface_market import (
    CcsFxSpot, _calendar, _fx_surface, _market_quotes, _one, _swaption_surface,
)
from ingot.adapters.ore_capfloor_vol import (
    CapFloorQuoteSelection, _configured_index, _selected_axes, _source_spec,
    capfloor_stripping_discount_reference,
)
from ingot.adapters.ore_index_inputs import index_override
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves
from ingot.adapters.report_inputs.source_volatility_selection import (
    VolatilityDemand, selected_volatility_config,
)
from ingot.capfloor.calibration_grid import BoundOptionletCurves
from ingot.capfloor.stripping import build_bound_source_optionlets
from ingot.conventions.indices import resolve_index
from ingot.errors import UnsupportedInputError
from ingot.reports.market_calibration_volatility import (
    FxAtmVolatilityCalibration, IrVolatilityCalibration,
)


@dataclass(frozen=True, slots=True)
class VolatilityEvidence:
    """An actual built surface's metadata, or a proven native non-reporting ATM."""

    detail: IrVolatilityCalibration | FxAtmVolatilityCalibration | None
    status: Literal["COMPUTED", "NATIVE_NOT_REPORTED"]
    raw_quote_count: int
    max_abs_quote_residual: float | None
    curve_references: tuple[str, ...]

    def __post_init__(self) -> None:
        residual = self.max_abs_quote_residual
        if (self.status not in {"COMPUTED", "NATIVE_NOT_REPORTED"}
                or (self.detail is None) != (self.status == "NATIVE_NOT_REPORTED")
                or self.raw_quote_count <= 0
                or residual is not None and (not isfinite(residual) or residual < 0 or residual > 1e-12)):
            raise ValueError("invalid source volatility evidence")


def _curve(assembly, reference: str, currency: str | None = None):
    if (reference not in assembly.available_curves
            or (currency is not None and reference.split("/")[:2] != ["Yield", currency])):
        raise UnsupportedInputError(f"required source volatility curve {reference!r} is not built")
    return assembly.available_curves[reference]


def _build_swaption(assembly, config, conventions, selection, demands) -> VolatilityEvidence:
    ref = selection.object_reference
    market = assembly.ccs_calibration_market
    receipt = None if market is None else market.swaption_surfaces.get(ref)
    if receipt is None:
        receipt = _swaption_surface(
            ref, config, assembly.source_files["marketDataFile"], assembly.asof, assembly.source_sha256)
    surface = receipt.surface
    bindings = set()
    for demand in demands:
        role = assembly.roles[demand.selection.role].selector
        swap_indexes = role.objects["SwapIndexCurves"].values
        forward = role.objects["IndexForwardingCurves"].values
        for index in (receipt.short_swap_index_base, receipt.swap_index_base):
            terms = resolve_swap_index_terms(index, conventions, assembly.asof)
            discount_ref = forward.get(swap_indexes.get(index, ""), "")
            forward_ref = forward.get(terms.name, "")
            _curve(assembly, discount_ref, receipt.qualifier)
            _curve(assembly, forward_ref, receipt.qualifier)
            bindings.update((discount_ref, forward_ref))
    qtype = {ql.Normal: "Normal", ql.ShiftedLognormal: "ShiftedLognormal"}.get(surface.volatilityType())
    if qtype is None:
        raise UnsupportedInputError("unsupported constructed swaption volatility type")
    return VolatilityEvidence(
        IrVolatilityCalibration(ref, surface.dayCounter().name(), surface.calendar().name(), qtype),
        "COMPUTED", len(receipt.quote_keys) + len(receipt.shift_quote_keys),
        receipt.max_abs_quote_residual, tuple(sorted(bindings)),
    )


def _build_capfloor(assembly, root, config, conventions, selection, node) -> VolatilityEvidence:
    ref = selection.object_reference
    ccy = selection.object_key
    if ref.split("/")[1] != ccy:
        raise UnsupportedInputError("cap/floor reference currency differs from simulation key")
    index = _configured_index(node)
    convention = resolve_index(index)
    if convention.overnight or convention.currency != ccy or index_override(conventions, index):
        raise UnsupportedInputError("cap/floor report requires an unmodified term index")
    role = assembly.roles[selection.role].selector
    strip = capfloor_stripping_discount_reference(config, node, ccy)
    projection = role.objects["IndexForwardingCurves"].values.get(index, "")
    discount = role.objects["DiscountingCurves"].values.get(ccy, "")
    curves = BoundOptionletCurves(
        asof=assembly.asof, pricing_discount=_curve(assembly, discount, ccy),
        projection=_curve(assembly, projection, ccy), stripping_discount=_curve(assembly, strip, ccy),
    )
    spec = _source_spec(
        index, ccy, node, strip, projection,
        at_par_coupons=_use_at_par_coupons_curves(root.find("Setup")),
    )
    if (spec.input_type, spec.interpolate_on, spec.volatility_type,
            spec.effective_volatility_type) != ("TermVolatilities", "TermVolatilities", "Normal", "Normal"):
        raise UnsupportedInputError("cap/floor report requires the proved normal term-vol stripping method")
    expiries, strikes = _selected_axes(node)
    selector = CapFloorQuoteSelection(ccy, index, spec.rate_period, frozenset(expiries),
        frozenset(strikes), spec.volatility_type, spec.quote_includes_index_name)
    market_file = assembly.source_files["marketDataFile"]
    with market_file.open(encoding="utf-8") as stream:
        raw = (line.partition("#")[0].split() for line in stream)
        asof = assembly.asof.strftime("%Y%m%d")
        keys = {line[1] for line in raw
                if len(line) == 3 and line[0] == asof and selector.coordinate(line[1]) is not None}
    selector.validate_quotes(keys)
    quotes = _market_quotes(market_file, assembly.asof, keys, nonnegative=frozenset(keys))
    surface = build_bound_source_optionlets(curves=curves, quotes=quotes, spec=spec)
    return VolatilityEvidence(
        IrVolatilityCalibration(ref, surface.day_counter, _calendar(spec.calendar).name(),
                                surface.volatility_type, convention.tenor),
        "COMPUTED", len(quotes), None, tuple(sorted({strip, projection, discount})),
    )


def _build_fx(assembly, config, selection, node, demands) -> VolatilityEvidence:
    ref = selection.object_reference
    units, terms = ref.split("/")[1:3]
    pair = units + terms
    if any(d.selection.object_key != pair for d in demands):
        raise UnsupportedInputError("selected FX volatility and source pair differ")
    if _one(node, "Dimension") != "ATM":
        raise UnsupportedInputError("volatility calibration metadata only supports ATM FX")
    if (_one(node, "Conventions", required=False) or
            _one(node, "TimeWeighting", required=False)):
        raise UnsupportedInputError("explicit FX volatility conventions/time weighting are outside this report scope")
    if _one(node, "TimeInterpolation", required=False) not in {"", "V"}:
        raise UnsupportedInputError("nondefault FX time interpolation is outside this report scope")
    spot_ref = _one(node, "FXSpotID")
    if spot_ref != f"FX/{units}/{terms}":
        raise UnsupportedInputError("ATM FX calibration requires the source's direct pair spot")
    foreign = _one(node, "FXForeignCurveID", required=False)
    domestic = _one(node, "FXDomesticCurveID", required=False)
    if bool(foreign) != bool(domestic):
        raise UnsupportedInputError("one-sided FX yield link requires native in-ccy fallback")
    missing_links = not foreign
    roles = {name: bound.selector for name, bound in assembly.roles.items()}
    if missing_links:
        # ATM construction needs no explicit curve links. Bind the typed
        # builder to selected discounts for its dependency/provenance receipt.
        role = roles[selection.role].objects["DiscountingCurves"].values
        foreign, domestic = role.get(units, ""), role.get(terms, "")
    _curve(assembly, foreign)
    _curve(assembly, domestic)
    fcy, dcy = foreign.split("/")[1], domestic.split("/")[1]
    if {fcy, dcy} != {units, terms}:
        raise UnsupportedInputError("FX linked curves differ from the selected spot currencies")
    market = assembly.ccs_calibration_market
    built = None if market is None else market.fx_vol_surfaces.get(ref)
    if built is not None and (
            built.spot_reference != spot_ref or built.pair != pair
            or (built.configured_foreign_curve_reference, built.configured_domestic_curve_reference) !=
            ((None, None) if missing_links else (foreign, domestic))):
        raise UnsupportedInputError("built FX volatility does not match the selected source links")
    if built is None:
        built = _build_fx_surface(assembly, config, ref, spot_ref, pair, foreign, domestic, fcy, dcy, roles)
    if missing_links:
        return VolatilityEvidence(None, "NATIVE_NOT_REPORTED", len(built.quote_keys),
                                  built.max_abs_quote_residual, ())
    return VolatilityEvidence(
        FxAtmVolatilityCalibration(ref, built.surface.dayCounter().name(), built.calendar.name()),
        "COMPUTED", len(built.quote_keys), built.max_abs_quote_residual, (foreign, domestic),
    )


def _build_fx_surface(assembly, config, ref, spot_ref, pair, foreign, domestic, fcy, dcy, roles):
    market_file = assembly.source_files["marketDataFile"]
    key = f"FX/RATE/{pair[:3]}/{pair[3:]}"
    selected = _market_quotes(market_file, assembly.asof, {key})
    spot = CcsFxSpot(spot_ref, pair, key, selected[key])
    return _fx_surface(
        ref, config, market_file, assembly.asof, assembly.source_sha256,
        {spot_ref: spot}, foreign, domestic, fcy, dcy, roles,
    )


def build_selected_volatility(
    assembly, root: ET.Element, config: ET.Element, conventions: ET.Element,
    demands: tuple[VolatilityDemand, ...],
) -> VolatilityEvidence:
    """Deduplicate one physical source specification, then build with live curves."""
    selection = demands[0].selection
    section, ref = selection.object_type, selection.object_reference
    if any((d.selection.object_type, d.selection.object_reference) != (section, ref) for d in demands):
        raise UnsupportedInputError("ambiguous typed volatility object selection")
    node = selected_volatility_config(config, section, ref)
    if section == "SwaptionVolatilities":
        return _build_swaption(assembly, config, conventions, selection, demands)
    if section == "CapFloorVolatilities":
        return _build_capfloor(assembly, root, config, conventions, selection, node)
    return _build_fx(assembly, config, selection, node, demands)
