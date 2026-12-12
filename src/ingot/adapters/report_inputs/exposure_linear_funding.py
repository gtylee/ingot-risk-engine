"""Resolve the named source funding curves and reuse the funding kernel."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from typing import Literal, Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import (
    read_quotes, selected_curves, zero_definition,
)
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.conventions.daycounts import year_fraction
from ingot.curve_views import ContinuousCurveView
from ingot.errors import UnsupportedInputError
from ingot.funding.kernel import calculate_funding
from ingot.market_builders.zero_spread_curve import ZeroSpreadPoint, build_zero_spread_curve
from ingot.scenario_identity import ScenarioIdentity


def _curve_view(curve, identity: ScenarioIdentity, dates: tuple[date, ...],
                reference: str, source_sha256: Mapping[str, str]) -> ContinuousCurveView:
    """Bind source-dated discounts to the exposure integration grid only."""
    clock, asof = identity.day_counter, identity.clock_reference_date
    def time_from_date(day):
        return 0.0 if day == asof else year_fraction(clock, asof, day)
    times = tuple(time_from_date(day) for day in dates)
    values = tuple(float(curve.discount(ql.Date.from_date(day), True)) for day in dates)
    lookup = dict(zip(times, values))
    digest = sha256(repr((reference, sorted(source_sha256.items()), times, values)).encode()).hexdigest()
    return ContinuousCurveView(asof, clock, "exact_source_event_grid",
        times[-1], digest, time_from_date,
        lookup.__getitem__, tuple(zip(times, values)))


def resolve_funding_views(
    assembly: ExposureMarketAssembly, *, params: Mapping[str, str],
    identity: ScenarioIdentity, dates: tuple[date, ...],
    market_role: Literal["shared", "simulation"] = "shared",
    allow_one_sided: bool = False,
) -> tuple[ContinuousCurveView, ContinuousCurveView, ContinuousCurveView] | None:
    """Resolve source ZeroSpread curves against their selected base discount.

    Ordinary static linear XVA uses ORE's simulation TodayMarket selection.
    Other routes retain their existing shared-role scope until separately
    verified. Resolved selectors already implement per-name default fallback.
    """
    borrow, lend = params.get("fvaBorrowingCurve", ""), params.get("fvaLendingCurve", "")
    if not borrow and not lend:
        return None
    one_sided = bool(borrow) != bool(lend)
    if one_sided and (not allow_one_sided or market_role != "simulation"):
        raise UnsupportedInputError("funding requires both configured lending and borrowing curves")

    def references(role_name: str) -> tuple[str | None, str | None, str | None]:
        role = assembly.roles[role_name].selector
        yields = role.objects["YieldCurves"].values
        discounts = role.objects["DiscountingCurves"].values
        return discounts.get(identity.base_currency), yields.get(borrow), yields.get(lend)

    if market_role == "shared":
        role_names = ("pricing", "simulation")
        selected = references("pricing")
        if selected != references("simulation"):
            raise UnsupportedInputError(
                "split pricing/simulation funding bindings are unsupported for this XVA route")
    elif market_role == "simulation":
        role_names = ("simulation",)
        selected = references("simulation")
    else:
        raise ValueError(f"unknown funding market role: {market_role!r}")
    for name in (borrow, lend):
        # ORE's MarketImpl tries parseIborIndex before using the named yield
        # curve. The native parser accepts only two or three hyphen-separated
        # tokens, including indices declared with configurable currency codes.
        # Reserve that grammar rather than guessing from our smaller registry.
        if len(name.split("-")) in (2, 3) or any(
            name in assembly.roles[role].selector.objects["IndexForwardingCurves"].values
            for role in role_names
        ):
            raise UnsupportedInputError(
                f"funding alias {name!r} overlaps ORE's index namespace; "
                "use a distinct named YieldCurves alias instead")
    base_ref, borrow_ref, lend_ref = selected
    calibration = (assembly.ccs_calibration_market.curve_objects
                   if assembly.ccs_calibration_market is not None else {})
    available = {**calibration, **assembly.available_curves}
    if base_ref is None or base_ref not in available:
        raise UnsupportedInputError("selected funding role has no built base discount curve")
    curves_root = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    conventions = ET.fromstring(assembly.source_files["conventionsFile"].read_bytes())
    raw_market = assembly.source_files["marketDataFile"].read_bytes()
    ois = _curve_view(available[base_ref], identity, dates, base_ref, assembly.source_sha256)
    resolved = {}
    for side, name, reference in (("borrow", borrow, borrow_ref), ("lend", lend, lend_ref)):
        # The funding kernel's neutral curve is the selected base discount:
        # identical discount ratios yield exact zero on an unconfigured side.
        if not name:
            resolved[side] = ois
            continue
        parts = reference.split("/") if reference else ()
        if len(parts) != 3 or parts[0] != "Yield" or parts[1] != identity.base_currency:
            raise UnsupportedInputError(
                f"selected funding curve {name!r} has wrong or unavailable currency/role")
        curve_id = parts[-1]
        node = selected_curves(curves_root, (curve_id,))[curve_id]
        if (node.findtext("Currency") or "").strip() != identity.base_currency:
            raise UnsupportedInputError("selected funding curve definition has the wrong currency")
        quote_keys = tuple((child.text or "").strip()
                           for child in node.findall("./Segments/ZeroSpread/Quotes/Quote"))
        definition, dependencies = zero_definition(
            curve_id, node, conventions, read_quotes(raw_market,set(quote_keys),assembly.asof),
            assembly.asof,
        )
        if dependencies != {base_ref.rsplit("/",1)[-1]}:
            raise UnsupportedInputError("funding zero-spreads require the selected base discount curve")
        points = tuple(ZeroSpreadPoint(date.fromisoformat(row["maturity"]), row["spread"])
                       for row in definition["quotes"])
        curve = build_zero_spread_curve(
            available[base_ref], points, compounding=definition["compounding"],
            frequency=definition["frequency"])
        curve.enableExtrapolation()
        resolved[side] = _curve_view(curve, identity, dates, reference, assembly.source_sha256)
    return ois, resolved["borrow"], resolved["lend"]


def require_ordinary_one_sided_funding_scope(
    assembly: ExposureMarketAssembly, *, params: Mapping[str, str],
    classic_sensitivity_base: bool, active_csa: bool,
) -> bool:
    """Validate the deliberately narrow scope for a single named funding side."""
    borrow, lend = params.get("fvaBorrowingCurve", ""), params.get("fvaLendingCurve", "")
    one_sided = bool(borrow) != bool(lend)
    if one_sided:
        if (classic_sensitivity_base or active_csa
                or params.get("calculationType", "Symmetric") != "Symmetric"
                or not set(assembly.product_types) <= {"Swap", "FxForward"}):
            raise UnsupportedInputError(
                "one-sided funding is supported only for inactive symmetric ordinary IRS/FXF")
        from ingot.adapters.product_inputs.exposure_trade_partition import (
            ExposureTradeKind, partition_exposure_portfolio,
        )
        kinds = partition_exposure_portfolio(assembly).kinds
        if not kinds <= {ExposureTradeKind.TERM_SWAP, ExposureTradeKind.FX_FORWARD}:
            raise UnsupportedInputError(
                "one-sided funding is supported only for inactive symmetric ordinary IRS/FXF")
    return one_sided


def resolve_ordinary_linear_funding_views(
    assembly: ExposureMarketAssembly, *, params: Mapping[str, str],
    identity: ScenarioIdentity, dates: tuple[date, ...], classic_sensitivity_base: bool,
    active_csa: bool = False,
) -> tuple[ContinuousCurveView, ContinuousCurveView, ContinuousCurveView] | None:
    """Open split roles only on the independently verified ordinary route."""
    role: Literal["shared", "simulation"] = "shared"
    borrow, lend = params.get("fvaBorrowingCurve", ""), params.get("fvaLendingCurve", "")
    one_sided = require_ordinary_one_sided_funding_scope(
        assembly, params=params, classic_sensitivity_base=classic_sensitivity_base,
        active_csa=active_csa)
    if one_sided:
        role = "simulation"
    if (not classic_sensitivity_base and params.get("calculationType", "Symmetric") == "Symmetric"
            and borrow and lend
            and set(assembly.product_types) <= {"Swap", "FxForward"}):
        from ingot.adapters.product_inputs.exposure_trade_partition import (
            ExposureTradeKind, partition_exposure_portfolio,
        )
        kinds = partition_exposure_portfolio(assembly).kinds
        if kinds <= {ExposureTradeKind.TERM_SWAP, ExposureTradeKind.FX_FORWARD}:
            role = "simulation"
    return resolve_funding_views(assembly, params=params, identity=identity, dates=dates,
                                 market_role=role, allow_one_sided=one_sided)


def funding_adjustments(*, views, identity, dates, signed_marks, numeraires,
                        counterparty_survival, own_survival) -> Mapping[str, float]:
    """Compute all six named native funding fields from resolved curves and raw marks."""
    suffixes = {"joint": "", "counterparty": "exOwnSP", "none": "exAllSP"}
    if views is None:
        return {name+suffix: 0.0 for suffix in suffixes.values() for name in ("FBA","FCA")}
    ois, borrow, lend = views
    result = {}
    for mode, suffix in suffixes.items():
        values = calculate_funding(
            identity=identity, marks_identity=identity, numeraire_identity=identity,
            dates=dates, path_ids=identity.path_ids, signed_marks=signed_marks,
            numeraires=numeraires, ois_curve=ois, borrow_curve=borrow, lend_curve=lend,
            counterparty_survival=counterparty_survival, own_survival=own_survival,
            survival_mode=mode,
        )
        result["FBA"+suffix] = values.fba
        result["FCA"+suffix] = values.fca
    return result
