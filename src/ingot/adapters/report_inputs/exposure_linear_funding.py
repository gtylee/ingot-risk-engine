"""Resolve the named source funding curves and reuse the funding kernel."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from typing import Mapping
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
) -> tuple[ContinuousCurveView, ContinuousCurveView, ContinuousCurveView] | None:
    """Resolve named YieldCurves, including explicit ZeroSpread source dependencies."""
    borrow, lend = params.get("fvaBorrowingCurve", ""), params.get("fvaLendingCurve", "")
    if not borrow and not lend:
        return None
    if not borrow or not lend:
        raise UnsupportedInputError("funding requires both configured lending and borrowing curves")
    role = assembly.roles["pricing"].selector
    names = role.objects["YieldCurves"].values
    discount = role.objects["DiscountingCurves"].values
    base_ref = discount[identity.base_currency]
    calibration = (assembly.ccs_calibration_market.curve_objects
                   if assembly.ccs_calibration_market is not None else {})
    available = {**calibration, **assembly.available_curves}
    curves_root = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    conventions = ET.fromstring(assembly.source_files["conventionsFile"].read_bytes())
    raw_market = assembly.source_files["marketDataFile"].read_bytes()
    resolved = {}
    for name in (borrow, lend):
        reference = names.get(name)
        parts = reference.split("/") if reference else ()
        if len(parts) != 3 or parts[0] != "Yield" or parts[1] != identity.base_currency:
            raise UnsupportedInputError("selected funding curve has wrong or unavailable currency/role")
        curve_id = parts[-1]
        node = selected_curves(curves_root, (curve_id,))[curve_id]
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
        resolved[name] = _curve_view(curve, identity, dates, reference, assembly.source_sha256)
    ois = _curve_view(available[base_ref], identity, dates, base_ref, assembly.source_sha256)
    return ois, resolved[borrow], resolved[lend]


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
