"""Reconstruct compounded tenor-basis helper evidence from selected curve roles.

Report reconstruction is separate from curve bootstrap. The live selected
curve must reprice every source helper, and its short nodes must agree with
independently built Deposit/FRA helpers.
"""
from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import source_curve_ql_state
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import _read_quotes
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.report_inputs.source_calibration_yield import match_built_curve
from ingot.market.ql_conventions import _period
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.market_builders.tenor_basis import fair_tenor_basis_quote, tenor_basis_helper_cashflows


def compounded_basis_calibration_evidence(
    *, reference: str, curve: ql.YieldTermStructure, asof: date,
    paths, available_curves: Mapping[str, ql.YieldTermStructure],
    capture_cashflows: bool,
) -> tuple[tuple[HelperPillar, ...], tuple[RateHelperCashflowGroup, ...]]:
    """Capture the explicit Deposit/FRA/compounded receive-basis source recipe."""
    family, currency, curve_id = reference.split("/")
    if family != "Yield" or available_curves.get(reference) is not curve:
        raise ValueError("tenor basis report must use the selected yield object")
    request = SimpleNamespace(curve_config_file=paths["curveConfigFile"],
                              conventions_file=paths["conventionsFile"])
    spec = resolve_curve_specs(request, {curve_id})[curve_id]
    segments = {segment.segment_type: segment for segment in spec.helper_segments}
    if (spec.currency != currency or len(segments) != len(spec.helper_segments)
            or set(segments) != {"Deposit", "FRA", "Tenor Basis Swap"}
            or not spec.discount_curve_id or spec.discount_curve_id == curve_id):
        raise ValueError("unsupported compounded tenor-basis helper recipe")
    basis = segments["Tenor Basis Swap"]
    terms = basis.tenor_basis
    if (terms is None or basis.projection_curve_pay != curve_id
            or not basis.projection_curve_receive or basis.projection_curve_receive == curve_id
            or any(segments[kind].projection_curve != curve_id for kind in ("Deposit", "FRA"))):
        raise ValueError("tenor-basis projection roles differ from selected source")
    discount = available_curves[f"Yield/{currency}/{spec.discount_curve_id}"]
    receive = available_curves[f"Yield/{currency}/{basis.projection_curve_receive}"]
    required = {quote.quote_id for quote in spec.quote_specs if not quote.optional}
    optional = {quote.quote_id for quote in spec.quote_specs if quote.optional}
    quotes = _read_quotes(paths["marketDataFile"], asof, required, optional)
    qasof = ql.Date.from_date(asof)
    with source_curve_ql_state(asof, at_par_coupons=True):
        short = build_ore_helper_curve(
            asof=asof, curve_id=curve_id, curve_config_file=paths["curveConfigFile"],
            conventions_file=paths["conventionsFile"], market_file=paths["marketDataFile"],
            dependency_curves={spec.discount_curve_id: discount},
            segment_types=("Deposit", "FRA"), capture_cashflows=capture_cashflows)
        match_built_curve(curve, short.curve, short.pillars)
        pillars, flows = list(short.pillars), list(short.cashflows)
        for key in basis.quote_ids:
            if key not in quotes:
                continue  # explicitly optional in the resolved spec
            definition = next(quote for quote in spec.quote_specs if quote.quote_id == key)
            tenor = _period(definition.tenor)
            maturity, implied = fair_tenor_basis_quote(
                tenor, curve, receive, discount, qasof, terms, spec.index_overrides)
            quote = quotes[key]
            if abs(implied - quote) > 1e-8:
                raise ValueError(f"selected compounded basis helper does not reprice: {key}")
            pillars.append(HelperPillar(key, quote, maturity.to_date(), implied, implied - quote))
            if capture_cashflows:
                flows.append(tenor_basis_helper_cashflows(
                    curve_id, key, quote, tenor, curve, receive, discount, qasof,
                    terms, spec.index_overrides))
    if {p.quote_key for p in pillars} != set(quotes):
        raise ValueError("compounded helper evidence does not cover source quote selection")
    if {p.maturity for p in pillars} != {d.to_date() for d in curve.dates()[1:]}:
        raise ValueError("compounded helper pillars differ from the selected curve nodes")
    return tuple(pillars), tuple(flows)
