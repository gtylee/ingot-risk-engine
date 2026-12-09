"""Source-resolved swaption helper coordinates and underlying conventions."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.model_inputs.calibration_request_types import CalibrationDateSpec
from ingot.adapters.ore_index_inputs import index_override
from ingot.conventions.indices import make_index, resolve_index
from ingot.calibration.swaption_targets import (
    HelperCoordinates, SwapIndexTerms, resolve_helper_geometry,
)


def _one(node: ET.Element, tag: str, *, optional: bool = False) -> str:
    found = node.findall(tag)
    if optional and not found:
        return ""
    if len(found) != 1 or not (found[0].text or "").strip():
        raise ExposureCcsMarketError(f"{node.tag} requires one nonempty {tag}")
    return found[0].text.strip()


def resolve_swap_index_terms(name: str, conventions: ET.Element, asof: date) -> SwapIndexTerms:
    rows = [node for node in conventions.findall("./SwapIndex") if _one(node, "Id") == name]
    if len(rows) != 1:
        raise ExposureCcsMarketError(f"selected ORE swap-index convention {name!r} is missing or duplicated")
    swap_id = _one(rows[0], "Conventions")
    matches = [node for tag in ("Swap", "OIS", "AverageOIS")
               for node in conventions.findall(tag) if _one(node, "Id") == swap_id]
    if len(matches) != 1:
        raise ExposureCcsMarketError(f"selected ORE swap convention {swap_id!r} is missing or duplicated")
    node = matches[0]
    index_name = _one(node, "Index")
    override = index_override(conventions, index_name)
    if override is not None:
        # Schedule resolution and LGM instrument reconstruction must consume
        # the same index geometry. A native term override is not yet preserved
        # through the latter, so reject it before building any helper.
        raise ExposureCcsMarketError(f"selected IborIndex override {index_name!r} is unsupported in swap-index calibration")
    try:
        resolve_index(index_name)
        index = make_index(index_name, forwarding_curve=ql.FlatForward(
            ql.Date.from_date(asof), 0.0, ql.Actual365Fixed()))
    except (ValueError, RuntimeError) as exc:
        raise ExposureCcsMarketError(f"unsupported selected ORE floating index {index_name!r}") from exc
    if node.tag == "Swap":
        if isinstance(index, ql.OvernightIndex):
            raise ExposureCcsMarketError("overnight swap-index calibration requires an OIS or AverageOIS convention")
        return SwapIndexTerms(index, index_name, _one(node, "FixedFrequency"),
                              _one(node, "FixedDayCounter"))
    if not isinstance(index, ql.OvernightIndex):
        raise ExposureCcsMarketError("ORE OIS swap index must select an overnight index")
    try:
        settlement = int(_one(node, "SpotLag"))
    except (ValueError, ExposureCcsMarketError) as exc:
        raise ExposureCcsMarketError("overnight swap-index calibration requires explicit nonnegative SpotLag") from exc
    if settlement < 0:
        raise ExposureCcsMarketError("overnight swap-index calibration requires explicit nonnegative SpotLag")
    # ORE's parseSwapIndex constructs QuantLib OvernightIndexedSwapIndex with
    # the configured FixedFrequency (AverageOIS defaults Annual) and spot
    # lag. Its actual fixed day counter is the overnight index's day counter,
    # not the general OIS curve-helper FixedDayCounter.
    fixed_frequency = _one(node, "FixedFrequency", optional=node.tag == "AverageOIS") or "Annual"
    return SwapIndexTerms(index, index_name, fixed_frequency, index.dayCounter().name(),
                          settlement, "compound" if node.tag == "OIS" else "simple_telescopic")


def resolve_helper_coordinates(target, surface, conventions: ET.Element, asof: date) -> HelperCoordinates:
    """Adapt ORE target coordinates to the shared post-source geometry resolver."""
    expiry = getattr(target, "expiry_date", None) or target.expiry.source
    term = target.term.date if isinstance(target.term, CalibrationDateSpec) else target.term.source
    try:
        long_name = surface.swap_index_base
        long_terms = resolve_swap_index_terms(long_name, conventions, asof)

        def selected_terms(name):
            return long_terms if name == long_name else resolve_swap_index_terms(name, conventions, asof)

        return resolve_helper_geometry(
            asof=asof, expiry=expiry, term=term, surface=surface.surface,
            short_name=surface.short_swap_index_base, long_name=long_name,
            resolve_terms=selected_terms, use_long_overnight_settlement=True,
        )
    except ValueError as exc:
        raise ExposureCcsMarketError(str(exc)) from exc
