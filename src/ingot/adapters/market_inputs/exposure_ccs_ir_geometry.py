"""Source-resolved swaption helper coordinates and underlying conventions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.model_inputs.calibration_request_types import CalibrationDateSpec
from ingot.adapters.ore_index_inputs import index_override
from ingot.conventions.indices import make_index, resolve_index


@dataclass(frozen=True, slots=True)
class SwapIndexTerms:
    index: ql.IborIndex
    name: str
    fixed_frequency: str
    fixed_day_counter: str
    settlement_days: int | None = None
    averaging_method: str | None = None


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


def _tenor_years(value: ql.Period) -> float:
    if value.units() == ql.Years:
        return float(value.length())
    if value.units() == ql.Months:
        return value.length() / 12.0
    raise ExposureCcsMarketError("unsupported day/week swaption helper term; use months or years")


@dataclass(frozen=True, slots=True)
class HelperCoordinates:
    surface_expiry: ql.Date
    surface_term_years: float
    helper_expiry: ql.Date
    helper_start: ql.Date
    helper_end: ql.Date
    swap_index_name: str
    terms: SwapIndexTerms
    dated_term: bool


def resolve_helper_coordinates(target, surface, conventions: ET.Element, asof: date) -> HelperCoordinates:
    """Replicate ORE IrModelBuilder date/period branches and index selection.

    QL's Date/Date swapLength is calendar-day distance/365.25 rounded to a
    whole month, independent of the surface day counter. For date terms ORE
    obtains this from the *long* swap-index value date and clamps the raw
    end date to at least one month. The selected short/long index then
    determines actual schedule geometry.
    """
    short_name, long_name = surface.short_swap_index_base, surface.swap_index_base
    short_threshold = _tenor_years(ql.Period(short_name.rsplit("-", 1)[-1]))
    long_terms = resolve_swap_index_terms(long_name, conventions, asof)
    explicit_expiry = getattr(target, "expiry_date", None)
    dated_term = isinstance(target.term, CalibrationDateSpec)
    surface_expiry = (ql.Date.from_date(explicit_expiry) if explicit_expiry is not None
                      else surface.surface.optionDateFromTenor(ql.Period(target.expiry.source)))

    if dated_term:
        index = long_terms.index
        tmp_start = index.valueDate(index.fixingCalendar().adjust(surface_expiry))
        source_end = max(ql.Date.from_date(target.term.date), tmp_start + ql.Period("1M"))
        # QuantLib's ClosestRounding(0) on this strictly positive month count.
        term_years = int((source_end - tmp_start) / 365.25 * 12.0 + 0.5) / 12.0
        if term_years <= 0:
            raise ExposureCcsMarketError("dated swaption term must resolve to a positive swap length")
        term_period = None
    else:
        source_end = None
        term_period = ql.Period(target.term.source)
        term_years = _tenor_years(term_period)

    selected_name = long_name if int(term_years + 0.5) > short_threshold else short_name
    terms = long_terms if selected_name == long_name else resolve_swap_index_terms(selected_name, conventions, asof)
    if (terms.averaging_method is None) != (long_terms.averaging_method is None):
        raise ExposureCcsMarketError("mixed overnight/term swap-index bases are unsupported")
    if terms.averaging_method != long_terms.averaging_method:
        raise ExposureCcsMarketError("mixed overnight swap-index averaging modes are unsupported")
    # The native builder obtains settlementDays/averaging from the long swap
    # index even when the short swap index supplies the underlying coupon.
    index = terms.index
    calendar = index.fixingCalendar()
    bdc = index.businessDayConvention()
    expiry = (surface_expiry if dated_term or explicit_expiry is not None
              else calendar.advance(ql.Date.from_date(asof), ql.Period(target.expiry.source), bdc))
    if long_terms.settlement_days is None:
        start = index.valueDate(calendar.adjust(expiry))
    else:
        start = calendar.advance(expiry, long_terms.settlement_days, ql.Days, bdc)
    end = (calendar.adjust(source_end, bdc) if dated_term
           else calendar.advance(start, term_period, bdc))
    if start >= end:
        raise ExposureCcsMarketError("selected swaption helper has nonpositive swap length")
    return HelperCoordinates(surface_expiry, term_years, expiry, start, end, selected_name, terms, dated_term)
