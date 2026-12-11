"""Source-configured CMS centres used by the ORE swaption smile cube."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import (
    _select_swap_index_curve_group, _swap_index_discount_reference,
)
from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar, _period
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.conventions.indices import make_index
from ingot.market.ql_conventions import _bday, _day_counter
from ingot.sensitivity.types import UnsupportedSensitivityError


def configured_swaption_smile_center(scope, market, source, currency: str,
                                     expiry: ql.Date, term: ql.Period) -> float:
    """Forecast the cube centre from its configured short/long SwapIndex base."""
    root = ET.parse(scope.entrypoint).getroot()
    config = ET.parse(scope.request.curve_config_file).getroot()
    surface_id = source.source_reference.rsplit("/", 1)[-1]
    surfaces = [row for row in config.findall("./SwaptionVolatilities/SwaptionVolatility")
                if row.findtext("CurveId") == surface_id]
    if len(surfaces) != 1:
        raise UnsupportedSensitivityError("selected swaption surface has missing or duplicate cube configuration")
    short_name = (surfaces[0].findtext("ShortSwapIndexBase") or "").strip()
    long_name = (surfaces[0].findtext("SwapIndexBase") or "").strip()
    if not short_name or not long_name:
        raise UnsupportedSensitivityError("selected swaption smile lacks configured short/long swap index bases")
    try:
        roles = resolve_market_roles(root, scope.request.market_config_file)
        role = roles["pricing"]
        market_root = ET.parse(scope.request.market_config_file).getroot()
        group = _select_swap_index_curve_group(market_root, role)
        conventions = ET.parse(scope.request.conventions_file).getroot()
    except (KeyError, OSError, ET.ParseError, ValueError) as exc:
        raise UnsupportedSensitivityError(f"cannot resolve configured swaption smile center: {exc}") from exc
    base_name = long_name if term > _period(short_name.rsplit("-", 1)[-1]) else short_name
    if base_name.split("-")[0] != currency:
        raise UnsupportedSensitivityError("configured swaption smile index currency differs from the contract")
    index_rows = [row for row in conventions.findall("./SwapIndex")
                  if (row.findtext("Id") or "").strip() == base_name]
    if len(index_rows) != 1:
        raise UnsupportedSensitivityError("configured swaption smile swap-index convention is missing or ambiguous")
    swap_id = (index_rows[0].findtext("Conventions") or "").strip()
    swaps = [row for row in conventions.findall("./Swap")
             if (row.findtext("Id") or "").strip() == swap_id]
    if len(swaps) != 1:
        raise UnsupportedSensitivityError("configured swaption smile swap convention is missing or ambiguous")
    swap = swaps[0]
    index_name = (swap.findtext("Index") or "").strip()
    if (not index_name or not role.objects["IndexForwardingCurves"].values.get(index_name)
            or index_name not in market.forwarding_curves):
        raise UnsupportedSensitivityError("configured swaption smile floating-index curve is not selected")
    discount_reference = _swap_index_discount_reference(base_name, group, role)
    discount_curve = next((market.discount_curves[ccy]
        for ccy, reference in role.objects["DiscountingCurves"].values.items()
        if reference == discount_reference and ccy in market.discount_curves), None)
    if discount_curve is None:
        discount_curve = next((market.forwarding_curves[index]
            for index, reference in role.objects["IndexForwardingCurves"].values.items()
            if reference == discount_reference and index in market.forwarding_curves), None)
    if discount_curve is None:
        raise UnsupportedSensitivityError("configured swaption smile discount curve is not selected")
    fixed_calendar = (swap.findtext("FixedCalendar") or "").strip()
    fixing_calendar = (index_rows[0].findtext("FixingCalendar") or "").strip()
    fixing_calendar = _calendar(fixing_calendar or fixed_calendar) if fixing_calendar or fixed_calendar else None
    fixed_freq = (swap.findtext("FixedFrequency") or "").strip().upper()
    freq_tenors = {"ANNUAL": "1Y", "SEMIANNUAL": "6M", "QUARTERLY": "3M", "MONTHLY": "1M"}
    fixed_tenor = _period(freq_tenors.get(fixed_freq, fixed_freq)) if fixed_freq else None
    fixed_bdc = (swap.findtext("FixedConvention") or "").strip()
    fixed_dc = (swap.findtext("FixedDayCounter") or "").strip()
    if fixing_calendar is None or fixed_tenor is None or not fixed_bdc or not fixed_dc:
        raise UnsupportedSensitivityError("configured swaption smile swap convention is incomplete")
    try:
        currency_object = getattr(ql, f"{currency}Currency")()
        floating_index = make_index(index_name,
            forwarding_curve=ql.YieldTermStructureHandle(market.forwarding_curves[index_name]))
        base_index = ql.SwapIndex(base_name, _period(base_name.rsplit("-", 1)[-1]),
            floating_index.fixingDays(), currency_object, fixing_calendar, fixed_tenor,
            _bday(fixed_bdc), _day_counter(fixed_dc), floating_index,
            ql.YieldTermStructureHandle(discount_curve))
        center_index = base_index.clone(term)
        fixing_date = center_index.fixingCalendar().adjust(expiry)
        with ql.SavedSettings():
            ql.Settings.instance().evaluationDate = ql.Date.from_date(market.asof)
            center = float(center_index.fixing(fixing_date))
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise UnsupportedSensitivityError(f"cannot compute configured swaption smile center: {exc}") from exc
    if not isfinite(center):
        raise UnsupportedSensitivityError("configured swaption smile center is non-finite")
    return center
