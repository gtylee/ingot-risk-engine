"""Native commodity calibration scalar/pillar cells from measured source objects."""
from __future__ import annotations

from ingot.market.commodity_calibration_evidence import CommodityPriceDetails, CommodityVolatilityDetails
from ingot.reports.market_calibration import MARKET_CALIBRATION_COLUMNS
from ingot.reports.schema import csv_report


def commodity_calibration_detail_rows(
    prices: tuple[CommodityPriceDetails, ...], vols: tuple[CommodityVolatilityDetails, ...], *,
    precision: int,
) -> tuple[tuple[str, ...], ...]:
    """Match native scalar keys, including the historical 'currenct' spelling."""
    if type(precision) is not int or not 0 <= precision <= 15:
        raise ValueError("calibration precision must be an integer from 0 to 15")
    if (not prices and not vols
            or len({x.curve_id for x in prices}) != len(prices)
            or len({x.curve_id for x in vols}) != len(vols)):
        raise ValueError("commodity report requires unique measured objects")
    rows = []

    def add(kind, object_id, field, value, *, key="", result_type="string"):
        if result_type == "double":
            value = format(value, f".{precision}f")
        rows.append((kind, object_id, field, key, "", "", result_type, value))

    for item in prices:
        prefix = ("commodityCurve", item.curve_id)
        add(*prefix, "calendar", item.calendar)
        add(*prefix, "currenct", item.currency)
        add(*prefix, "interpolationMethod", "Linear")
        for pillar in item.pillars:
            add(*prefix, "time", pillar.time, key=pillar.date.isoformat(), result_type="double")
            add(*prefix, "price", pillar.price, key=pillar.date.isoformat(), result_type="double")
    for item in vols:
        prefix = ("commVol", item.curve_id)
        for field, value in (
            ("dayCounter", item.day_counter), ("calendar", item.calendar),
            ("atmType", "AtmDeltaNeutral"), ("deltaType", "Fwd"),
            ("longTermAtmType", "AtmDeltaNeutral"), ("longTermDeltaType", "Fwd"),
            ("switchTenor", "na"), ("riskReversalInFavorOf", "na"), ("butterflyStyle", "na"),
        ):
            add(*prefix, field, value)
        # Native no-grid metadata has this flag false. No arbitrage test is run.
        add(*prefix, "isArbitrageFree", "false", result_type="bool")
    return tuple(rows)


def render_commodity_calibration_details(
    prices: tuple[CommodityPriceDetails, ...], vols: tuple[CommodityVolatilityDetails, ...], *,
    precision: int,
) -> str:
    return csv_report(MARKET_CALIBRATION_COLUMNS, commodity_calibration_detail_rows(
        prices, vols, precision=precision))
