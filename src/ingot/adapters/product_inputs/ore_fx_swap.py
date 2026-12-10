"""Source-scoped physical ORE FX swap decomposition."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.ore_trade_validation import UnsupportedTradeTerm, validate_fx_swap
from ingot.adapters.ore_xml import _date_ore, _single_text
from ingot.adapters.product_inputs.ore_fx_forward import parse_fx_forward_data
from ingot.domain import FXForward
from ingot.errors import UnsupportedInputError


def parse_fx_swap_data(node: ET.Element, *, trade_id: str, counterparty: str,
                       netting_set: str, conventions_file: Path | None = None) -> tuple[FXForward, FXForward]:
    """Represent ORE's ``-near + far`` composite as its two signed exchanges.

    Component IDs retain the parent ID and leg label. Near orientation is
    reversed to represent the counterparty-negative near forward as a
    positive buy of the swap's near bought currency. Far follows ORE's
    ``FxForward(farBoughtAmount, nearSoldCurrency, farSoldAmount,
    nearBoughtCurrency, farDate)`` construction.
    """
    try:
        validate_fx_swap(node)
    except UnsupportedTradeTerm as exc:
        raise UnsupportedInputError(str(exc)) from exc
    near_date = _date_ore(_single_text(node, "./NearDate", "FX swap near date"), "FX swap near date")
    far_date = _date_ore(_single_text(node, "./FarDate", "FX swap far date"), "FX swap far date")
    if far_date <= near_date:
        raise UnsupportedInputError("FX swap far date must follow near date")
    near_bought_ccy = _single_text(node, "./NearBoughtCurrency", "FX swap near bought currency").upper()
    near_sold_ccy = _single_text(node, "./NearSoldCurrency", "FX swap near sold currency").upper()
    if near_bought_ccy == near_sold_ccy:
        raise UnsupportedInputError("FX swap currencies must differ")
    near_bought = float(_single_text(node, "./NearBoughtAmount", "FX swap near bought amount"))
    near_sold = float(_single_text(node, "./NearSoldAmount", "FX swap near sold amount"))
    far_bought = float(_single_text(node, "./FarBoughtAmount", "FX swap far bought amount"))
    far_sold = float(_single_text(node, "./FarSoldAmount", "FX swap far sold amount"))
    if min(near_bought, near_sold, far_bought, far_sold) <= 0:
        raise UnsupportedInputError("FX swap amounts must be positive")

    def component(label: str, value_date, bought_ccy: str, bought_amount: float,
                  sold_ccy: str, sold_amount: float) -> FXForward:
        raw = ET.Element("FxForwardData")
        for tag, value in (("ValueDate", value_date.strftime("%Y-%m-%d")),
                           ("BoughtCurrency", bought_ccy), ("BoughtAmount", str(bought_amount)),
                           ("SoldCurrency", sold_ccy), ("SoldAmount", str(sold_amount))):
            ET.SubElement(raw, tag).text = value
        settlement_data = ET.SubElement(raw, "SettlementData")
        ET.SubElement(settlement_data, "Date").text = value_date.strftime("%Y-%m-%d")
        return parse_fx_forward_data(raw, trade_id=f"{trade_id}.{label}",
                                      counterparty=counterparty, netting_set=netting_set,
                                      conventions_file=conventions_file)

    return (
        component("near", near_date, near_bought_ccy, near_bought,
                  near_sold_ccy, near_sold),
        component("far", far_date, near_sold_ccy, far_bought,
                  near_bought_ccy, far_sold),
    )
