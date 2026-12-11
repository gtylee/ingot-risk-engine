"""Source-scoped ORE FX swap terms and native component semantics."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.ore_trade_validation import UnsupportedTradeTerm, validate_fx_swap
from ingot.adapters.ore_xml import _date_ore, _single_text
from ingot.domain import FXSwap
from ingot.errors import UnsupportedInputError


def parse_fx_swap_data(node: ET.Element, *, trade_id: str, counterparty: str,
                       netting_set: str) -> FXSwap:
    """Parse one ORE FX swap without flattening its parent identity.

    ORE builds its instrument as ``-near + far`` from two deliverable FX
    forwards; the Settlement tag is metadata on that wrapper and does not
    change the component payoff semantics.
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

    return FXSwap(
        trade_id, counterparty, netting_set, near_date, near_bought_ccy,
        near_bought, near_sold_ccy, near_sold, far_date, far_bought,
        far_sold, (node.findtext("./Settlement") or "Physical").strip().title(),
    )
