import pytest
import QuantLib as ql
from xml.etree import ElementTree as ET

from ingot.adapters.ore_curve_quotes import resolve_quote_key_fields
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import _fra_helper
from ingot.errors import UnsupportedInputError


def test_selected_quote_parser_accepts_ore_imm_fra_and_index_tagged_deposits():
    imm_fra = resolve_quote_key_fields(
        "IMM_FRA/RATE/NOK/1/2", "FRA", "NOK-NIBOR-6M", "NOK")
    assert imm_fra == ("IMM", None, None, None, None, "IMM", None)

    tagged_deposit = resolve_quote_key_fields(
        "MM/RATE/USD/SOFR/0D/1D", "Deposit", "USD-SOFR", "USD")
    assert tagged_deposit == ("1D", 0, None, None, None, "1D", None)


@pytest.mark.parametrize("quote", (
    "IMM_FRA/RATE/NOK/2/1",
    "IMM_FRA/RATE/NOK/x/2",
    "IMM_FRA/RATE/USD/1/2",
))
def test_selected_quote_parser_rejects_invalid_imm_fra_axes(quote):
    with pytest.raises(UnsupportedInputError):
        resolve_quote_key_fields(quote, "FRA", "NOK-NIBOR-6M", "NOK")


def test_source_imm_fra_uses_pinned_ore_rate_helper_overload():
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    settings.evaluationDate = ql.Date(10, ql.February, 2025)
    segment = ET.fromstring(
        "<Simple><Conventions>NOK-6M-FRA</Conventions></Simple>")
    conventions = ET.fromstring(
        "<Conventions><FRA><Id>NOK-6M-FRA</Id>"
        "<Index>NOK-NIBOR-6M</Index></FRA></Conventions>")
    try:
        helper = _fra_helper(
            segment, conventions, "IMM_FRA/RATE/NOK/1/2", 0.04435826,
            ql.YieldTermStructureHandle())
        assert isinstance(helper, ql.FraRateHelper)
        assert helper.earliestDate() == ql.Date(19, ql.March, 2025)
        assert helper.maturityDate() == ql.Date(18, ql.June, 2025)
    finally:
        settings.evaluationDate = previous
