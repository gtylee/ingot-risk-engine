from datetime import date, timedelta

import pytest

from ingot.domain.cashflows import CashflowSpec
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_pricing.lgm_swap_paths import iter_resolved_swap_terms


def test_resolved_swap_terms_can_select_one_valuation_row_without_reordering():
    asof = date(2024, 1, 2)
    dates = tuple(asof + timedelta(days=30 * i) for i in range(4))
    cashflows = (
        CashflowSpec("swap-a", 0, 0, dates[2], dates[0], dates[2], 0.5,
                     1_000_000.0, True, "EUR", fixed_rate=0.03),
        CashflowSpec("swap-a", 1, 0, dates[3], dates[1], dates[3], 0.5,
                     1_000_000.0, False, "EUR", fixed_rate=0.02),
        CashflowSpec("swap-b", 0, 0, dates[3], dates[0], dates[3], 0.5,
                     2_000_000.0, True, "USD", fixed_rate=0.04),
    )
    kwargs = dict(
        cashflows=cashflows,
        dates=dates,
        observed_fixings={},
        index_periods={},
        index_backfills={},
        asof_fixing_treatment=AsOfFixingTreatment.ORE_UPDATE_INTERVAL,
    )

    all_rows = tuple(iter_resolved_swap_terms(**kwargs))
    selected = tuple(iter_resolved_swap_terms(**kwargs, valuation_row=1))

    assert selected == tuple(term for term in all_rows if term.row == 1)
    assert selected and {term.row for term in selected} == {1}
    assert [term.ordinal for term in selected] == [0, 1, 0]


@pytest.mark.parametrize("valuation_row", (-1, 4, True))
def test_resolved_swap_terms_reject_invalid_selected_row(valuation_row):
    with pytest.raises(ValueError, match="selected swap valuation row"):
        tuple(iter_resolved_swap_terms(
            (), (date(2024, 1, 2),), {}, {}, {},
            AsOfFixingTreatment.ORE_UPDATE_INTERVAL,
            valuation_row=valuation_row,
        ))
