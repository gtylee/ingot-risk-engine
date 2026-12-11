"""Source CCS marks and paid paths enter the generic CSA closeout kernel."""
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathValues
from ingot.adapters.scenario_inputs.exposure_product_closeout import (
    ccs_closeout_inputs, closeout_with_selected_csa,
)
from ingot.collateral import CsaTerms, CloseoutSchedule, MarginEventSchedule
from ingot.exposure import NumerairePaths
from ingot.products.ccs import CCSContract, CCSContractBook
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT
from ingot.scenario_pricing.ccs import CCSCashflowPathLedger


ASOF = date(2025, 1, 2)
DATES = (ASOF, ASOF + timedelta(days=1), ASOF + timedelta(days=2))


def _source_values():
    identity = ScenarioIdentity("ccs-closeout-test", "EUR", "EUR",
                                DOMESTIC_BANK_ACCOUNT, ASOF, "ACT/365F", ("p0", "p1"))
    book = CCSContractBook((
        CCSContract("swap-a", "cp-a", "ns-a", (), (), ("EUR", "USD")),
        CCSContract("swap-b", "cp-b", "ns-b", (), (), ("EUR", "USD")),
    ), "a" * 64, "b" * 64)
    marks = {
        "swap-a": np.array(((0, 20), (10, 30), (40, 50)), dtype=float),
        "swap-b": np.array(((0, 100), (100, 200), (200, 300)), dtype=float),
    }
    paid = {key: np.zeros((3, 2)) for key in marks}
    paid["swap-a"][1] = (-9, -22)
    paid["swap-b"][1] = (-90, -220)
    ledger = (
        CCSCashflowPathLedger("swap-a", "coupon-1", "coupon", DATES[1], "USD",
                              np.array(((-10, -20))), np.array((-9, -22))),
        CCSCashflowPathLedger("swap-b", "coupon-1", "coupon", DATES[1], "USD",
                              np.array(((-100, -200))), np.array((-90, -220))),
    )
    values = ExposureCCSPathValues(
        DATES, identity, marks, paid, ledger, "model-spec", ("eur-model", "usd-model"),
        ("eur-curve", "usd-curve"),
        (("EUR-EURIBOR-3M", "eur3m"), ("EUR-EURIBOR-6M", "eur6m"),
         ("USD-LIBOR-6M", "usd6m")),
        "c" * 64, np.ones((3, 2)),
        (("conventionsFile", "b" * 64), ("portfolioFile", "a" * 64)))
    return book, values


def test_source_ccs_paid_eur_flows_and_marks_reach_selected_csa_closeout():
    book, values = _source_values()
    inputs = ccs_closeout_inputs(book, values, netting_set="ns-a")
    assert inputs.marks.trade_ids == ("swap-a", "swap-b")
    assert inputs.assignments.netting_sets == ("ns-a", "ns-b")
    assert inputs.payments.payment_ids == ('["swap-a","coupon-1"]',)
    assert inputs.payments.amounts == ((-9.0, -22.0),)
    assert inputs.payments.currency == "EUR"

    numeraires = NumerairePaths(
        DATES, ((1, 2, 4), (1, 3, 6)), "ACT/365F", values.identity.path_ids,
        values.identity)
    result = closeout_with_selected_csa(
        inputs, MarginEventSchedule(DATES, ()),
        CloseoutSchedule((DATES[0],), (DATES[2],)), numeraires,
        CsaTerms(currency="EUR"), cashflow_mode="NonePay",
    )

    # Payment at D1 grows to D2 by N(D2)/N(D1)=2 on each path. The unrelated
    # ns-b source trade is excluded from both the marks and paid-flow totals.
    assert result.raw_exposure == ((22.0, 6.0),)
    assert result.gap_included_payment_ids == (( '["swap-a","coupon-1"]',),)


def test_actual_date_closeout_uses_ore_bothpay_default_for_in_gap_payment():
    book, values = _source_values()
    inputs = ccs_closeout_inputs(book, values, netting_set="ns-a")
    default, close = DATES[0], DATES[2]
    assert any(default < day <= close for day in inputs.payments.payment_dates)
    numeraires = NumerairePaths(
        DATES, ((1, 2, 4), (1, 3, 6)), "ACT/365F", values.identity.path_ids,
        values.identity)

    result = closeout_with_selected_csa(
        inputs, MarginEventSchedule(DATES, ()),
        CloseoutSchedule((default,), (close,)), numeraires,
        CsaTerms(currency="EUR"), initial_vm=10.0,
    )

    # ORE's ActualDate default is BothPay, so an in-gap coupon is recorded in
    # the source ledger but omitted as a separate closeout adjustment.
    assert result.cashflow_mode == "BothPay"
    assert result.gap_included_payment_ids == ((),)
    assert result.gap_source_payment_ids == ('["swap-a","coupon-1"]',)
    assert inputs.payments.amounts == ((-9.0, -22.0),)
    assert result.frozen_collateral == ((10.0, 10.0),)
    assert result.raw_exposure == ((30.0, 40.0),)
    np.testing.assert_allclose(
        np.asarray(result.raw_exposure),
        inputs.marks.marks.array[0, :, DATES.index(close)][None, :]
        - np.asarray(result.frozen_collateral),
    )


def test_sticky_date_closeout_keeps_mpor_flows_in_mark_and_does_not_add_them_again():
    book, values = _source_values()
    inputs = ccs_closeout_inputs(book, values, netting_set="ns-a")
    numeraires = NumerairePaths(
        DATES, ((1, 2, 4), (1, 3, 6)), "ACT/365F", values.identity.path_ids,
        values.identity)
    margin = MarginEventSchedule(DATES, ())
    closeout = CloseoutSchedule((DATES[0],), (DATES[2],))
    with pytest.raises(ValueError, match="must match the valuation mode"):
        closeout_with_selected_csa(
            inputs, margin, closeout, numeraires, CsaTerms(currency="EUR"),
            cashflow_mode="NonePay", mpor_mode="StickyDate",
        )
    sticky_inputs = replace(inputs, mark_mpor_mode="StickyDate")
    result = closeout_with_selected_csa(
        sticky_inputs, margin, closeout, numeraires, CsaTerms(currency="EUR"),
        cashflow_mode="NonePay", mpor_mode="StickyDate",
    )

    assert result.gap_included_payment_ids == ((),)
    assert result.raw_exposure == ((40.0, 50.0),)
    assert result.cashflow_mode == "NonePay"
    assert result.mpor_mode == "StickyDate"

    with pytest.raises(ValueError, match="only NonePay"):
        closeout_with_selected_csa(
            sticky_inputs, margin, closeout, numeraires,
            CsaTerms(currency="EUR"), cashflow_mode="TheyPay", mpor_mode="StickyDate",
        )


def test_sticky_date_ledger_can_retain_off_grid_payment_provenance():
    book, values = _source_values()
    inputs = ccs_closeout_inputs(book, values, netting_set="ns-a")
    off_grid_ledger = replace(
        inputs.payments,
        payment_dates=(DATES[2] + timedelta(days=1),),
    )
    sticky_inputs = replace(inputs, payments=off_grid_ledger, mark_mpor_mode="StickyDate")
    numeraires = NumerairePaths(
        DATES, ((1, 2, 4), (1, 3, 6)), "ACT/365F", values.identity.path_ids,
        values.identity)
    result = closeout_with_selected_csa(
        sticky_inputs, MarginEventSchedule(DATES, ()),
        CloseoutSchedule((DATES[0],), (DATES[2],)), numeraires,
        CsaTerms(currency="EUR"), cashflow_mode="NonePay", mpor_mode="StickyDate",
    )

    assert off_grid_ledger.payment_dates == (DATES[2] + timedelta(days=1),)
    assert result.gap_included_payment_ids == ((),)
    assert result.raw_exposure == ((40.0, 50.0),)


def test_closeout_rejects_nonmatching_numeraire_identity_and_currency():
    book, values = _source_values()
    inputs = ccs_closeout_inputs(book, values, netting_set="ns-a")
    numeraire = NumerairePaths(DATES, ((1, 2, 4), (1, 3, 6)), "ACT/365F",
                               values.identity.path_ids, values.identity)
    schedule = MarginEventSchedule(DATES, ())
    closeout = CloseoutSchedule((DATES[0],), (DATES[2],))
    with pytest.raises(ValueError, match="share identity"):
        closeout_with_selected_csa(inputs, schedule, closeout,
                                   NumerairePaths(DATES, ((1, 2, 4), (1, 3, 6)),
                                                  "ACT/365F", values.identity.path_ids,
                                                  ScenarioIdentity("other", "EUR", "EUR",
                                                      DOMESTIC_BANK_ACCOUNT, ASOF,
                                                      "ACT/365F", ("p0", "p1"))),
                                   CsaTerms(currency="EUR"))
    with pytest.raises(ValueError, match="CSA currency"):
        closeout_with_selected_csa(inputs, schedule, closeout, numeraire,
                                   CsaTerms(currency="USD"))


def test_ccs_closeout_rejects_unreconciled_paid_ledger_and_wrong_contract_book():
    book, values = _source_values()
    changed_values = replace(values, ledger=values.ledger[:-1])
    with pytest.raises(ValueError, match="paid paths differ"):
        ccs_closeout_inputs(book, changed_values, netting_set="ns-a")

    changed_book = replace(book, source_sha256="e" * 64)
    with pytest.raises(ValueError, match="not bound to the selected source contract book"):
        ccs_closeout_inputs(changed_book, values, netting_set="ns-a")
