from dataclasses import replace
from datetime import date

import pytest

from ingot.collateral import (
    CsaTerms,
    CloseoutSchedule,
    DeflatedSymmetricMporPaths,
    GapCashflowPaths,
    MarginEventSchedule,
    MporCloseoutHorizon,
    RawSymmetricMporPaths,
    deflate_symmetric_mpor_paths,
    deflated_symmetric_mpor_from_raw_marks,
    symmetric_mpor_from_raw_marks,
)
from ingot.exposure import DiscountedMarkCube, NettingAssignments, NumerairePaths, TradeMarkCube
from ingot.scenario_identity import ScenarioIdentity

D0, DEFAULT, CLOSE = date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 16)
DATES = (D0, DEFAULT, CLOSE)
IDENTITY = ScenarioIdentity("synthetic-run", "EUR", "EUR", "risk_neutral", D0,
                            "ACT/365", (7,))
ASSIGNMENTS = NettingAssignments(("receive", "pay"), ("ns-1", "ns-1"))
TERMS = CsaTerms(settlement_lag_days=14, remuneration_rate=0.0, currency="EUR")
MARGIN = MarginEventSchedule(DATES, (DEFAULT,))
CLOSEOUT = CloseoutSchedule((DEFAULT,), (CLOSE,))
HORIZON = MporCloseoutHorizon("2W", 14)


def marks(sign=1.0, closeout_value=300.0):
    # Two offsetting trades net to +/-100 at default. Their closeout-date
    # net value is intentionally unrelated so the bridge cannot use it.
    return TradeMarkCube(
        ("receive", "pay"), DATES,
        (((80.0, 140.0 * sign, closeout_value),),
         ((0.0, -40.0 * sign, 0.0),)),
        "EUR", "ACT/365", IDENTITY.path_ids, IDENTITY,
    )


def numeraires(default_value=1.25):
    return NumerairePaths(DATES, ((1.0, default_value, 1.4),), "ACT/365",
                          IDENTITY.path_ids, IDENTITY)


def bridge(raw_marks=None, *, initial_vm=80.0, cashflow_mode="BothPay", gap_cashflows=None,
           terms=TERMS, closeout_horizon=HORIZON):
    return symmetric_mpor_from_raw_marks(
        marks() if raw_marks is None else raw_marks,
        ASSIGNMENTS,
        "ns-1",
        MARGIN,
        CLOSEOUT,
        closeout_horizon,
        terms,
        expected_identity=IDENTITY,
        initial_vm=initial_vm,
        cashflow_mode=cashflow_mode,
        gap_cashflows=gap_cashflows,
    )


def test_symmetric_bridge_nets_then_uses_default_mark_and_retains_pending_vm():
    raw = bridge()

    assert isinstance(raw, RawSymmetricMporPaths)
    assert raw.default_dates == (DEFAULT,)
    assert raw.closeout_dates == (CLOSE,)
    assert raw.raw_exposure == ((20.0,),)  # (140 - 40) - settled 80
    assert raw.frozen_settled_collateral == ((80.0,),)
    assert raw.pending_vm == ((20.0,),)  # new call settles at closeout, not default
    assert raw.cashflow_mode == "BothPay"

    # A different future closeout mark cannot change symmetric default exposure.
    alternative = bridge(marks(closeout_value=9000.0))
    assert alternative.raw_exposure == raw.raw_exposure


def test_deflated_symmetric_bridge_divides_default_exposure_once_by_default_numeraire():
    result = deflated_symmetric_mpor_from_raw_marks(
        marks(), ASSIGNMENTS, "ns-1", MARGIN, CLOSEOUT, HORIZON, TERMS, numeraires(),
        expected_identity=IDENTITY, initial_vm=80.0, cashflow_mode="BothPay",
    )

    assert isinstance(result, DeflatedSymmetricMporPaths)
    assert result.deflated_exposure == ((16.0,),)  # ((140 - 40) - 80) / 1.25
    assert result.deflated_frozen_settled_collateral == ((64.0,),)
    assert result.deflated_pending_vm == ((16.0,),)
    assert result.default_numeraires == ((1.25,),)
    assert result.reference_numeraires == (1.0,)
    # The stored ORE-style default mark is 100 / 1.25 = 80; subtracting
    # deflated settled VM 80 / 1.25 gives 16. A second divide would give 12.8.
    assert (100.0 / 1.25) - (80.0 / 1.25) == result.deflated_exposure[0][0]


@pytest.mark.parametrize(("sign", "initial", "expected"), [(1.0, 80.0, 20.0), (-1.0, -80.0, -20.0)])
def test_symmetric_default_exposure_preserves_sign(sign, initial, expected):
    raw = bridge(marks(sign), initial_vm=initial)
    assert raw.raw_exposure == ((expected,),)
    assert raw.pending_vm == ((expected,),)


def test_closeout_horizon_is_independent_of_collateral_transfer_settlement_lag():
    settlement_date = date(2025, 1, 9)
    dates = (D0, DEFAULT, settlement_date, CLOSE)
    source = TradeMarkCube(
        ("receive", "pay"), dates,
        (((80.0, 140.0, 140.0, 9000.0),),
         ((0.0, -40.0, -40.0, 0.0),)),
        "EUR", "ACT/365", IDENTITY.path_ids, IDENTITY,
    )
    schedule = MarginEventSchedule(dates, (DEFAULT,))
    terms = replace(TERMS, settlement_lag_days=7)
    raw = symmetric_mpor_from_raw_marks(
        source, ASSIGNMENTS, "ns-1", schedule, CLOSEOUT,
        MporCloseoutHorizon("2W", 14), terms,
        expected_identity=IDENTITY, initial_vm=80.0, cashflow_mode="BothPay",
    )

    assert raw.closeout_horizon == MporCloseoutHorizon("2W", 14)
    assert terms.settlement_lag_days == 7
    assert raw.raw_exposure == ((20.0,),)
    assert raw.pending_vm == ((20.0,),)  # call-date settlement clock is independent


def test_both_pay_records_but_does_not_add_gap_cashflows():
    gap = GapCashflowPaths(
        default_dates=(DEFAULT,), closeout_dates=(CLOSE,), amounts=((50.0,),),
        currency="EUR", path_ids=IDENTITY.path_ids, identity=IDENTITY,
        convention="accumulated_to_closeout", deflation_status="raw",
        netting_set="ns-1", source_ledger_id="synthetic-ledger",
        source_payment_ids=("coupon-during-mpor",),
        accumulation_policy_id="synthetic-policy",
        included_payment_ids=(("coupon-during-mpor",),),
    )
    raw = bridge(gap_cashflows=gap)

    assert raw.raw_exposure == ((20.0,),)
    assert raw.excluded_gap_amounts == ((50.0,),)
    assert raw.gap_source_ledger_id == "synthetic-ledger"
    assert raw.gap_excluded_payment_ids == (("coupon-during-mpor",),)
    with pytest.raises(ValueError, match="currency and netting set"):
        bridge(gap_cashflows=replace(gap, netting_set="another-set"))


def test_symmetric_bridge_rejects_unrepresented_units_dates_and_cashflow_modes():
    source = marks()
    already_deflated = DiscountedMarkCube(
        source.trade_ids, source.dates, source.marks, source.currency,
        source.clock_id, source.path_ids, source.identity,
    )
    with pytest.raises(TypeError, match="raw TradeMarkCube"):
        bridge(already_deflated)
    with pytest.raises(ValueError, match="BothPay"):
        bridge(cashflow_mode="Gap")
    wrong_mpr = CloseoutSchedule((D0,), (CLOSE,))
    with pytest.raises(ValueError, match="typed default-to-closeout horizon"):
        symmetric_mpor_from_raw_marks(
            source, ASSIGNMENTS, "ns-1", MARGIN, wrong_mpr,
            MporCloseoutHorizon("13D", 13), TERMS,
            expected_identity=IDENTITY, initial_vm=80.0, cashflow_mode="BothPay",
        )


def test_symmetric_deflation_requires_exact_default_date_and_cannot_be_repeated():
    raw = bridge()
    no_default_point = NumerairePaths((D0, CLOSE), ((1.0, 1.4),), "ACT/365",
                                      IDENTITY.path_ids, IDENTITY)
    with pytest.raises(ValueError, match="exact numeraire grid"):
        deflate_symmetric_mpor_paths(raw, no_default_point)

    wrong_identity = replace(IDENTITY, run_id="other-run")
    wrong_run_numeraires = NumerairePaths(
        DATES, ((1.0, 1.25, 1.4),), "ACT/365", wrong_identity.path_ids, wrong_identity,
    )
    with pytest.raises(ValueError, match="identities and ordering"):
        deflate_symmetric_mpor_paths(raw, wrong_run_numeraires)

    deflated = deflate_symmetric_mpor_paths(raw, numeraires())
    with pytest.raises(TypeError, match="already deflated"):
        deflate_symmetric_mpor_paths(deflated, numeraires())

    with pytest.raises(ValueError, match=r"N\(0\)=1"):
        DeflatedSymmetricMporPaths(
            raw_paths=raw,
            reference_numeraires=(2.0,),
            default_numeraires=((1.25,),),
            deflated_exposure=((16.0,),),
            deflated_frozen_settled_collateral=((64.0,),),
            deflated_pending_vm=((16.0,),),
        )


def test_symmetric_bridge_requires_same_scenario_and_gap_event_axes():
    other = replace(IDENTITY, run_id="other")
    foreign = TradeMarkCube(marks().trade_ids, DATES, marks().marks, "EUR", "ACT/365",
                            other.path_ids, other)
    with pytest.raises(ValueError, match="scenario run, measure, clock and path identity"):
        symmetric_mpor_from_raw_marks(
            foreign, ASSIGNMENTS, "ns-1", MARGIN, CLOSEOUT, HORIZON, TERMS,
            expected_identity=IDENTITY, initial_vm=80.0, cashflow_mode="BothPay",
        )


def test_symmetric_bridge_rejects_missing_contractual_settlement_date():
    next_call = date(2025, 1, 3)
    sparse_dates = (D0, DEFAULT, next_call, CLOSE)
    sparse_marks = TradeMarkCube(
        ("receive", "pay"), sparse_dates,
        (((80.0, 140.0, 160.0, 9000.0),),
         ((0.0, -40.0, -40.0, 0.0),)),
        "EUR", "ACT/365", IDENTITY.path_ids, IDENTITY,
    )
    sparse_schedule = MarginEventSchedule(sparse_dates, (DEFAULT, next_call))

    with pytest.raises(ValueError, match="settlement date 2025-01-17 is missing"):
        symmetric_mpor_from_raw_marks(
            sparse_marks, ASSIGNMENTS, "ns-1", sparse_schedule, CLOSEOUT, HORIZON, TERMS,
            expected_identity=IDENTITY, initial_vm=80.0, cashflow_mode="BothPay",
        )
