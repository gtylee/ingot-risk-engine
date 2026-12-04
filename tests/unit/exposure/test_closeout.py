from datetime import date

import pytest

from ingot.collateral import (
    CsaTerms, CloseoutSchedule, CollateralizedCloseoutPaths,
    GapCashflowAccumulationFactors, MarginEventSchedule, PaidCashflowLedger,
    accumulate_gap_cashflows, collateralized_closeout_paths,
)
from ingot.exposure.closeout import (
    CloseoutCreditAdjustment, DefaultProbabilityIncrements, DeflatedCloseoutPaths,
    deflate_closeout_paths, integrate_closeout_credit,
)
from ingot.exposure.kernels import NumerairePaths, TradeMarkCube, deflate_marks
from ingot.scenario_identity import ScenarioIdentity

D = lambda n: date(2025, 1, n)
DATES = (D(1), D(2), D(3), D(4))
IDENTITY = ScenarioIdentity("closeout-run", "EUR", "EUR", "risk_neutral", D(1),
                            "ACT/365", (3, 7))


def raw_closeout(defaults=(D(2),), closes=(D(3),), values=((40.0, -20.0),), identity=IDENTITY):
    return CollateralizedCloseoutPaths(defaults, closes, values,
                                       tuple((0.0,) * len(identity.path_ids) for _ in defaults),
                                       "EUR", identity, "ns-1", "ledger-1", ("payment-1",), "policy-1",
                                       tuple(("payment-1",) for _ in defaults))


def numeraires(dates=DATES, values=((1, 2, 3, 4), (1, 2, 3, 4)), identity=IDENTITY):
    return NumerairePaths(dates, values, "ACT/365", identity.path_ids, identity)


def probabilities(defaults=(D(2),), values=(.25,), identity=IDENTITY,
                  obligor="Counterparty Ltd", role="counterparty"):
    return DefaultProbabilityIncrements(defaults, values, obligor, role, identity)


def test_deflates_at_closeout_tau_but_keeps_probability_mass_indexed_at_default_t():
    # N(default)=2 and N(closeout)=4: closeout values must divide by 4.
    out = deflate_closeout_paths(raw_closeout(closes=(D(4),)), numeraires(),
                                 probabilities(), probabilities(obligor="INGOT Ltd", role="own"))
    assert out.values == ((10.0, -5.0),)
    assert out.default_dates == (D(2),)
    assert out.closeout_dates == (D(4),)
    assert out.deflation_dates == (D(4),)
    assert out.counterparty_default_probabilities.dates == (D(2),)
    assert out.counterparty_default_probabilities.increments == (.25,)
    assert out.deflation_convention == "numeraire_at_closeout"
    assert out.netting_set == "ns-1"
    with pytest.raises(TypeError, match="raw CollateralizedCloseoutPaths"):
        deflate_closeout_paths(out, numeraires(), probabilities(), probabilities(obligor="INGOT Ltd", role="own"))


def test_zero_mpor_matches_ordinary_mark_deflation_at_the_same_date():
    defaults = (D(2), D(3))
    raw_values = ((20.0, -12.0), (30.0, 16.0))
    closeout = raw_closeout(defaults, defaults, raw_values)
    nums = numeraires()
    cp_pd = probabilities(defaults, (.1, .2))
    own_pd = probabilities(defaults, (.3, .4), obligor="INGOT Ltd", role="own")
    out = deflate_closeout_paths(closeout, nums, cp_pd, own_pd)
    cube = TradeMarkCube(("trade-1",), DATES,
                         (((0.0, 20.0, 30.0, 0.0), (0.0, -12.0, 16.0, 0.0)),),
                         "EUR", "ACT/365", IDENTITY.path_ids, IDENTITY)
    ordinary = deflate_marks(cube, nums)
    expected = tuple(tuple(ordinary.values[0][p][DATES.index(d)] for p in range(2))
                     for d in defaults)
    assert out.values == expected
    assert out.counterparty_default_probabilities.increments == (.1, .2)
    credit = integrate_closeout_credit(out, counterparty_recovery=.4, own_recovery=.3)
    expected_cva = .6 * sum(sum(max(v, 0) for v in row) / 2 * pd
                            for row, pd in zip(expected, (.1, .2)))
    expected_dva = .7 * sum(sum(max(-v, 0) for v in row) / 2 * pd
                            for row, pd in zip(expected, (.3, .4)))
    assert credit.cva == pytest.approx(expected_cva, abs=1e-12, rel=0)
    assert credit.dva == pytest.approx(expected_dva, abs=1e-12, rel=0)


def test_rejects_missing_exact_closeout_numeraire_date():
    with pytest.raises(ValueError, match="exact numeraire grid"):
        deflate_closeout_paths(raw_closeout(closes=(D(4),)),
                               numeraires(dates=DATES[:-1], values=((1, 2, 3), (1, 2, 3))),
                               probabilities(), probabilities(obligor="INGOT Ltd", role="own"))


def test_rejects_probability_dates_not_default_dates():
    with pytest.raises(ValueError, match="exact dates t"):
        deflate_closeout_paths(raw_closeout(), numeraires(), probabilities((D(3),), (.25,)),
                               probabilities((D(2),), (.1,), obligor="INGOT Ltd", role="own"))


def test_rejects_identity_or_order_mismatch():
    other = ScenarioIdentity("other-run", "EUR", "EUR", "risk_neutral", D(1),
                             "ACT/365", IDENTITY.path_ids)
    with pytest.raises(ValueError, match="identities must match"):
        deflate_closeout_paths(raw_closeout(), numeraires(identity=other), probabilities(),
                               probabilities(obligor="INGOT Ltd", role="own"))
    reversed_identity = ScenarioIdentity("closeout-run", "EUR", "EUR", "risk_neutral", D(1),
                                         "ACT/365", (7, 3))
    reversed_nums = numeraires(values=((1, 2, 3, 4), (1, 2, 3, 4)), identity=reversed_identity)
    with pytest.raises(ValueError, match="identities must match"):
        deflate_closeout_paths(raw_closeout(), reversed_nums, probabilities(),
                               probabilities(obligor="INGOT Ltd", role="own"))


def test_output_dataclass_rejects_axes_shape_and_identity_mismatch():
    with pytest.raises(ValueError, match="closeout date axis tau"):
        DeflatedCloseoutPaths(default_dates=(D(2),), closeout_dates=(D(3),), deflation_dates=(D(2),),
                              values=((1, 2),), currency="EUR", netting_set="ns-1",
                              gap_source_ledger_id="ledger-1", gap_source_payment_ids=("payment-1",),
                              gap_accumulation_policy_id="policy-1", gap_included_payment_ids=(("payment-1",),),
                              identity=IDENTITY,
                              counterparty_default_probabilities=probabilities(),
                              own_default_probabilities=probabilities(obligor="INGOT Ltd", role="own"))
    with pytest.raises(ValueError, match="dimensions"):
        DeflatedCloseoutPaths(default_dates=(D(2),), closeout_dates=(D(3),), deflation_dates=(D(3),),
                              values=((1,), (2,)), currency="EUR", netting_set="ns-1",
                              gap_source_ledger_id="ledger-1", gap_source_payment_ids=("payment-1",),
                              gap_accumulation_policy_id="policy-1", gap_included_payment_ids=(("payment-1",),),
                              identity=IDENTITY,
                              counterparty_default_probabilities=probabilities(),
                              own_default_probabilities=probabilities(obligor="INGOT Ltd", role="own"))
    with pytest.raises(ValueError, match="default probabilities must match"):
        DeflatedCloseoutPaths(default_dates=(D(2),), closeout_dates=(D(3),), deflation_dates=(D(3),),
                              values=((1, 2),), currency="EUR", netting_set="ns-1",
                              gap_source_ledger_id="ledger-1", gap_source_payment_ids=("payment-1",),
                              gap_accumulation_policy_id="policy-1", gap_included_payment_ids=(("payment-1",),),
                              identity=IDENTITY,
                              counterparty_default_probabilities=probabilities((D(3),), (.1,)),
                              own_default_probabilities=probabilities((D(3),), (.1,),
                                                                       obligor="INGOT Ltd", role="own"))


def test_two_path_two_default_unilateral_credit_integral_matches_hand_calculation():
    defaults, closes = (D(2), D(3)), (D(3), D(4))
    raw_values = ((10.0, -20.0), (30.0, -40.0))
    raw = raw_closeout(defaults, closes, raw_values)
    nums = numeraires(values=((1, 1, 1, 1), (1, 1, 1, 1)))
    cp_pd = probabilities(defaults, (.1, .3))
    own_pd = probabilities(defaults, (.2, .4), obligor="INGOT Ltd", role="own")
    paths = deflate_closeout_paths(raw, nums, cp_pd, own_pd)
    result = integrate_closeout_credit(paths, counterparty_recovery=.4, own_recovery=.3)
    # Per event: EPE=(5,15), ENE=(10,20); pathwise split precedes averaging.
    assert result.cva_by_default == pytest.approx((.3, 2.7), abs=1e-12, rel=0)
    assert result.dva_by_default == pytest.approx((1.4, 5.6), abs=1e-12, rel=0)
    assert result.cva == pytest.approx(3.0, abs=1e-12, rel=0)
    assert result.dva == pytest.approx(7.0, abs=1e-12, rel=0)
    assert result.default_dates == defaults
    assert result.closeout_dates == closes
    assert result.counterparty_obligor == "Counterparty Ltd"
    assert result.own_obligor == "INGOT Ltd"
    assert result.netting_set == "ns-1"
    assert result.gap_source_ledger_id == "ledger-1"
    assert result.gap_source_payment_ids == ("payment-1",)
    assert result.gap_included_payment_ids == (("payment-1",), ("payment-1",))
    assert result.gap_accumulation_policy_id == "policy-1"


def test_zero_hazard_full_recovery_and_zero_exposure_have_zero_adjustment():
    defaults, closes = (D(2), D(3)), (D(3), D(4))
    raw = raw_closeout(defaults, closes, ((12, -4), (-5, 8)))
    nums = numeraires(values=((1, 1, 1, 1), (1, 1, 1, 1)))
    zero_cp = probabilities(defaults, (0, 0))
    zero_own = probabilities(defaults, (0, 0), obligor="INGOT Ltd", role="own")
    no_hazard = deflate_closeout_paths(raw, nums, zero_cp, zero_own)
    zero = integrate_closeout_credit(no_hazard, counterparty_recovery=.4, own_recovery=.3)
    assert zero.cva == zero.dva == 0

    cp = probabilities(defaults, (.2, .3))
    own = probabilities(defaults, (.1, .4), obligor="INGOT Ltd", role="own")
    some_hazard = deflate_closeout_paths(raw, nums, cp, own)
    full_recovery = integrate_closeout_credit(some_hazard, counterparty_recovery=1, own_recovery=1)
    assert full_recovery.cva == full_recovery.dva == 0

    zero_raw = raw_closeout(defaults, closes, ((0, 0), (0, 0)))
    zero_exposure = deflate_closeout_paths(zero_raw, nums, cp, own)
    no_collateral_exposure = integrate_closeout_credit(
        zero_exposure, counterparty_recovery=.4, own_recovery=.3)
    assert no_collateral_exposure.cva == no_collateral_exposure.dva == 0


def test_exact_collateral_match_produces_zero_closeout_credit_adjustment():
    margin_dates = DATES
    margin = MarginEventSchedule(margin_dates, (D(2),))
    closeout_schedule = CloseoutSchedule((D(3),), (D(3),))
    ledger = PaidCashflowLedger("empty-ledger", "ns-1", (), (), (), "EUR",
                                IDENTITY.path_ids, IDENTITY)
    factors = GapCashflowAccumulationFactors(
        "empty-ledger", "zero-gap-policy", (), closeout_schedule.default_dates,
        closeout_schedule.closeout_dates, ((),), "EUR", IDENTITY.path_ids, IDENTITY,
    )
    gaps = accumulate_gap_cashflows(ledger, closeout_schedule, factors)
    raw = collateralized_closeout_paths(
        DATES, ((0, 0), (100, 100), (100, 100), (100, 100)), margin,
        closeout_schedule, CsaTerms(currency="EUR"), gap_cashflows=gaps,
        identity=IDENTITY, netting_set="ns-1",
    )
    assert raw.frozen_collateral == ((100, 100),)
    assert raw.raw_exposure == ((0, 0),)
    paths = deflate_closeout_paths(
        raw, numeraires(values=((1, 2, 3, 4), (1, 2, 3, 4))),
        probabilities((D(3),), (.2,)),
        probabilities((D(3),), (.3,), obligor="INGOT Ltd", role="own"),
    )
    result = integrate_closeout_credit(paths, counterparty_recovery=.4, own_recovery=.2)
    assert result.cva == result.dva == 0


def test_rejects_wrong_obligor_roles_and_probability_axes():
    defaults, closes = (D(2), D(3)), (D(3), D(4))
    raw = raw_closeout(defaults, closes, ((1, -1), (2, -2)))
    nums = numeraires(values=((1, 1, 1, 1), (1, 1, 1, 1)))
    cp = probabilities(defaults, (.1, .2))
    same_party_own = probabilities(defaults, (.2, .1), obligor="Counterparty Ltd", role="own")
    with pytest.raises(ValueError, match="independent parties"):
        deflate_closeout_paths(raw, nums, cp, same_party_own)
    wrong_role = probabilities(defaults, (.2, .1), obligor="INGOT Ltd", role="counterparty")
    with pytest.raises(ValueError, match="roles"):
        deflate_closeout_paths(raw, nums, cp, wrong_role)
    with pytest.raises(ValueError, match="exact dates t"):
        deflate_closeout_paths(raw, nums, cp,
                               probabilities((D(2), D(4)), (.2, .1), obligor="INGOT Ltd", role="own"))
