from datetime import date

import pytest

from ingot.lifecycle.exercise import (
    ExerciseFeeTerm,
    ExerciseLifecycleTerms,
    ExercisePeriod,
    ExerciseSettlement,
    ExerciseStyle,
    FeeSettlementReference,
    SettlementMethod,
)


def terms(**overrides):
    values = {
        "style": ExerciseStyle.BERMUDAN,
        "exercise_dates": (date(2030, 1, 1), date(2031, 1, 1)),
        "effective_exercise_dates": (date(2030, 1, 1), date(2031, 1, 1)),
        "notice_dates": (date(2029, 12, 1), date(2030, 12, 1)),
        "notice_period": ExercisePeriod(1, "M"),
        "notice_calendar": "TARGET",
        "notice_convention": "Following",
        "settlement": ExerciseSettlement.PHYSICAL,
        "settlement_method": SettlementMethod.PHYSICAL_OTC,
        "option_payment_dates": (date(2030, 1, 1), date(2031, 1, 1)),
        "payoff_at_expiry": True,
        "mid_coupon_exercise": False,
        "automatic_exercise": False,
    }
    values.update(overrides)
    return ExerciseLifecycleTerms(**values)


def test_contract_preserves_exercise_notice_settlement_and_fee_terms():
    fee = ExerciseFeeTerm(0.001, "Percentage", date(2030, 7, 1))
    value = terms(exercise_fees=(ExerciseFeeTerm(0.01), fee),
                  fee_settlement_period=ExercisePeriod(5, "D"),
                  fee_settlement_calendar="TARGET", fee_settlement_convention="ModifiedFollowing",
                  fee_settlement_reference=FeeSettlementReference.EXERCISE_DATE,
                  fee_payment_dates=(date(2030, 1, 8), date(2031, 1, 8)))

    assert value.style is ExerciseStyle.BERMUDAN
    assert value.exercise_dates == (date(2030, 1, 1), date(2031, 1, 1))
    assert value.notice_dates == (date(2029, 12, 1), date(2030, 12, 1))
    assert value.exercise_fees == (ExerciseFeeTerm(0.01), fee)
    assert value.fee_payment_dates == (date(2030, 1, 8), date(2031, 1, 8))


@pytest.mark.parametrize(
    ("style", "dates"),
    [
        (ExerciseStyle.EUROPEAN, (date(2030, 1, 1), date(2031, 1, 1))),
        (ExerciseStyle.AMERICAN, (date(2030, 1, 1),)),
        (ExerciseStyle.BERMUDAN, ()),
    ],
)
def test_contract_rejects_invalid_style_date_counts(style, dates):
    with pytest.raises(ValueError, match="exercise"):
        terms(style=style, exercise_dates=dates,
              effective_exercise_dates=dates, notice_dates=dates,
              option_payment_dates=dates)


def test_contract_rejects_date_misalignment_and_duplicate_or_unordered_dates():
    with pytest.raises(ValueError, match="align"):
        terms(effective_exercise_dates=(date(2030, 1, 1),))
    with pytest.raises(ValueError, match="strictly increasing"):
        terms(exercise_dates=(date(2031, 1, 1), date(2030, 1, 1)))
    with pytest.raises(ValueError, match="strictly increasing"):
        terms(notice_dates=(date(2030, 1, 1), date(2030, 1, 1)))


@pytest.mark.parametrize("fraction", [0, 0.5, 1.5, float("inf")])
def test_contract_rejects_partial_or_invalid_exercise_fraction(fraction):
    with pytest.raises(ValueError, match="partial exercise|exercise_fraction"):
        terms(exercise_fraction=fraction)


def test_contract_rejects_incompatible_settlement_and_unsupported_fee_type():
    with pytest.raises(ValueError, match="incompatible"):
        terms(settlement=ExerciseSettlement.CASH)
    with pytest.raises(ValueError, match="Absolute or Percentage"):
        ExerciseFeeTerm(100, "Relative")


def test_contract_requires_a_base_fee_then_strictly_increasing_effective_dates():
    with pytest.raises(ValueError, match="undated base"):
        terms(exercise_fees=(ExerciseFeeTerm(100, start_date=date(2030, 1, 1)),
                             ExerciseFeeTerm(200, start_date=date(2031, 1, 1))))
    with pytest.raises(ValueError, match="strictly increasing"):
        terms(exercise_fees=(ExerciseFeeTerm(100),
                             ExerciseFeeTerm(200, start_date=date(2031, 1, 1)),
                             ExerciseFeeTerm(300, start_date=date(2030, 1, 1))))


def test_contract_enforces_ore_fee_clock_and_american_single_fee():
    with pytest.raises(ValueError, match="exercise fees settle relative"):
        terms(fee_settlement_reference=FeeSettlementReference.NOTICE_DATE)
    american = terms(
        style=ExerciseStyle.AMERICAN,
        exercise_dates=(date(2030, 1, 1), date(2031, 1, 1)),
        effective_exercise_dates=(date(2030, 1, 1), date(2031, 1, 1)),
        notice_dates=(date(2029, 12, 1), date(2030, 12, 1)),
        fee_settlement_reference=FeeSettlementReference.NOTICE_DATE,
    )
    with pytest.raises(ValueError, match="exactly one"):
        terms(style=ExerciseStyle.AMERICAN,
              exercise_dates=american.exercise_dates,
              effective_exercise_dates=american.effective_exercise_dates,
              notice_dates=american.notice_dates,
              fee_settlement_reference=FeeSettlementReference.NOTICE_DATE,
              exercise_fees=(ExerciseFeeTerm(1), ExerciseFeeTerm(2)),
              fee_payment_dates=(date(2029, 12, 2), date(2030, 12, 2)))
