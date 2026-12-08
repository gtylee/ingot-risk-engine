from dataclasses import FrozenInstanceError
from datetime import date
from pathlib import Path

import pytest

from ingot.domain import CompiledCashflow, EvaluatedFXForward, FXForward, RunRequest, Swap, SwapLeg, ValuationContext
from ingot.pricing import UnsupportedConfiguration, price


ASOF = date(2025, 1, 2)


def leg(*, payer: bool, currency: str = "EUR", leg_type: str = "fixed", fixed_rate: float | None = 0.03) -> SwapLeg:
    return SwapLeg(
        payer=payer,
        currency=currency,
        notional=1_000_000,
        leg_type=leg_type,
        start=date(2025, 1, 2),
        end=date(2026, 1, 2),
        tenor="1Y",
        calendar="TARGET",
        convention="Following",
        term_convention="ModifiedFollowing",
        day_count="30/360",
        fixed_rate=fixed_rate,
        index="EUR-EURIBOR-6M" if leg_type == "float" else None,
    )


def request(trades: tuple[Swap, ...] | None = None, *, base_currency: str = "EUR") -> RunRequest:
    trades = trades or (Swap("T1", "CP1", "NS1", (leg(payer=True), leg(payer=False))),)
    return RunRequest(
        context=ValuationContext(ASOF, base_currency),
        portfolio=trades,
        input_dir=Path("in"),
        output_dir=Path("out"),
        market_data_file=Path("market.xml"),
        fixing_data_file=None,
        curve_config_file=Path("curve.xml"),
        conventions_file=Path("conventions.xml"),
        market_config_file=Path("market-config.xml"),
        market_configuration="pricing",
        reports={"npv": "npv.csv"},
    )


def flow(*, trade_id: str = "T1", leg_no: int = 0, cashflow_no: int = 0,
         payer: bool = True, currency: str = "EUR", coupon: float = 0.03,
         notional: float = 1_000_000, accrual: float = 0.5,
         discount_factor: float = 0.98, pay_date: date = date(2025, 7, 2)) -> CompiledCashflow:
    accrual_end = pay_date if pay_date > ASOF else date(2025, 7, 2)
    return CompiledCashflow(
        trade_id=trade_id,
        leg_no=leg_no,
        cashflow_no=cashflow_no,
        pay_date=pay_date,
        accrual_start=ASOF,
        accrual_end=accrual_end,
        accrual=accrual,
        notional=notional,
        coupon=coupon,
        payer=payer,
        currency=currency,
        discount_factor=discount_factor,
    )


def test_pure_signed_discounted_cashflows_and_per_trade_npvs() -> None:
    req = request()
    flows = (flow(leg_no=0, payer=True), flow(leg_no=1, cashflow_no=0, payer=False, coupon=0.02))

    result = price(req, flows)

    assert [item.amount for item in result.cashflows] == pytest.approx([-15_000, 10_000])
    assert [item.present_value for item in result.cashflows] == pytest.approx([-14_700, 9_800])
    assert result.npvs == {"T1": pytest.approx(-4_900)}
    assert result.cashflows[0].flow is flows[0]
    assert result.context is req.context
    assert result.trades == req.portfolio


def test_empty_trade_cashflows_have_zero_npv() -> None:
    req = request()
    assert price(req, ()).npvs == {"T1": 0.0}


@pytest.mark.parametrize("kwargs", [
    {"notional": 0}, {"notional": float("nan")}, {"accrual": 0},
    {"discount_factor": 0}, {"coupon": float("inf")},
])
def test_invalid_compiled_cashflow_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        flow(**kwargs)


def test_unknown_trade_and_invalid_leg_are_rejected() -> None:
    req = request()
    with pytest.raises(ValueError, match="unknown trade"):
        price(req, (flow(trade_id="OTHER"),))
    with pytest.raises(ValueError, match="missing leg"):
        price(req, (flow(leg_no=2),))


def test_duplicate_cashflow_identity_is_rejected() -> None:
    one = flow()
    with pytest.raises(ValueError, match="duplicate cashflow"):
        price(request(), (one, one))


def test_wrong_sign_metadata_or_currency_is_rejected() -> None:
    with pytest.raises(ValueError, match="payer/currency"):
        price(request(), (flow(payer=False),))
    usd_trade = Swap("T1", "CP1", "NS1", (leg(payer=True, currency="USD"),))
    with pytest.raises(UnsupportedConfiguration, match="explicit bound FX market"):
        price(request((usd_trade,)), (flow(currency="USD"),))


def test_deliverable_fx_forward_uses_two_discounted_base_currency_legs() -> None:
    trade = FXForward("FX1", "CP1", "NS1", date(2025, 7, 2), "GBP", 100.0, "USD", 125.0)
    req = request((trade,))
    evaluated = EvaluatedFXForward("FX1", 0.98, 0.97, 1.25, 1.0, "GBP", "GBP", 100.0)

    result = price(req, (evaluated,))

    assert result.npvs["FX1"] == pytest.approx(1.25)
    assert result.valuations[0].npv_local == pytest.approx(1.0)
    assert result.valuations[0].npv_currency == "GBP"


def test_paid_or_valuation_date_cashflow_fails_closed() -> None:
    with pytest.raises(UnsupportedConfiguration, match="settled/accrued"):
        price(request(), (flow(pay_date=ASOF),))


def test_domain_values_are_frozen_and_normalize_currency() -> None:
    context = ValuationContext(ASOF, "eur")
    assert context.base_currency == "EUR"
    with pytest.raises(FrozenInstanceError):
        context.asof = date(2025, 1, 3)  # type: ignore[misc]
    assert leg(payer=True, currency="eur").currency == "EUR"


def test_invalid_domain_data_rejected() -> None:
    with pytest.raises(ValueError, match="requires fixed_rate"):
        leg(payer=True, fixed_rate=None)
    with pytest.raises(ValueError, match="requires an index"):
        SwapLeg(True, "EUR", 1_000, "float", date(2025, 1, 2), date(2026, 1, 2),
                "6M", "TARGET", "Following", "ModifiedFollowing", "30/360", None, None)
    with pytest.raises(ValueError, match="after start"):
        SwapLeg(True, "EUR", 100, "fixed", date(2025, 1, 2), date(2025, 1, 2),
                "1Y", "TARGET", "Following", "ModifiedFollowing", "30/360", 0.01)
    with pytest.raises(ValueError, match="unique"):
        request((Swap("T1", "CP1", "NS1", (leg(payer=True),)),
                 Swap("T1", "CP2", "NS2", (leg(payer=True),))))

def test_fx_forward_uses_independent_traded_cross_before_third_currency_reporting():
    trade = FXForward("FX1", "CP1", "NS1", date(2025, 7, 2), "GBP", 100.0, "USD", 125.0)
    req = request((trade,), base_currency="EUR")
    evaluated = EvaluatedFXForward("FX1", .98, .97, 1.25, .90, "USD","GBP",100.,
                                  bought_fx_to_sold=1.4)
    result = price(req,(evaluated,))
    local = 100*.98*1.4-125*.97
    assert result.valuations[0].npv_local == pytest.approx(local)
    assert result.npvs["FX1"] == pytest.approx(local*.90)
    # Notional is independently converted using its own reporting quote.
    assert result.valuations[0].notional_base == pytest.approx(125.)
