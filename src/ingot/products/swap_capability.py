"""Operation bindings for the existing local swap pricing kernels."""
from __future__ import annotations

from ingot.cashflows.native_swap_pricing import price_native_swap
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.products.capabilities import ProductCapability
from ingot.scenario_pricing.lgm_swap_paths import LgmSwapPathBindings, price_lgm_swap_path_marks
from ingot.staged_swap_valuation import swap_state_coordinate_delta


def price_swap(trade: Swap, **market_context):
    """Call the established deterministic native swap kernel."""
    return price_native_swap(trade, **market_context)


def value_swap_on_states(bindings: LgmSwapPathBindings, *, capture_payment=None):
    """Value swap coupons using the existing LGM state-path implementation."""
    if not isinstance(bindings, LgmSwapPathBindings):
        raise UnsupportedAnalyticsError(
            "swap state valuation requires resolved LGM path bindings and market roles")
    return price_lgm_swap_path_marks(bindings, capture_payment=capture_payment)


def paid_swap_cashflows(rows):
    """Return settled rows from an existing native valuation result."""
    try:
        trade, cashflows = rows
    except (TypeError, ValueError) as exc:
        raise TypeError("paid swap cashflows require native trade valuation and cashflow rows") from exc
    if not hasattr(trade, "trade_id") or not isinstance(cashflows, tuple):
        raise TypeError("paid swap cashflows require native trade valuation and cashflow rows")
    return tuple(row for row in cashflows if row.settled)


def state_coordinate_delta(*, plan, scenarios, date, path_id, bump=1e-5):
    """Expose the shared swap central finite-difference state coordinate."""
    return swap_state_coordinate_delta(plan=plan, scenarios=scenarios, date=date,
                                       path_id=path_id, bump=bump, price=value_swap_on_states)


SWAP = ProductCapability(
    product="Swap",
    handlers={"price": price_swap, "value_on_states": value_swap_on_states,
              "paid_cashflows": paid_swap_cashflows,
              "state_delta": state_coordinate_delta},
    unsupported={},
    market_roles=("discount_curve_by_currency", "projection_curve_by_index", "fixing_history"),
    lifecycle_events=("fixing", "coupon_payment", "settlement_date_inclusion_policy"),
)
