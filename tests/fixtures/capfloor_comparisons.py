"""Portable arithmetic comparison of the original source CapFloor diagnostic."""
from math import fsum, isfinite, ulp

# High-precision checkpoint from the earlier separately priced source
# (the native monetary report has six decimals, tested independently).
_CHECKPOINT_USD = {
    "cap_01": -33040.494948997621,
    "floor_01": 17982.499505528165,
    "collar_02": 15057.995443469454,
}


def capfloor_npv_rounding_atol(gross_pv: float) -> float:
    """Bound last-bit arithmetic variation, using gross not signed PV.

    The source independently computes and accumulates 43--86 optionlet
    contributions. On Linux the largest variation was 48.3 gross ULPs,
    versus the prior Mac result. Allow 64 gross ULPs, retaining the
    original 1e-10 floor and a strict 1e-9 currency-unit ceiling (still
    500 times smaller than a half-unit of the six-decimal native report).
    """
    if not isfinite(gross_pv) or gross_pv < 0:
        raise ValueError("finite nonnegative gross source PV required")
    return max(1e-10, min(1e-9, 64 * ulp(gross_pv)))


def assert_capfloor_checkpoint_npvs(trades) -> None:
    assert {trade.trade_id for trade in trades} == _CHECKPOINT_USD.keys()
    for trade in trades:
        gross = fsum(abs(row.signed_usd_pv) for row in trade.rows)
        expected = _CHECKPOINT_USD[trade.trade_id]
        tolerance = capfloor_npv_rounding_atol(gross)
        assert abs(trade.usd_npv - expected) <= tolerance, (
            trade.trade_id, trade.usd_npv, expected, gross, tolerance,
        )
