"""Pinned GBP pro-rata swaption price reduction and alpha bootstrap."""
from __future__ import annotations

from hashlib import sha256
from math import exp, isfinite, sqrt

from ingot.calibration.minimal_setup.gbp import MinimalGbpSwaptionBasket
from ingot.calibration.minimal_setup.joint.common import _date_df, _normal_cdf, _time
from ingot.calibration.minimal_setup.joint.types import (
    MinimalSetupSourceLgmFit, _SOURCE_SIMULATION_SHA256,
)
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.simulation.lgm import LGM1F, LGMParams

def _pro_rata_data(inst, discount: ContinuousCurveView,
                   projection: ContinuousCurveView) -> tuple[float, tuple[float, ...],
                                                              tuple[float, ...], float, int]:
    expected_currency = inst.convention.profile.currency
    allowed = {
        "EUR": ("ACT/360", "1Y", "6M", "ACT/360"),
        "GBP": ("ACT/365F", "6M", "3M", "ACT/365F"),
    }
    if expected_currency not in allowed:
        raise ValueError("only source EUR and GBP swaption conventions are supported")
    model_clock, fixed_freq, _, _ = allowed[expected_currency]
    if (inst.convention.model_day_count != model_clock
            or inst.convention.fixed_frequency != fixed_freq
            or inst.convention.coupon_projection != "at_par"
            or inst.convention.settlement != "physical"
            or inst.source_curve_digest != source_curve_digest(discount)
            or inst.projection_curve_digest != source_curve_digest(projection)
            or inst.asof != discount.reference_date or inst.asof != projection.reference_date):
        raise ValueError(f"{expected_currency} ORE proRata instrument/curve binding differs")
    if (any(abs(_date_df(discount, day) - value) > 1e-13
            for day, value in zip(inst.curve_dates, inst.curve_discounts))
            or any(abs(_date_df(projection, day) - value) > 1e-13
                   for day, value in zip(inst.curve_dates, inst.projection_discounts))):
        raise ValueError("dated source curves differ from the resolved calibration instrument")
    fixed_count = len(inst.schedule.payment_dates)
    floating = inst.floating_schedule
    ratio = int(len(floating) / fixed_count + 0.5)
    if ratio < 1 or len(floating) != ratio * fixed_count:
        raise ValueError("ORE proRata requires a constant integer floating/fixed coupon ratio")
    settlement = _date_df(discount, floating[0].accrual_start)
    fixed_dfs = tuple(_date_df(discount, day) for day in inst.schedule.payment_dates)
    corrections = [0.0] * fixed_count
    correction_at_settlement = 0.0
    index = 0
    for j in range(fixed_count):
        previous = current = 0.0
        for rr in range(ratio):
            coupon = floating[index]
            index += 1
            amount = (_date_df(projection, coupon.value_date)
                      / _date_df(projection, coupon.index_maturity_date) - 1.0
                      + coupon.spread * coupon.coupon_accrual)
            flat = (_date_df(discount, coupon.accrual_start)
                    / _date_df(discount, coupon.accrual_end) - 1.0)
            delta = (amount - flat) * _date_df(discount, coupon.payment_date)
            lambda_next = (rr + 1.0) / ratio
            previous += (1.0 - lambda_next) * delta
            current += lambda_next * delta
        if j:
            corrections[j - 1] += previous / fixed_dfs[j - 1]
        else:
            correction_at_settlement += previous / settlement
        corrections[j] += current / fixed_dfs[j]
    return settlement, fixed_dfs, tuple(corrections), correction_at_settlement, ratio


def _price_ore_prorata(inst, cashflow_data, alpha_times: tuple[float, ...],
                       alpha_values: tuple[float, ...]) -> float:
    settlement, fixed_dfs, corrections, settlement_corr, _ = cashflow_data
    asof, clock = inst.asof, inst.convention.model_day_count
    model = LGM1F(LGMParams(alpha_times, alpha_values, (), (0.03,),
        model_reference_date=asof, model_day_counter=clock,
        provenance="ore-minimalsetup-prorata-price"))
    expiry = _time(inst.quote.expiry, asof, clock)
    zeta = model.zeta(expiry)
    h0 = model.H(_time(inst.floating_schedule[0].accrual_start, asof, clock))
    hs = tuple(model.H(_time(day, asof, clock)) - h0
               for day in inst.schedule.payment_dates)
    coeffs = tuple((inst.quote.strike * accrual - correction) * discount
                   for accrual, correction, discount in zip(
                       inst.schedule.accrual_fractions, corrections, fixed_dfs))
    coeffs = coeffs[:-1] + (coeffs[-1] + fixed_dfs[-1],)
    constant = (1.0 + settlement_corr) * settlement
    if any(c <= 0 or not isfinite(c) for c in coeffs) or constant <= 0:
        raise ArithmeticError("ORE proRata reduction has invalid bond coefficients")
    direction = -1.0 if inst.quote.payer else 1.0
    if zeta <= 1e-24:
        return max(direction * (sum(coeffs) - constant), 0.0)

    def signed_value(y: float) -> float:
        return sum(c * exp(-h * y - 0.5 * h * h * zeta)
                   for c, h in zip(coeffs, hs)) - constant

    width = max(0.1, 10.0 * sqrt(zeta))
    left, right = -width, width
    for _ in range(24):
        if signed_value(left) > 0 > signed_value(right):
            break
        left *= 2.0
        right *= 2.0
    else:
        raise ArithmeticError("ORE proRata exercise boundary is unbracketed")
    for _ in range(96):
        middle = 0.5 * (left + right)
        if signed_value(middle) > 0:
            left = middle
        else:
            right = middle
    root = 0.5 * (left + right)
    scale = sqrt(zeta)
    if inst.quote.payer:
        price = (constant * _normal_cdf(-root / scale)
                 - sum(c * _normal_cdf(-(root + h * zeta) / scale)
                       for c, h in zip(coeffs, hs)))
    else:
        price = (sum(c * _normal_cdf((root + h * zeta) / scale)
                     for c, h in zip(coeffs, hs))
                 - constant * _normal_cdf(root / scale))
    if not isfinite(price) or price < -1e-12:
        raise ArithmeticError("invalid ORE proRata swaption price")
    return max(price, 0.0)


def fit_minimal_gbp_ore_prorata(basket: MinimalGbpSwaptionBasket, *, max_alpha: float,
                                bracket_steps: int = 64) -> MinimalSetupSourceLgmFit:
    """Bootstrap GBP LGM alphas from its 11 raw normal-vol helper premiums."""
    if (not isinstance(basket, MinimalGbpSwaptionBasket) or len(basket.targets) != 11
            or len(basket.instruments) != 11 or not isfinite(max_alpha) or max_alpha <= 0
            or bracket_steps < 40):
        raise ValueError("resolved eleven-point GBP basket and positive alpha bracket required")
    cashflows = tuple(_pro_rata_data(inst, basket.discount_curve, basket.projection_curve)
                      for inst in basket.instruments)
    targets = basket.targets
    for inst, target in zip(basket.instruments, targets):
        if (inst.convention.profile.currency != "GBP" or inst.quote.expiry != target.expiry
                or inst.convention.floating_frequency != ("3M" if target.swap_index == "GBP-CMS-1Y" else "6M")
                or abs(inst.target_price - target.price) > 1e-14):
            raise ValueError("GBP target index tenor, expiry, or market price differs from basket")
    times = tuple(_time(inst.quote.expiry, inst.asof, "ACT/365F") for inst in basket.instruments)
    if any(t <= 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("GBP source expiry times must be positive and increasing")
    values: list[float] = []
    for i, (inst, data) in enumerate(zip(basket.instruments, cashflows)):
        def model_price(alpha: float) -> float:
            return _price_ore_prorata(inst, data, times[:i], tuple(values + [alpha]))
        low, high = model_price(0.0), model_price(max_alpha)
        if low > inst.target_price + 1e-10 or high < inst.target_price - 1e-10:
            raise ValueError(f"GBP ORE proRata alpha root unbracketed at {inst.quote.quote_id}")
        left, right = 0.0, max_alpha
        for _ in range(bracket_steps):
            middle = 0.5 * (left + right)
            if model_price(middle) < inst.target_price:
                left = middle
            else:
                right = middle
        values.append(0.5 * (left + right))
    alpha_times = times[:-1]
    prices = tuple(_price_ore_prorata(inst, data, alpha_times, tuple(values))
                   for inst, data in zip(basket.instruments, cashflows))
    residuals = tuple(price - inst.target_price for price, inst in zip(prices, basket.instruments))
    if not all(isfinite(x) for x in (*values, *prices, *residuals)) or max(map(abs, residuals)) > 1e-8:
        raise ArithmeticError("GBP source proRata calibration price residual exceeds 1e-8")
    simulation_sha = dict(basket.source_hashes).get("simulation.xml")
    if simulation_sha != _SOURCE_SIMULATION_SHA256:
        raise ValueError("GBP basket is not bound to the pinned MinimalSetup simulation configuration")
    basket_fp = sha256(repr((tuple(inst.quote for inst in basket.instruments),
        tuple(inst.curve_discounts for inst in basket.instruments),
        tuple(inst.projection_discounts for inst in basket.instruments),
        tuple(inst.target_price for inst in basket.instruments))).encode()).hexdigest()
    return MinimalSetupSourceLgmFit("GBP", alpha_times, tuple(values),
        tuple(inst.target_price for inst in basket.instruments), prices, residuals,
        "ACT/365F", source_curve_digest(basket.discount_curve),
        source_curve_digest(basket.projection_curve), simulation_sha, basket_fp)
