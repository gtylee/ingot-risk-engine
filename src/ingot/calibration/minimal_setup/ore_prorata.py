"""Source-specific EUR LGM proRata swaption price and alpha bootstrap.

Implements the cashflow reduction in pinned QuantExt
analyticlgmswaptionengine.cpp, not a dependency on that engine at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import erf, isfinite, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import SwaptionInstrument
from ingot.market.minimal_setup import MinimalSetupActualCurveBasket
from ingot.simulation.lgm import LGM1F, LGMParams


@dataclass(frozen=True, slots=True)
class ProRataCashflows:
    settlement_discount: float
    fixed_discounts: tuple[float, ...]
    fixed_amount_corrections: tuple[float, ...]
    settlement_correction: float
    floating_to_fixed_ratio: int


@dataclass(frozen=True, slots=True)
class MinimalEurOreConventionFit:
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    market_prices: tuple[float, ...]
    model_prices: tuple[float, ...]
    price_residuals: tuple[float, ...]
    model_clock: str
    float_spread_mapping: str
    source_curve_digest: str
    projection_curve_digest: str
    source_simulation_sha256: str
    model_scope: str = "pinned ORE proRata payoff and ACT/360 clock; no native engine run"


def _normal(x: float) -> float:
    return .5 * (1. + erf(x / sqrt(2.)))


def compile_prorata_cashflows(inst: SwaptionInstrument, discount_curve,
                              projection_curve) -> ProRataCashflows:
    """Map float/discount basis to adjacent fixed payments like QuantExt."""
    if (inst.convention.currency != "EUR" or inst.convention.coupon_projection != "at_par"
            or inst.convention.fixed_frequency != "1Y"
            or inst.convention.floating_frequency != "6M"
            or inst.source_curve_digest != source_curve_digest(discount_curve)
            or inst.projection_curve_digest != source_curve_digest(projection_curve)):
        raise ValueError("pinned EUR proRata instrument and curve roles required")
    if (any(abs(float(discount_curve.discount_date(day))-value) > 1e-13
            for day,value in zip(inst.curve_dates,inst.curve_discounts))
            or any(abs(float(projection_curve.discount_date(day))-value) > 1e-13
                   for day,value in zip(inst.curve_dates,inst.projection_discounts))):
        raise ValueError("dated source curves differ from resolved swaption instrument")
    fixed = inst.schedule
    floating = inst.floating_schedule
    ratio_real = len(floating) / len(fixed.payment_dates)
    ratio = int(ratio_real + .5)
    if ratio != 2 or len(floating) != ratio * len(fixed.payment_dates):
        raise ValueError("pinned proRata mapping requires two float coupons per fixed coupon")
    def df(curve, day):
        value = float(curve.discount_date(day))
        if not isfinite(value) or value <= 0:
            raise ValueError("nonfinite or nonpositive source discount")
        return value
    settlement = df(discount_curve, floating[0].accrual_start)
    fixed_dfs = tuple(df(discount_curve, day) for day in fixed.payment_dates)
    corrections = [0.] * len(fixed_dfs)
    settlement_correction = 0.
    index = 0
    for j in range(len(fixed_dfs)):
        previous, current = 0., 0.
        for rr in range(ratio):
            coupon = floating[index]
            index += 1
            # QL at-par coupon amount and QuantExt flatAmount, both unit
            # nominal. The amount is frozen at calibration time.
            amount = (df(projection_curve, coupon.value_date)
                      / df(projection_curve, coupon.accrual_end) - 1.
                      + coupon.spread * coupon.coupon_accrual)
            flat = (df(discount_curve, coupon.accrual_start)
                    / df(discount_curve, coupon.accrual_end) - 1.)
            correction = (amount - flat) * df(discount_curve, coupon.payment_date)
            lambda_next = (rr + 1.) / ratio
            previous += (1. - lambda_next) * correction
            current += lambda_next * correction
        if j:
            corrections[j-1] += previous / fixed_dfs[j-1]
        else:
            settlement_correction += previous / settlement
        corrections[j] += current / fixed_dfs[j]
    if not all(isfinite(x) for x in (*corrections, settlement_correction)):
        raise ArithmeticError("nonfinite proRata correction")
    return ProRataCashflows(settlement, fixed_dfs, tuple(corrections),
                            settlement_correction, ratio)


def price_prorata_swaption(inst: SwaptionInstrument, cashflows: ProRataCashflows,
                           asof: date, alpha_times: tuple[float, ...],
                           alpha_values: tuple[float, ...], *, kappa: float = .03,
                           model_clock: str = "ACT/360") -> float:
    """Integrate the signed source cashflow polynomial at exercise."""
    if model_clock != "ACT/360" or inst.asof != asof or kappa != .03:
        raise ValueError("pinned ORE EUR LGM ACT/360 clock and constant kappa .03 required")
    if (len(cashflows.fixed_discounts) != len(inst.schedule.payment_dates)
            or len(cashflows.fixed_amount_corrections) != len(inst.schedule.payment_dates)):
        raise ValueError("proRata cashflows differ from fixed schedule")
    model = LGM1F(LGMParams(alpha_times, alpha_values, (), (kappa,),
        model_reference_date=asof, model_day_counter=model_clock,
        provenance="pinned-ore-prorata-price"))
    expiry = (inst.quote.expiry-asof).days/360.
    zeta = model.zeta(expiry)
    h0 = model.H((inst.floating_schedule[0].accrual_start-asof).days/360.)
    hs = tuple(model.H((day-asof).days/360.)-h0
               for day in inst.schedule.payment_dates)
    coefficients = tuple((inst.quote.strike * accrual - spread) * discount
        for accrual, spread, discount in zip(inst.schedule.accrual_fractions,
            cashflows.fixed_amount_corrections, cashflows.fixed_discounts))
    coefficients = coefficients[:-1] + (coefficients[-1] + cashflows.fixed_discounts[-1],)
    constant = (1. + cashflows.settlement_correction) * cashflows.settlement_discount
    if any(value <= 0 for value in coefficients):
        raise ValueError("pinned proRata root requires positive bond coefficients")
    sign = -1. if inst.quote.payer else 1.
    if zeta <= 1e-24:
        return max(sign * (sum(coefficients)-constant), 0.)
    def signed_swap(y: float) -> float:
        from math import exp
        return sum(c*exp(-h*y-.5*h*h*zeta) for c,h in zip(coefficients,hs))-constant
    width = max(.1, 10.*sqrt(zeta))
    left, right = -width, width
    for _ in range(20):
        if signed_swap(left) > 0 > signed_swap(right):
            break
        left *= 2.
        right *= 2.
    else:
        raise ArithmeticError("proRata exercise root is unbracketed")
    for _ in range(90):
        mid = (left+right)/2.
        if signed_swap(mid) > 0:
            left = mid
        else:
            right = mid
    root = (left+right)/2.
    scale = sqrt(zeta)
    if inst.quote.payer:
        price = constant*_normal(-root/scale) - sum(
            c*_normal(-(root+h*zeta)/scale) for c,h in zip(coefficients,hs))
    else:
        price = sum(c*_normal((root+h*zeta)/scale) for c,h in zip(coefficients,hs))\
            - constant*_normal(root/scale)
    if not isfinite(price) or price < -1e-12:
        raise ArithmeticError("invalid proRata swaption price")
    return max(price, 0.)


def fit_minimal_eur_ore_convention(actual: MinimalSetupActualCurveBasket,
                                   source_input: str | Path, *, max_alpha: float,
                                   bracket_steps: int = 48) -> MinimalEurOreConventionFit:
    """Bootstrap eleven source premiums with the ORE cashflow/clock choices."""
    if not isinstance(actual, MinimalSetupActualCurveBasket):
        raise TypeError("source-bound MinimalSetup EUR basket required")
    if not isfinite(max_alpha) or max_alpha <= 0 or bracket_steps < 32:
        raise ValueError("positive alpha bound and at least 32 bracket steps required")
    source = Path(source_input) / "simulation.xml"
    if source.is_symlink() or not source.is_file():
        raise ValueError("regular source simulation XML required")
    contents = source.read_bytes()
    digest = sha256(contents).hexdigest()
    if dict(actual.basket.observation.source_hashes).get("simulation.xml") != digest:
        raise ValueError("simulation XML differs from resolved basket")
    lgm = ET.fromstring(contents).find("./CrossAssetModel/InterestRateModels/LGM[@ccy='EUR']")
    if lgm is None:
        raise ValueError("source EUR LGM node missing")
    for path, expected in (("./CalibrationType", "Bootstrap"),
                           ("./Volatility/Calibrate", "Y"),
                           ("./Volatility/VolatilityType", "Hagan"),
                           ("./Volatility/ParamType", "Piecewise"),
                           ("./Reversion/Calibrate", "N"),
                           ("./Reversion/ReversionType", "HullWhite"),
                           ("./Reversion/ParamType", "Constant"),
                           ("./Reversion/InitialValue", "0.03")):
        if (lgm.findtext(path) or "").strip() != expected:
            raise ValueError(f"unsupported EUR LGM source {path}")
    if ((lgm.findtext("./FloatSpreadMapping") or "proRata").strip() != "proRata"
            or (lgm.findtext("./Reversion/TimeGrid") or "").strip()
            or (lgm.findtext("./ParameterTransformation/ShiftHorizon") or "").strip() != "0.0"
            or (lgm.findtext("./ParameterTransformation/Scaling") or "").strip() != "1.0"):
        raise ValueError("unsupported EUR LGM spread mapping, reversion grid or transformation")
    grid = tuple(float(x.strip()) for x in (lgm.findtext("./Volatility/TimeGrid") or "").split(",") if x.strip())
    initial = tuple(float(x.strip()) for x in (lgm.findtext("./Volatility/InitialValue") or "").split(",") if x.strip())
    if grid != (1.,2.,3.,4.,5.,7.,10.) or initial != (.01,)*8:
        raise ValueError("source alpha grid or initial values differ")
    if (actual.discount.source.day_counter != "ACT/360"
            or actual.projection.source.day_counter != "ACT/360"):
        raise ValueError("ORE model source curves must use ACT/360")
    instruments = actual.basket.instruments
    if len(instruments) != 11:
        raise ValueError("eleven source swaption targets required")
    times = tuple((inst.quote.expiry - inst.asof).days/360. for inst in instruments)
    if any(t <= 0 for t in times) or any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError("source model expiry times must be positive and unique")
    cashflows = tuple(compile_prorata_cashflows(inst,actual.discount,actual.projection)
                      for inst in instruments)
    values = []
    for index,(inst,cashflow) in enumerate(zip(instruments,cashflows)):
        def model_price(alpha: float) -> float:
            return price_prorata_swaption(inst,cashflow,inst.asof,times[:index],
                tuple(values+[alpha]))
        lo,hi = 0.,max_alpha
        if model_price(lo) > inst.target_price+1e-10 or model_price(hi) < inst.target_price-1e-10:
            raise ValueError(f"proRata alpha root unbracketed at {inst.quote.quote_id}")
        for _ in range(bracket_steps):
            mid = (lo+hi)/2.
            if model_price(mid) < inst.target_price:
                lo = mid
            else:
                hi = mid
        values.append((lo+hi)/2.)
    prices = tuple(price_prorata_swaption(inst,cashflow,inst.asof,times[:-1],
        tuple(values)) for inst,cashflow in zip(instruments,cashflows))
    residuals = tuple(p-inst.target_price for p,inst in zip(prices,instruments))
    if max(abs(x) for x in residuals) > 1e-8:
        raise ArithmeticError("proRata source basket price residual exceeds 1e-8")
    return MinimalEurOreConventionFit(times[:-1],tuple(values),
        tuple(inst.target_price for inst in instruments),prices,residuals,
        "ACT/360","proRata",source_curve_digest(actual.discount),
        source_curve_digest(actual.projection),digest)


for _value in (ProRataCashflows, MinimalEurOreConventionFit, compile_prorata_cashflows,
               price_prorata_swaption, fit_minimal_eur_ore_convention):
    _value.__module__ = "ingot.calibration.minimal_setup_ore_prorata"
