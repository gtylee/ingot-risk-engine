"""Original MinimalSetup at-par EUR swap on identified domestic-measure paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256

import numpy as np

from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.curve_views import curve_fingerprint
from ingot.adapters.model_inputs.minimal_setup_eur import MinimalSetupActualCurveBasket
from ingot.adapters.product_inputs.minimal_setup_portfolio import MinimalSetupPortfolioDiagnostic
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint


@dataclass(frozen=True, slots=True)
class MinimalSetupSwapPathValues:
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    trade_id: str
    marks_eur: np.ndarray                 # [date,path], ex-dividend
    paid_eur: np.ndarray                  # [date,path], signed payments
    paid_coupons: tuple[tuple[int, int, tuple[float, ...]], ...]
    ordinary_t0: float
    source_digest: str
    eur_model_fingerprint: str
    discount_fingerprint: str
    projection_digest: str
    model_spec_fingerprint: str
    path_curve_fingerprints: tuple[str, str]
    grid_model_times: tuple[float, ...]
    scope: str = "source_bound_INGOT_at_par_two_LGM_paths"

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.identity.path_ids))
        for name in ("marks_eur", "paid_eur"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite [date,path] values")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if (not self.dates or self.dates[0] != self.identity.clock_reference_date
                or self.identity.measure != DOMESTIC_BANK_ACCOUNT or not self.trade_id
                or len(self.source_digest) != 64
                or len(self.grid_model_times) != len(self.dates)
                or len(self.path_curve_fingerprints) != 2
                or not self.model_spec_fingerprint):
            raise ValueError("MinimalSetup path result requires a bound EUR domestic identity")
        if (len(self.paid_coupons) != len({(leg, coupon) for leg, coupon, _ in self.paid_coupons})
                or any(len(amounts) != shape[1] or not np.isfinite(amounts).all()
                       for _, _, amounts in self.paid_coupons)):
            raise ValueError("paid coupons require unique identities and finite path amounts")

    def deflated_gain(self, paths: DomesticGaussianPaths) -> np.ndarray:
        if (paths.identity != self.identity or paths.grid.calendar_dates != self.dates
                or paths.grid.model_times != self.grid_model_times
                or paths.model_spec_fingerprint != self.model_spec_fingerprint
                or paths.curve_fingerprints != self.path_curve_fingerprints
                or paths.model_fingerprints[0] != self.eur_model_fingerprint):
            raise ValueError("gain path identity, model, curves or dates differ from swap marks")
        deflator = paths.domestic_deflator
        return self.marks_eur * deflator + np.cumsum(self.paid_eur * deflator, axis=0)


def price_minimal_setup_swap_paths(
    contract: MinimalSetupPortfolioDiagnostic,
    actual: MinimalSetupActualCurveBasket,
    paths: DomesticGaussianPaths,
    eur_params: LGMParams,
) -> MinimalSetupSwapPathValues:
    """Use the reviewed at-par fixing end, distinct from index maturity.

    The deterministic projection basis is held fixed. Before a fixing, the
    payment-bond Gaussian adjustment prices the index payoff; on the exact
    fixing date the raw index rate is frozen. Payments are recorded once.
    """
    if (contract.trade_id != "Swap_20y" or contract.coupon_projection != "at_par"
            or contract.asof != actual.closure.snapshot.asof or contract.currency != "EUR"
            or paths.identity.measure != DOMESTIC_BANK_ACCOUNT
            or paths.domestic_currency != "EUR" or paths.foreign_currency != "GBP"
            or paths.grid.calendar_dates[0] != contract.asof
            or paths.grid.model_clock != "ACT/365F"):
        raise ValueError("original MinimalSetup at-par contract and EUR/GBP domestic paths required")
    if (len(contract.rows) != 60 or len({(row.leg_no, row.cashflow_no) for row in contract.rows}) != 60
            or any(row.trade_id != contract.trade_id or row.payment_date != row.accrual_end
                   for row in contract.rows)):
        raise ValueError("source MinimalSetup dated coupon schedule differs")
    if (dict(contract.eur_source_hashes) != dict(actual.closure.source_hashes)
            or paths.model_fingerprints[0] != parameter_fingerprint(eur_params)
            or paths.curve_fingerprints[0] != curve_fingerprint(
                actual.discount, paths.grid.calendar_dates, paths.grid.model_times)):
        raise ValueError("MinimalSetup source curve or EUR calibrated model differs from paths")
    if any(abs(actual.projection.time_from_date(day) - t) > 1e-12
           for day, t in zip(paths.grid.calendar_dates, paths.grid.model_times)):
        raise ValueError("projection date clock differs from scenario grid")
    dates = paths.grid.calendar_dates
    date_index = {day: i for i, day in enumerate(dates)}
    required = {contract.asof}
    for row in contract.rows:
        if row.payment_date > contract.asof:
            required.add(row.payment_date)
            if row.fixing_date is not None:
                if row.fixing_date <= contract.asof:
                    raise ValueError("historical MinimalSetup fixing needs explicit supplied history")
                required.add(row.fixing_date)
            for day in (row.accrual_start, row.accrual_end):
                if day >= contract.asof:
                    required.add(day)
    if not required.issubset(date_index):
        raise ValueError("path grid omits a contractual fixing, accrual or payment date")
    ndate, npath = paths.rate_domestic.shape
    marks, paid = np.zeros((ndate, npath)), np.zeros((ndate, npath))
    details = []
    model = LGM1F(eur_params)
    projection = actual.projection
    discount = actual.discount
    for row in contract.rows:
        if row.payment_date <= contract.asof:
            continue
        payment_index = date_index[row.payment_date]
        payment_time = paths.grid.model_times[payment_index]
        locked_rate = None
        paid_amount = None
        for di in range(payment_index + 1):
            day, t = dates[di], paths.grid.model_times[di]
            x = paths.rate_domestic[di]
            if row.fixing_date is None:
                if abs(row.signed_amount - 10_000_000.0 * row.accrual * row.rate) > 1e-7:
                    raise ValueError("source fixed notional or receiver sign changed")
                amount = np.full(npath, row.signed_amount)
            else:
                if (row.leg_no != 1 or row.index_fixing is None
                        or row.fixing_value_date is None or row.fixing_end_date is None):
                    raise ValueError("source floating coupon is incomplete")
                quoted_tau = (row.fixing_end_date - row.fixing_value_date).days / 360.0
                source_rate = (projection.discount_date(row.fixing_value_date)
                               / projection.discount_date(row.fixing_end_date) - 1.0) / quoted_tau
                if abs(source_rate - row.index_fixing) > 1e-10:
                    raise ValueError("source at-par fixing differs from projection curve")
                if locked_rate is not None:
                    index_rate = locked_rate
                else:
                    fixing_time = discount.time_from_date(row.fixing_date)
                    value_time = discount.time_from_date(row.fixing_value_date)
                    end_time = discount.time_from_date(row.fixing_end_date)
                    if not t <= fixing_time <= value_time < end_time:
                        raise ValueError("at-par fixing, value and projection end order changed")
                    index_accrual = (row.fixing_end_date - row.fixing_value_date).days / 360.0
                    basis = (projection.discount_date(row.fixing_value_date)
                             / projection.discount_date(row.fixing_end_date)
                             / (discount.discount_date(row.fixing_value_date)
                                / discount.discount_date(row.fixing_end_date)))
                    ratio = (model.conditional_bond(t, value_time, x, discount)
                             / model.conditional_bond(t, end_time, x, discount))
                    adjustment = (1.0 if day == row.fixing_date else np.exp(
                        (model.H(end_time) - model.H(value_time))
                        * (model.H(end_time) - model.H(payment_time))
                        * (model.zeta(fixing_time) - model.zeta(t))))
                    index_rate = (basis * ratio * adjustment - 1.0) / index_accrual
                    if day == row.fixing_date:
                        locked_rate = np.array(index_rate, dtype=float, copy=True)
                # The pinned source has 10m notional and zero spread; retain
                # the contractual coupon accrual distinct from index accrual.
                amount = -10_000_000.0 * row.accrual * index_rate
                if abs(row.signed_amount + 10_000_000.0 * row.accrual * row.rate) > 1e-7:
                    raise ValueError("source floating notional, payer sign or spread changed")
            if di == payment_index:
                paid[di] += amount
                paid_amount = tuple(float(v) for v in amount)
            else:
                marks[di] += amount * model.conditional_bond(t, payment_time, x, discount)
        details.append((row.leg_no, row.cashflow_no, paid_amount))
    source_digest = sha256(repr((contract.eur_source_hashes, contract.gbp_fx_source_hashes,
                                 contract.portfolio_sha256, contract.pricing_engine_sha256,
                                 contract.coupon_projection, contract.rows)).encode()).hexdigest()
    return MinimalSetupSwapPathValues(dates, paths.identity, contract.trade_id,
                                      marks, paid, tuple(details), contract.npv,
                                      source_digest, parameter_fingerprint(eur_params),
                                      paths.curve_fingerprints[0],
                                      source_curve_digest(actual.projection),
                                      paths.model_spec_fingerprint,
                                      paths.curve_fingerprints, paths.grid.model_times)
