"""Bounded original MinimalSetup swap, INGOT model and source credit XVA run."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.calibration.minimal_setup.lgm_fit import (
    LgmCalibrationFit, LgmCalibrationInput, fit_lgm_basket,
)
from ingot.adapters.model_inputs.minimal_setup_gbp import build_minimal_gbp_swaption_basket
from ingot.calibration.minimal_setup.fx_fit import (
    FxCalibrationInput, FxOptionMarketTarget, GaussianFxCalibrationFit,
    fit_gaussian_fx_calibration,
)
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.collateral import (CloseoutSchedule, CsaTerms, GapCashflowAccumulationFactors,
    MarginEventSchedule, PaidCashflowLedger, accumulate_gap_cashflows,
    collateralized_closeout_from_raw_marks)
from ingot.curve_views import ContinuousCurveView
from ingot.exposure import (CreditInputs, NettingAssignments, TradeMarkCube,
    aggregate_exposures, deflate_marks, numeraire_paths_from_date_path)
from ingot.exposure.kernels import DeflatedExposureProfiles
from ingot.exposure.closeout import CloseoutCreditAdjustment
from ingot.exposure.lifecycle_credit import BoundNettingCredit, integrate_bound_closeout_credit
from ingot.funding.kernel import FundingResult, calculate_funding
from ingot.adapters.model_inputs.minimal_setup_eur import (
    MinimalSetupActualCurveBasket,
    build_minimal_setup_actual_eur_basket,
)
from ingot.adapters.model_inputs.minimal_setup import (
    load_minimal_setup_simulation, resolve_minimal_setup_lgm_calibration,
)
from ingot.adapters.market_inputs.minimal_setup_credit import (MinimalSetupCreditFundingClosure,
    build_minimal_setup_credit_funding_closure)
from ingot.market.minimal_setup_fx_vol import MinimalFxVolClosure
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol
from ingot.portfolio_cube import PortfolioValuationCube
from ingot.adapters.product_inputs.minimal_setup_portfolio import (MinimalSetupPortfolioDiagnostic,
    value_original_minimal_setup_portfolio)
from ingot.adapters.minimal_setup_netting import validate_supported_inactive_csa
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.grid import SimulationGrid
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.simulation.lgm import LGMParams
from ingot.simulation.multicurrency import MultiCcyLgmParams
from ingot.simulation.random_streams import RandomStreamSpec
from .minimal_setup_swap import MinimalSetupSwapPathValues, price_minimal_setup_swap_paths


@dataclass(frozen=True, slots=True)
class MinimalSetupSwapXvaDiagnostic:
    contract: MinimalSetupPortfolioDiagnostic
    actual: MinimalSetupActualCurveBasket
    eur_fit: LgmCalibrationFit
    gbp_fit: LgmCalibrationFit
    fx_target: MinimalFxVolClosure
    fx_fit: GaussianFxCalibrationFit
    credit_market: MinimalSetupCreditFundingClosure
    observation_dates: tuple[date, ...]
    paths: DomesticGaussianPaths
    values: MinimalSetupSwapPathValues
    cube: PortfolioValuationCube
    exposures: DeflatedExposureProfiles
    credit_adjustment: CloseoutCreditAdjustment
    funding: FundingResult
    source_hashes: tuple[tuple[str, str], ...]
    scope: str = "actual_MinimalSetup_one_EUR_swap_INGOT_LGM_and_Gaussian_FX_fit"

    @property
    def computed_metrics(self) -> dict[str, float]:
        return {"ordinary_npv": self.contract.npv,
                "scenario_t0": float(self.values.marks_eur[0, 0]),
                "cva": self.credit_adjustment.cva,
                "dva_diagnostic_not_requested": self.credit_adjustment.dva,
                "fca_diagnostic_not_requested": self.funding.fca,
                "fba_diagnostic_not_requested": self.funding.fba,
                "fva_diagnostic_not_requested": self.funding.fva}


def _observations(
    native_input: Path | MinimalSetupRequest, asof: date,
) -> tuple[date, ...]:
    if isinstance(native_input, MinimalSetupRequest):
        native_input.validate_source_files()
        source = native_input.files["simulation.xml"]
    else:
        source = Path(native_input) / "simulation.xml"
    if source.is_symlink() or not source.is_file():
        raise ValueError("regular MinimalSetup simulation.xml required")
    raw = source.read_bytes()
    root = ET.fromstring(raw)
    if (root.findtext("./Parameters/Grid") or "").strip() != "81,6M" or (
            root.findtext("./Parameters/Calendar") or "").strip() != "EUR,GBP":
        raise ValueError("original 81-by-6M EUR/GBP observation grid required")
    qdate = ql.Date.from_date(asof)
    calendar = ql.JointCalendar(ql.TARGET(), ql.UnitedKingdom(), ql.JoinHolidays)
    dates = tuple(calendar.advance(qdate, ql.Period(6 * i, ql.Months),
                                   ql.Following, False).to_date() for i in range(1, 82))
    if len(set(dates)) != 81 or dates[0] <= asof:
        raise ValueError("source observation dates are not strictly increasing")
    return dates


def _extended_gbp_curve(basket, last: date) -> ContinuousCurveView:
    curve = basket.discount_curve
    if last <= curve.reference_date:
        raise ValueError("GBP extension date must be beyond the quoted pillar")
    horizon = (last - curve.reference_date).days / 365.0 + 1.0
    extended = replace(curve, horizon=horizon,
                       provenance=f"{curve.provenance}:declared-source-extrapolation:{last.isoformat()}")
    for instrument in basket.instruments:
        if any(abs(extended.discount_date(day) - df) > 1e-12
               for day, df in zip(instrument.curve_dates, instrument.curve_discounts)):
            raise ValueError("extended GBP curve changes a calibrated target date")
    return extended


def run_minimal_setup_swap_xva(
    native_input: Path, pythonore_input: Path, *, path_count: int, seed: int,
    run_id: str, eur_fit: LgmCalibrationFit | None = None,
    gbp_fit: LgmCalibrationFit | None = None,
) -> MinimalSetupSwapXvaDiagnostic:
    """Run reviewed source economics with INGOT rate and FX Gaussian fits.

    The original full ORE model, Sobol stream and report formats are not
    represented. FX sigma is fitted to six pinned option premiums under the
    domestic Gaussian kernel, without ORE CrossCcyLGM parity. CVA is requested by the source; DVA/FVA
    are separately labelled computed diagnostics.
    """
    native, pythonore = Path(native_input), Path(pythonore_input)
    if (not run_id or not run_id.strip() or path_count < 2 or seed < 0):
        raise ValueError("explicit run ID, at least two paths and nonnegative seed required")
    if (native / "ore.xml").is_symlink() or not (native / "ore.xml").is_file():
        raise ValueError("MinimalSetup ore.xml must be a regular provenance source")
    contract = value_original_minimal_setup_portfolio(native, pythonore)
    observations = _observations(native, contract.asof)
    native_csa = validate_supported_inactive_csa(native / "netting.xml")
    companion_csa = validate_supported_inactive_csa(pythonore / "netting.xml")
    if native_csa != companion_csa:
        raise ValueError("native and companion MinimalSetup CSA terms differ")
    dates = {contract.asof, *observations}
    for row in contract.rows:
        dates.add(row.payment_date)
        if row.fixing_date is not None:
            dates.add(row.fixing_date)
        dates.update(day for day in (row.accrual_start, row.accrual_end) if day >= contract.asof)
    grid_dates = tuple(sorted(dates))
    grid = SimulationGrid(grid_dates,
                          tuple((day - contract.asof).days / 365.0 for day in grid_dates),
                          "ACT/365F")
    actual = build_minimal_setup_actual_eur_basket(native, through_date=date(2060, 12, 31))
    eur_configuration = resolve_minimal_setup_lgm_calibration(
        native, "EUR", actual.discount.day_counter)
    eur_inputs = LgmCalibrationInput(actual.basket.instruments, eur_configuration,
        actual.discount, actual.projection, actual.basket.source_hashes,
        "selected EUR discount and forwarding roles from the source market snapshot")
    eur_fit = eur_fit or fit_lgm_basket(eur_inputs, max_alpha=.1,
                                        quadrature_order=32, bracket_steps=32)
    if (eur_fit.result.source_curve_digest != source_curve_digest(actual.discount)
            or eur_fit.result.projection_curve_digest != source_curve_digest(actual.projection)
            or eur_fit.result.model_reference_date != contract.asof
            or eur_fit.result.model_day_counter != grid.model_clock
            or max(abs(x) for x in eur_fit.repricing_residuals) > 1e-8):
        raise ValueError("EUR fit does not match the selected source basket and scenario clock")
    eur_params = eur_fit.parameters
    gbp_basket = build_minimal_gbp_swaption_basket(pythonore)
    gbp_inputs = LgmCalibrationInput(gbp_basket.instruments,
        gbp_basket.model_configuration, gbp_basket.discount_curve,
        gbp_basket.projection_curve, gbp_basket.source_hashes,
        "selected GBP discount and forwarding roles from the source market snapshot")
    gbp_fit = gbp_fit or fit_lgm_basket(gbp_inputs, max_alpha=.2,
                                        quadrature_order=32, bracket_steps=40)
    if (max(abs(x) for x in gbp_fit.repricing_residuals) > 1e-8
            or gbp_fit.result.source_curve_digest != source_curve_digest(gbp_basket.discount_curve)
            or gbp_fit.result.projection_curve_digest != source_curve_digest(gbp_basket.projection_curve)
            or gbp_fit.result.model_reference_date != contract.asof
            or gbp_fit.result.model_day_counter != grid.model_clock):
        raise ValueError("GBP fit does not match the source target basket")
    # The fitted GBP quote range ends at 20Y; the source direct zero curve has
    # log-linear flat-forward extrapolation over the original 40.5Y grid.
    gbp_curve = _extended_gbp_curve(gbp_basket, grid_dates[-1])
    gbp_original = gbp_fit.parameters
    gbp_params = replace(gbp_original, provenance=(
        "minimalsetup-gbp-calibrated-extended:" + gbp_fit.result.calibration_digest
        + ":" + gbp_curve.provenance))
    fx_target = build_minimal_setup_eurgbp_fx_vol(native, pythonore)
    if fx_target.source_quote_vol < 0 or fx_target.asof != contract.asof:
        raise ValueError("MinimalSetup FX ATM quote source differs from portfolio")
    model_input = load_minimal_setup_simulation(native)
    fx_market = tuple(FxOptionMarketTarget(
        target.expiry, target.gbpeur_spot, target.strike_atmf,
        target.target_eur_per_gbp, target.tenor, target.date_forward,
        target.strike_atmf >= target.helper_forward,
    ) for target in fx_target.targets)
    fx_inputs = FxCalibrationInput(
        fx_target.asof, grid.model_clock, fx_market,
        model_input.cross_asset.correlation, fx_target.source_hashes,
        (("domestic", source_curve_digest(actual.discount)),
         ("foreign", source_curve_digest(gbp_basket.discount_curve))),
    )
    fx_fit = fit_gaussian_fx_calibration(fx_inputs, eur_params, gbp_original,
        actual.discount, gbp_basket.discount_curve, max_sigma=.5)
    if (fx_fit.curve_digests != fx_inputs.curve_digests
            or max(abs(x) for x in fx_fit.price_residuals) > 1e-8):
        raise ValueError("FX sigma fit differs from the selected rate models or option targets")
    model = MultiCcyLgmParams(
        {"EUR": eur_params, "GBP": gbp_params},
        {"GBP/EUR": (fx_fit.sigma_times, fx_fit.sigma_values)},
        fx_fit.correlation)
    stream = RandomStreamSpec(seed, len(grid_dates) - 1, DOMESTIC_FACTOR_ORDER,
                              tuple(range(path_count)))
    paths = simulate_domestic(model, {"EUR": actual.discount, "GBP": gbp_curve},
                              1.0 / contract.gbp_per_eur, grid, stream,
                              "EUR", "GBP", run_id=run_id)
    values = price_minimal_setup_swap_paths(contract, actual, paths, eur_params)
    ids = paths.identity.path_ids
    marks = TradeMarkCube((contract.trade_id,), grid_dates,
                          (tuple(tuple(float(x) for x in row) for row in values.marks_eur.T),),
                          "EUR", "ACT/365F", ids, paths.identity)
    assignments = NettingAssignments((contract.trade_id,), ("CPTY_A",))
    payments = tuple(sorted(zip(contract.rows, values.paid_coupons),
                            key=lambda pair: (pair[0].payment_date, pair[0].leg_no, pair[0].cashflow_no)))
    ledger = PaidCashflowLedger(run_id + ":paid", "CPTY_A",
        tuple(f"{row.trade_id}:{row.leg_no}:{row.cashflow_no}" for row, _ in payments),
        tuple(row.payment_date for row, _ in payments),
        tuple(amount for _, (_, _, amount) in payments), "EUR", ids, paths.identity)
    cube = PortfolioValuationCube(marks, assignments, (contract.npv,), paid_ledgers=(ledger,))
    nums = numeraire_paths_from_date_path(grid_dates, np.exp(paths.log_domestic_account),
                                          clock_id="ACT/365F", identity=paths.identity)
    exposures = aggregate_exposures(deflate_marks(marks, nums), assignments)["CPTY_A"]
    credit_market = build_minimal_setup_credit_funding_closure(pythonore)
    if credit_market.asof != contract.asof or credit_market.funding_lend is not credit_market.funding_borrow:
        raise ValueError("source credit and funding market roles differ")
    source_credit = dict(credit_market.source_hashes)
    source_rates = dict(contract.eur_source_hashes)
    if any(source_credit.get(name) != source_rates.get(name) for name in (
            "curveconfig.xml", "conventions.xml", "todaysmarket.xml",
            "market_20160205_flat.txt")):
        raise ValueError("credit and swap rates do not share the exact raw market sources")
    def survive(curve, day: date) -> float:
        return float(curve.survivalProbability(ql.Date.from_date(day)))
    credit = CreditInputs((contract.asof, *observations),
        tuple(survive(credit_market.cpty_a, d) for d in (contract.asof, *observations)),
        tuple(survive(credit_market.bank, d) for d in (contract.asof, *observations)),
        credit_market.cpty_recovery, credit_market.bank_recovery, "ACT/365F",
        "source-MinimalSetup:" + sha256(repr(credit_market.source_hashes).encode()).hexdigest())
    bound = BoundNettingCredit("CPTY_A", "EUR", paths.identity, "CPTY_A", "BANK", credit)
    schedule = CloseoutSchedule(observations, observations)
    factors = tuple(tuple(tuple(1.0 for _ in ids) for _ in ledger.payment_ids)
                    for _ in observations)
    accumulation = GapCashflowAccumulationFactors(ledger.ledger_id, "zero-MPOR-identity",
        ledger.payment_ids, observations, observations, factors, "EUR", ids, paths.identity)
    gap = accumulate_gap_cashflows(ledger, schedule, accumulation)
    raw_closeout = collateralized_closeout_from_raw_marks(
        marks, assignments, "CPTY_A", MarginEventSchedule(grid_dates, ()),
        schedule, gap, CsaTerms(currency="EUR"), expected_identity=paths.identity)
    adjustment = integrate_bound_closeout_credit(raw_closeout, nums, bound)
    observation_indices = tuple(grid_dates.index(day) for day in (contract.asof, *observations))
    signed = tuple(tuple(float(values.marks_eur[i, p]) for i in observation_indices)
                   for p in range(path_count))
    numeraires = tuple(tuple(float(np.exp(paths.log_domestic_account[i, p]))
                             for i in observation_indices) for p in range(path_count))
    funding = calculate_funding(identity=paths.identity, marks_identity=paths.identity,
        numeraire_identity=paths.identity, dates=(contract.asof, *observations), path_ids=ids,
        signed_marks=signed, numeraires=numeraires, ois_curve=actual.discount,
        borrow_curve=actual.discount, lend_curve=actual.discount,
        counterparty_survival=credit.counterparty_survival,
        own_survival=credit.own_survival)
    hashes = tuple(sorted(("native-" + k, v) for k, v in contract.eur_source_hashes)) + tuple(
        sorted(("pythonore-" + k, v) for k, v in contract.gbp_fx_source_hashes)) + (
        ("simulation.xml", sha256((native / "simulation.xml").read_bytes()).hexdigest()),
        ("netting.xml", sha256((native / "netting.xml").read_bytes()).hexdigest()))
    return MinimalSetupSwapXvaDiagnostic(contract, actual, eur_fit, gbp_fit,
        fx_target, fx_fit, credit_market, observations, paths, values, cube, exposures,
        adjustment, funding, hashes)


def main(argv: list[str] | None = None) -> int:
    """Print computed bounded metrics; never write ORE analytics reports."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="MinimalSetup single-swap INGOT path/XVA diagnostic")
    parser.add_argument("native_input", type=Path)
    parser.add_argument("pythonore_input", type=Path)
    parser.add_argument("--paths", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    result = run_minimal_setup_swap_xva(args.native_input, args.pythonore_input,
        path_count=args.paths, seed=args.seed, run_id=args.run_id)
    print(json.dumps({
        "scope": result.scope,
        "metrics_eur": result.computed_metrics,
        "observation_dates": len(result.observation_dates),
        "event_grid_dates": len(result.paths.grid.calendar_dates),
        "path_count": len(result.paths.identity.path_ids),
        "source_sha256": dict(result.source_hashes),
        "eur_max_target_residual": max(abs(x) for x in result.eur_fit.repricing_residuals),
        "gbp_max_target_residual": max(abs(x) for x in result.gbp_fit.repricing_residuals),
        "fx_max_target_residual": max(abs(x) for x in result.fx_fit.price_residuals),
        "fx_sigma_policy": "six source ATM Black premiums fitted to INGOT domestic Gaussian variance",
        "native_comparison": "ordinary NPV only; ORE ACT/360 proRata calibration, CrossCcyLGM FX fit and Sobol Brownian bridge differ",
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
