"""Reproduce the pinned six-target FX fit without native ORE execution.

Run with PYTHONPATH=src /private/tmp/pythonore-venv/bin/python and two explicit
source directories. This deliberately recalibrates both INGOT rate models.
"""
from __future__ import annotations

from argparse import ArgumentParser
from datetime import date
from pathlib import Path

from ingot.calibration.minimal_setup.lgm_fit import fit_minimal_setup_ingot_lgm
from ingot.adapters.model_inputs.minimal_setup_gbp import build_minimal_gbp_swaption_basket
from ingot.calibration.minimal_setup.gbp import (
                                                 fit_minimal_gbp_ingot_lgm)
from ingot.calibration.minimal_setup.fx_fit import fit_minimal_eurgbp_fx_sigma
from ingot.market.minimal_setup import build_minimal_setup_actual_eur_basket
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--engine-input", type=Path, required=True)
    parser.add_argument("--gbp-pin-input", type=Path, required=True)
    args = parser.parse_args()
    fx = build_minimal_setup_eurgbp_fx_vol(args.engine_input, args.gbp_pin_input)
    eur = build_minimal_setup_actual_eur_basket(args.engine_input,
                                                 through_date=date(2041, 1, 1))
    gbp = build_minimal_gbp_swaption_basket(args.gbp_pin_input)
    eur_fit = fit_minimal_setup_ingot_lgm(eur, args.engine_input,
        alpha_upper_bound=.2, quadrature_order=32, bracket_steps=40)
    gbp_fit = fit_minimal_gbp_ingot_lgm(gbp,
        max_alpha=.2, quadrature_order=32, bracket_steps=40)
    result = fit_minimal_eurgbp_fx_sigma(fx, eur, gbp, eur_fit, gbp_fit,
        simulation_input=args.engine_input, max_sigma=.5)
    assert max(abs(x) for x in result.price_residuals) < 1e-8
    assert max(abs(x) for x in result.domestic_discount_errors) < 1e-10
    assert max(abs(x) for x in result.converted_forward_errors) < 1e-10
    for target, sigma, model_price, variance in zip(
            fx.targets, result.sigma_values, result.model_prices,
            result.integrated_variances):
        print(target.tenor, "sigma", sigma, "target", target.target_eur_per_gbp,
              "model", model_price, "variance", variance)


if __name__ == "__main__":
    main()
