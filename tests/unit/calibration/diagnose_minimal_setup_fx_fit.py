"""Reproduce the pinned six-target CrossCcyLGM FX fit without native ORE.

Run with PYTHONPATH=src /private/tmp/pythonore-venv/bin/python and two explicit
source directories. This deliberately recalibrates both INGOT rate models.
"""
from __future__ import annotations

from argparse import ArgumentParser
from datetime import date
from pathlib import Path

from ingot.adapters.model_inputs.minimal_setup_joint import calibrate_minimal_setup_joint


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--engine-input", type=Path, required=True)
    parser.add_argument("--gbp-pin-input", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate_minimal_setup_joint(args.engine_input, args.gbp_pin_input,
        through_date=date(2041, 1, 1), max_alpha=.2, max_sigma=.5)
    fit = result.fx_fit
    assert max(abs(x) for x in fit.price_residuals) < 1e-8
    assert max(abs(a - b) for a, b in zip(fit.date_forwards, fit.model_forwards)) < 1e-10
    for expiry, sigma, target, model_price, variance in zip(
            fit.expiries, fit.sigma_values, fit.market_prices,
            fit.model_prices, fit.model_variances):
        print(expiry.isoformat(), "sigma", sigma, "target", target,
              "model", model_price, "variance", variance)


if __name__ == "__main__":
    main()
