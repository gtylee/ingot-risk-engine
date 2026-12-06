"""Read-only source-convention fit and optional historical alpha comparison."""
from __future__ import annotations

from argparse import ArgumentParser
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--source-input", type=Path, required=True)
    parser.add_argument("--historical-calibration", type=Path)
    args = parser.parse_args()
    actual = build_minimal_setup_actual_eur_basket(args.source_input,
                                                     through_date=date(2041,1,1))
    model_configuration = resolve_minimal_setup_lgm_calibration(
        args.source_input,"EUR",actual.discount.source.day_counter)
    fit = fit_minimal_eur_ore_convention(actual,model_configuration,max_alpha=.2)
    print("maximum target price residual",max(abs(x) for x in fit.price_residuals))
    for time, alpha in zip((*fit.alpha_times,
                            (actual.basket.instruments[-1].quote.expiry-date(2016,2,5)).days/360.),
                           fit.alpha_values):
        print("expiry time",time,"alpha",alpha)
    if args.historical_calibration is not None:
        node = ET.parse(args.historical_calibration).getroot().find(
            "./InterestRateModels/LGM[@key='EUR']/Volatility")
        if node is None:
            raise ValueError("historical EUR volatility node missing")
        historical = tuple(float(x.strip()) for x in node.findtext("InitialValue").split(","))
        if len(historical) != len(fit.alpha_values):
            raise ValueError("historical alpha count differs")
        print("historical alpha max difference",max(abs(a-b)
            for a,b in zip(fit.alpha_values,historical)))
        print("historical alpha max difference excluding rounded first",
            max(abs(a-b) for a,b in zip(fit.alpha_values[1:],historical[1:])))


if __name__ == "__main__":
    main()
