"""The source adapter resolves MinimalSetup; the fit accepts typed inputs only."""
from datetime import date
from math import exp
from pathlib import Path
from shutil import copy2
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.model_inputs.minimal_setup_lgm import resolve_minimal_setup_eur_lgm_input
from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.calibration.minimal_setup.lgm_fit import LgmCalibrationInput, fit_lgm_basket
from ingot.curve_views import ContinuousCurveView


SOURCE = Path("/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input")
ASOF = date(2016, 2, 5)


def curve(rate: float, label: str) -> ContinuousCurveView:
    return ContinuousCurveView(ASOF, "ACT/365F", "FlatForward", 30., label,
        lambda day: (day-ASOF).days/365., lambda time: exp(-rate*time),
        ((0.,1.), (30.,exp(-30*rate))))


@pytest.fixture(scope="module")
def resolved():
    required = ("ore.xml", "simulation.xml", "todaysmarket.xml", "curveconfig.xml",
                "conventions.xml", "market_20160205_flat.txt")
    if not all((SOURCE/name).is_file() for name in required):
        pytest.skip("pinned original MinimalSetup inputs unavailable")
    discount, projection = curve(.02, "resolved-discount"), curve(.021, "resolved-projection")
    return resolve_minimal_setup_eur_lgm_input(SOURCE, discount, projection)


@pytest.fixture(scope="module")
def fit(resolved):
    inputs, _ = resolved
    return fit_lgm_basket(inputs, max_alpha=.1, quadrature_order=32, bracket_steps=40)


def test_actual_eur_market_basket_fits_and_reprices(fit, resolved):
    inputs, basket = resolved
    assert fit.result.success and fit.result.status == "converged"
    assert len(fit.result.alpha_values) == len(inputs.instruments) == 11
    assert fit.configured_alpha_times == (1., 2., 3., 4., 5., 7., 10.)
    assert fit.initial_alpha_values == (.01,) * 8
    assert fit.float_spread_mapping == "proRata"
    assert fit.source_hashes == basket.source_hashes
    assert "not source-verified" in fit.curve_binding
    assert max(abs(x) for x in fit.result.price_residuals) < 1e-8
    assert max(abs(x) for x in fit.repricing_residuals) < 1e-8
    assert max(fit.result.quadrature_errors) < 1e-9
    assert max(fit.result.tail_bounds) < 1e-12


def test_invalid_solver_bound_and_mismatched_curve_provenance_fail_closed(resolved):
    inputs, _ = resolved
    with pytest.raises(ValueError, match="solver bound"):
        fit_lgm_basket(inputs, max_alpha=0.)
    wrong = curve(.02, "different-discount-source")
    with pytest.raises(ValueError, match="curve provenance"):
        LgmCalibrationInput(inputs.instruments, inputs.model_configuration,
                            wrong, inputs.projection_curve, inputs.source_hashes)


def test_resolved_source_rejects_constant_reversion_with_nonempty_grid(tmp_path):
    if not (SOURCE/"simulation.xml").is_file():
        pytest.skip("pinned original MinimalSetup inputs unavailable")
    for name in ("ore.xml", "simulation.xml", "todaysmarket.xml", "curveconfig.xml",
                 "conventions.xml", "market_20160205_flat.txt"):
        copy2(SOURCE/name, tmp_path/name)
    simulation = tmp_path/"simulation.xml"
    tree = ET.parse(simulation)
    node = tree.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='EUR']/Reversion/TimeGrid")
    assert node is not None and not (node.text or "").strip()
    node.text = "1.0"
    tree.write(simulation, encoding="unicode")
    with pytest.raises(ValueError, match="reviewed ORE pin|TimeGrid|source hash"):
        resolve_minimal_setup_lgm_calibration(tmp_path, "EUR", "ACT/365F")
