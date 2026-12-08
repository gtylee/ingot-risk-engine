"""Pinned GBP normal-swaption basket and independent target repricing."""

from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from datetime import date
from pathlib import Path
from shutil import copytree
from dataclasses import replace

import pytest

from ingot.adapters.model_inputs.minimal_setup_gbp import build_minimal_gbp_swaption_basket
from ingot.calibration.minimal_setup.lgm_fit import LgmCalibrationInput, fit_lgm_basket
from ingot.calibration.lgm import calibrate_lgm, price_swaption
from ingot.calibration.lgm.swaption import normal_vol_from_price, source_curve_digest
from ingot.calibration.lgm.types import LGMCalibrationSpec
from ingot.simulation.lgm import LGMParams


PINNED = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def test_pinned_gbp_basket_reprices_all_eleven_targets():
    basket = build_minimal_gbp_swaption_basket(PINNED)
    assert basket.observation_id == "SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM"
    assert basket.observation == .0015
    assert len(basket.targets) == 11
    assert len(basket.source_hashes) == 6
    assert [(x.expiry_tenor, x.swap_tenor) for x in basket.targets] == [
        ("1Y", "19Y"), ("2Y", "18Y"), ("4Y", "16Y"), ("6Y", "14Y"),
        ("8Y", "12Y"), ("10Y", "10Y"), ("12Y", "8Y"), ("14Y", "6Y"),
        ("16Y", "4Y"), ("18Y", "2Y"), ("19Y", "1Y")]
    assert all(x.swap_index == "GBP-CMS-30Y" for x in basket.targets[:-1])
    assert basket.targets[-1].swap_index == "GBP-CMS-1Y"
    assert basket.targets[0].expiry == date(2017, 2, 6)
    assert basket.targets[0].swap_end == date(2036, 2, 6)
    assert len(basket.targets[0].fixed_payments) == 38
    assert len(basket.targets[0].floating_payments) == 38
    assert len(basket.targets[-1].fixed_payments) == 2
    assert len(basket.targets[-1].floating_payments) == 4
    assert max(abs(x.price - x.independent_price) for x in basket.targets) < 1e-12
    assert all(i.convention.profile.currency == "GBP" and i.convention.floating_fixing_days == 0
               and i.convention.floating_day_count == "ACT/365F" for i in basket.instruments)
    assert all(i.quote.payer is False for i in basket.instruments)
    assert all(i.convention.floating_frequency == "6M" for i in basket.instruments[:-1])
    assert basket.instruments[-1].convention.floating_frequency == "3M"
    assert all(abs(i.target_price - t.price) < 1e-15 for i, t in zip(basket.instruments, basket.targets))
    assert basket.targets[0].price == pytest.approx(.008798965543339279, abs=1e-12)
    assert basket.targets[-1].price == pytest.approx(.0015920676027540266, abs=1e-12)


def test_gbp_zero_alpha_atm_parity_and_projection_binding():
    basket = build_minimal_gbp_swaption_basket(PINNED)
    asof = basket.instruments[0].asof
    zero = LGMParams((), (0.,), (), (.03,), model_reference_date=asof,
                     model_day_counter="ACT/365F")
    for inst in basket.instruments:
        assert abs(price_swaption(inst, asof, basket.discount_curve, zero,
                                  quadrature_order=32,
                                  projection_curve=basket.projection_curve)) < 1e-12
    with pytest.raises(ValueError, match="projection curve"):
        price_swaption(basket.instruments[0], asof, basket.discount_curve, zero,
                       quadrature_order=32)


def test_gbp_three_bucket_synthetic_alpha_recovery():
    basket = build_minimal_gbp_swaption_basket(PINNED)
    selected = basket.instruments[:3]
    asof = selected[0].asof
    expected = (.008, .009, .010)
    params = LGMParams(tuple(i.expiry_time for i in selected[:-1]), expected,
                       (), (.03,), model_reference_date=asof,
                       model_day_counter="ACT/365F")
    synthetic = []
    for inst in selected:
        price = price_swaption(inst, asof, basket.discount_curve, params,
                               quadrature_order=64, projection_curve=basket.projection_curve)
        vol = normal_vol_from_price(price, inst.forward, inst.forward,
                                     inst.quote_expiry_time, inst.annuity, inst.quote.payer)
        synthetic.append(replace(inst, quote=replace(inst.quote, normal_volatility=vol),
                                 target_price=price))
    spec = LGMCalibrationSpec(asof, .03, "ACT/365F", source_curve_digest(basket.discount_curve),
        max_alpha=.2, quadrature_order=32, bracket_steps=40,
        projection_curve_digest=source_curve_digest(basket.projection_curve))
    fit = calibrate_lgm(tuple(synthetic), spec, basket.discount_curve,
                        projection_curve=basket.projection_curve)
    assert fit.success
    assert max(abs(a-b) for a, b in zip(fit.alpha_values, expected)) < 1e-7
    assert max(abs(x) for x in fit.price_residuals) < 1e-8


def test_actual_gbp_eleven_target_ingot_fit():
    basket = build_minimal_gbp_swaption_basket(PINNED)
    inputs = LgmCalibrationInput(basket.instruments, basket.model_configuration,
        basket.discount_curve, basket.projection_curve, basket.source_hashes,
        basket.curve_binding)
    fit = fit_lgm_basket(inputs, max_alpha=.2,
                         quadrature_order=32, bracket_steps=40)
    assert fit.result.success and fit.result.status == "converged"
    assert len(fit.result.alpha_values) == 11
    assert max(abs(x) for x in fit.result.price_residuals) < 1e-8
    assert max(abs(x) for x in fit.repricing_residuals) < 1e-8
    assert max(fit.result.quadrature_errors) < 1e-9
    assert max(fit.result.tail_bounds) < 1e-12
    assert max(abs(x) for x in fit.result.implied_vol_residuals if x is not None) < 1e-6
    assert fit.result.alpha_values[0] == pytest.approx(.0019583090362175434, abs=1e-8)


@pytest.mark.parametrize("filename,old,new,expected", [
    ("simulation.xml", "<Strikes/>", "<Strikes>0.01</Strikes>",
     "eleven-point ATM calibration basket differs"),
    ("simulation.xml", '<LGM ccy="default">', '<LGM ccy="other">', "missing for GBP and default"),
    ("todaysmarket.xml", "SwaptionVolatility/GBP/GBP_SWPTN",
     "SwaptionVolatility/GBP/OTHER", "GBP calibration requires"),
    ("curveconfig.xml", "<VolatilityType>Normal</VolatilityType>",
     "<VolatilityType>Lognormal</VolatilityType>", "VolatilityType=Normal"),
    ("market_20160205_flat.txt", "SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM",
     "SWAPTION/RATE_NVOL/GBP/1Y/2Y/ATM", "missing or duplicate GBP normal-vol observation"),
])
def test_selected_gbp_source_mutations_fail_closed(tmp_path, filename, old, new, expected):
    source = tmp_path / "Input"
    copytree(PINNED, source)
    path = source / filename
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=expected):
        build_minimal_gbp_swaption_basket(source)
