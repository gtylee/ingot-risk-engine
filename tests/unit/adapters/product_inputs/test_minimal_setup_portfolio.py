"""Original MinimalSetup diagnostic and adversarial QuantLib coupon dates."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from datetime import date
from pathlib import Path
from shutil import copy2
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.product_inputs.minimal_setup_portfolio import (
    _ibor_projection_dates, value_original_minimal_setup_portfolio)
from ingot.adapters.minimal_setup_market import (
    build_minimal_setup_eur_closure, build_minimal_setup_gbp_fx_closure,
)
from ingot.errors import UnsupportedInputError


NATIVE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PYTHONORE = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def test_original_portfolio_has_source_bound_deterministic_ledger():
    first = value_original_minimal_setup_portfolio(NATIVE, PYTHONORE)
    second = value_original_minimal_setup_portfolio(NATIVE, PYTHONORE)
    assert first == second
    assert first.trade_id == "Swap_20y"
    assert first.asof == date(2016, 2, 5)
    assert first.currency == "EUR"
    assert first.coupon_projection == "at_par"
    assert first.gbp_per_eur == pytest.approx(.811938)
    assert first.pricing_engine_sha256 == "f9b9a6e13cd853c38dc2badf83af764134eee8ed8c791ca4daa3c5e77c5a64ba"
    assert len(first.rows) == 60
    assert sum(row.leg_no == 0 for row in first.rows) == 20
    assert sum(row.leg_no == 1 for row in first.rows) == 40
    assert first.npv == pytest.approx(1335.21417664428, abs=1e-8)
    assert all(row.signed_amount > 0 for row in first.rows[:20])
    assert all(row.signed_amount < 0 for row in first.rows[20:])
    assert dict(first.eur_source_hashes)["market_20160205_flat.txt"] == dict(
        first.gbp_fx_source_hashes)["market_20160205_flat.txt"]
    indexed = value_original_minimal_setup_portfolio(NATIVE, PYTHONORE,
                                                       coupon_projection="indexed")
    assert indexed.npv == pytest.approx(1305.1733869134623, abs=1e-8)
    assert indexed.npv != first.npv


def test_supplied_market_closures_must_match_raw_market_files(tmp_path):
    for name in ("curveconfig.xml", "conventions.xml", "todaysmarket.xml",
                 "market_20160205_flat.txt"):
        copy2(NATIVE / name, tmp_path / name)
    changed = tmp_path / "curveconfig.xml"
    changed.write_bytes(changed.read_bytes() + b"\n<!-- changed -->\n")

    with pytest.raises(UnsupportedInputError, match="EUR closure does not match"):
        value_original_minimal_setup_portfolio(
            tmp_path, PYTHONORE,
            eur_closure=build_minimal_setup_eur_closure(NATIVE),
            gbp_fx_closure=build_minimal_setup_gbp_fx_closure(PYTHONORE))


def test_coupon_pricer_rolls_distinct_coupon_and_index_lags_over_holiday():
    asof = ql.Date(16, ql.April, 2025)
    start = ql.Date(22, ql.April, 2025)
    end = ql.Date(20, ql.October, 2025)
    curve = ql.DiscountCurve(
        [asof, ql.Date(22, ql.July, 2025), ql.Date(22, ql.April, 2026)],
        [1.0, .993, .96], ql.Actual360(), ql.TARGET(), ql.LogLinear())
    curve.enableExtrapolation()
    index = ql.Euribor6M(ql.YieldTermStructureHandle(curve))
    settings = ql.Settings.instance()
    old_date, old_mode = settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = asof
        observed = {}
        for mode in ("at_par", "indexed"):
            (ql.IborCoupon.createAtParCoupons() if mode == "at_par"
             else ql.IborCoupon.createIndexedCoupons())
            coupon = ql.IborCoupon(end, 1_000_000, start, end, 1, index,
                                   1.0, 0.0, dayCounter=ql.Actual360())
            ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
            value, projection_end, maturity = _ibor_projection_dates(
                index, coupon.fixingDate(), end, 1, mode)
            forecast = ((curve.discount(value) / curve.discount(projection_end) - 1.0)
                        / ql.Actual360().yearFraction(value, projection_end))
            assert coupon.fixingDate() == ql.Date(17, ql.April, 2025)
            assert value == ql.Date(23, ql.April, 2025)
            assert maturity == ql.Date(23, ql.October, 2025)
            assert coupon.indexFixing() == pytest.approx(forecast, abs=1e-14)
            observed[mode] = (projection_end, coupon.amount())
        assert observed["at_par"][0] == ql.Date(21, ql.October, 2025)
        assert observed["indexed"][0] == ql.Date(23, ql.October, 2025)
        assert abs(observed["at_par"][1] - observed["indexed"][1]) > 1.0
    finally:
        settings.evaluationDate = old_date
        if old_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def test_unsupported_projection_rejected():
    with pytest.raises(ValueError, match="coupon_projection"):
        value_original_minimal_setup_portfolio(NATIVE, PYTHONORE,
                                                coupon_projection="guess")


def test_different_native_and_companion_portfolio_terms_reject(tmp_path):
    for name in ("ore.xml", "todaysmarket.xml", "curveconfig.xml",
                 "conventions.xml", "market_20160205_flat.txt", "portfolio_swap.xml",
                 "pricingengine.xml"):
        copy2(NATIVE / name, tmp_path / name)
    path = tmp_path / "portfolio_swap.xml"
    path.write_text(path.read_text().replace("0.021", "0.022"))
    with pytest.raises(UnsupportedInputError, match="portfolio terms differ"):
        value_original_minimal_setup_portfolio(tmp_path, PYTHONORE)


def test_xml_formatting_changes_preserve_portfolio_valuation(tmp_path):
    sources=("ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
             "market_20160205_flat.txt", "portfolio_swap.xml", "pricingengine.xml")
    roots=[]
    for label, source in (("native",NATIVE), ("companion",PYTHONORE)):
        root=tmp_path/label
        root.mkdir()
        for name in sources:
            copy2(source/name,root/name)
        for name in ("ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
                     "portfolio_swap.xml", "pricingengine.xml"):
            tree=ET.parse(root/name)
            ET.indent(tree,space="  ")
            (root/name).write_bytes(ET.tostring(
                tree.getroot(),encoding="utf-8",xml_declaration=True))
        market=root/"market_20160205_flat.txt"
        market.write_bytes(market.read_bytes()+b"\n# formatting-only provenance change\n")
        roots.append(root)
    baseline=value_original_minimal_setup_portfolio(NATIVE,PYTHONORE)
    reformatted=value_original_minimal_setup_portfolio(*roots)
    assert reformatted.npv==pytest.approx(baseline.npv,abs=1e-12)
    assert reformatted.portfolio_sha256 != baseline.portfolio_sha256
    assert reformatted.pricing_engine_sha256 != baseline.pricing_engine_sha256


@pytest.mark.parametrize("field, before, after", [
    ("portfolioFile", "portfolio_swap.xml", "other.xml"),
    ("pricingEnginesFile", "pricingengine.xml", "other.xml"),
])
def test_changed_selected_source_file_rejected(tmp_path, field, before, after):
    for name in ("ore.xml", "todaysmarket.xml", "curveconfig.xml",
                 "conventions.xml", "market_20160205_flat.txt", "portfolio_swap.xml",
                 "pricingengine.xml"):
        copy2(NATIVE / name, tmp_path / name)
    setup = tmp_path / "ore.xml"
    setup.write_text(setup.read_text().replace(
        f'<Parameter name="{field}">{before}</Parameter>',
        f'<Parameter name="{field}">{after}</Parameter>'))
    with pytest.raises(UnsupportedInputError, match="regular source file"):
        value_original_minimal_setup_portfolio(tmp_path, PYTHONORE)


def test_changed_discounting_swap_engine_rejected(tmp_path):
    for name in ("ore.xml", "todaysmarket.xml", "curveconfig.xml",
                 "conventions.xml", "market_20160205_flat.txt", "portfolio_swap.xml",
                 "pricingengine.xml"):
        copy2(NATIVE / name, tmp_path / name)
    engine = tmp_path / "pricingengine.xml"
    engine.write_text(engine.read_text().replace(
        "<Engine>DiscountingSwapEngine</Engine>", "<Engine>OtherEngine</Engine>"))
    with pytest.raises(UnsupportedInputError, match="requires DiscountedCashflows/DiscountingSwapEngine"):
        value_original_minimal_setup_portfolio(tmp_path, PYTHONORE)
