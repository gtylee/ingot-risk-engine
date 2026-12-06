from datetime import date
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from ingot.calibration import (SwaptionConvention, SwaptionModelProfile,
                               SwaptionQuoteSpec, source_curve_digest)
from ingot.adapters.lgm_calibration_input import to_lgm_params
from ingot.curve_views import ModelClockCurveView
from dataclasses import replace
from ingot.funding.kernel import calculate_funding
from ingot.adapters.market_inputs.raw_funding import FundingCurveRole, build_raw_funding_views
from ingot.adapters.scenario_inputs.raw_xva import price_raw_named_index_xva


INPUT = Path(__file__).resolve().parents[3] / "tests/fixtures/scenario_eur_swap/Input"
QUOTES = (("MM/RATE/EUR/2D/6M", "deposit", "6M"),
          ("FRA/RATE/EUR/6M/12M", "fra", "6x12"),
          ("IR_SWAP/RATE/EUR/2D/6M/2Y", "swap", "2Y"),
          ("IR_SWAP/RATE/EUR/2D/6M/7Y", "swap", "7Y"))
FUNDING_ROLES = tuple(FundingCurveRole(
    name=name, currency="EUR", quote_family=name,
    convention_id="EUR-ZERO-CONVENTIONS-TENOR-BASED", curve_day_counter="A360")
    for name in ("OIS", "BORROW", "LEND"))


def _run(**overrides):
    arguments = dict(
        ore_xml=INPUT / "ore.xml",
        projection_quote_file=INPUT / "ibor_projection_20260105.txt",
        projection_quote_specs=QUOTES, projection_curve_id="EUR6M-PROJECTION",
        swaption_quote_file=INPUT / "swaption_quotes_20260105.txt",
        swaption_quote_specs=(SwaptionQuoteSpec("1Y", "5Y"),),
        convention=SwaptionConvention(
            profile=SwaptionModelProfile("EUR", "TARGET", "EUR-CMS-1Y", "EUR-EURIBOR-6M"),
            model_day_count="ACT/365F", smile_policy="flat_normal"),
        kappa=.03, credit_curveconfig_file=INPUT / "credit_curveconfig.xml",
        credit_conventions_file=INPUT / "credit_conventions.xml",
        credit_market_file=INPUT / "credit_market_20260105.txt",
        counterparty_curve_id="CPTY_A-CDS", own_curve_id="BANK-CDS", own_obligor="BANK",
        funding_quote_file=INPUT / "funding_zero_20260105.txt",
        observation_dates=(date(2028, 1, 7),),
        default_dates=(date(2027, 1, 6),), closeout_dates=(date(2027, 1, 7),),
        path_count=3000, seed=53, run_id="raw-named-xva",
    )
    arguments.update(overrides)
    return price_raw_named_index_xva(**arguments)


@pytest.fixture(scope="module")
def run():
    return _run()


def test_raw_credit_projection_calibration_and_identity(run):
    scenario = run.xva.scenario
    assert run.calibration_scope == "DUAL-CURVE DETERMINISTIC BASIS"
    discount = scenario.curves["EUR"]
    projection = scenario.curves["EUR-EURIBOR-6M"]
    assert scenario.values.rate_projection_convention == "named-index-forward"
    assert scenario.calibration_result.source_curve_digest == source_curve_digest(discount)
    assert scenario.calibration_result.projection_curve_digest == source_curve_digest(projection)
    assert max(map(abs, scenario.calibration_result.price_residuals)) < 1e-8
    changed = ModelClockCurveView(replace(projection.source, provenance="substituted"),
                                  projection.dated_knots)
    with pytest.raises(ValueError, match="projection curve digest"):
        to_lgm_params(scenario.calibration_result, simulation_curve=discount,
                      simulation_grid=scenario.paths.grid,
                      simulation_projection_curve=changed)
    assert run.counterparty_credit.discount_source_digest == source_curve_digest(discount)
    assert run.own_credit.discount_source_digest == source_curve_digest(discount)
    assert run.counterparty_credit.day_count == "Actual/365 (Fixed)"
    assert max(map(abs, run.counterparty_credit.quote_residuals)) < 1e-10
    assert max(map(abs, run.own_credit.instrument_residuals)) < 1e-10
    assert max(abs(row["residual"]) for row in run.projection_diagnostics["diagnostics"]) < 1e-10
    assert run.xva.marks.identity == run.xva.numeraires.identity == run.funding.identity
    assert run.xva.credit_adjustment.identity == scenario.paths.identity
    assert scenario.values.values[-1].max() == 0


def test_funding_credit_isolation_and_payment_gap(run):
    assert run.funding.fca > 0 and run.funding.fba < 0
    assert run.funding.fva == pytest.approx(run.funding.fca + run.funding.fba)
    assert set(run.computed_metrics) == {"npv", "cva", "dva", "fca", "fba", "fva"}
    assert run.xva.credit_adjustment.cva == run.computed_metrics["cva"]


def test_fva_uses_selected_pricing_discount_source_and_independent_increments():
    run = _run(path_count=64)
    scenario = run.xva.scenario
    dates = scenario.paths.grid.calendar_dates
    ois = scenario.curves["EUR"]
    views, digests = build_raw_funding_views(
        asof=date(2026, 1, 5), quote_file=INPUT / "funding_zero_20260105.txt",
        conventions_file=INPUT / "conventions.xml", dates=dates, roles=FUNDING_ROLES)
    assert run.funding.curve_roles[0].source_identity == ois.source_identity
    assert run.funding.curve_roles[0].source_identity != views["OIS"].source_identity
    assert run.funding_source_digests["OIS"] == source_curve_digest(ois)
    assert run.funding_source_digests["BORROW"] == digests["BORROW"]
    assert run.funding_source_digests["LEND"] == digests["LEND"]

    marks = np.asarray(run.xva.marks.marks[0])
    numeraires = np.asarray(run.xva.numeraires.values)
    positive = np.maximum(marks / numeraires, 0).mean(axis=0)
    negative = np.maximum(-marks / numeraires, 0).mean(axis=0)
    survival = np.asarray(run.counterparty_credit.survival(dates, obligor="CPTY_A"))
    survival *= np.asarray(run.own_credit.survival(dates, obligor="BANK"))
    def factors(view):
        return np.asarray([view.discount_date(day) for day in dates])
    base, borrow, lend = map(factors, (ois, views["BORROW"], views["LEND"]))
    base_step = base[:-1] / base[1:]
    fca = np.sum(survival[:-1] * positive[1:] * (borrow[:-1] / borrow[1:] - base_step))
    fba = np.sum(survival[:-1] * negative[1:] * (lend[:-1] / lend[1:] - base_step))
    assert run.funding.fca == pytest.approx(fca, abs=1e-10)
    assert run.funding.fba == pytest.approx(fba, abs=1e-10)
    assert run.funding.fva == pytest.approx(224.98482098665758, abs=1e-8)
    assert run.xva.credit_adjustment.cva == pytest.approx(307.9132873534216, abs=1e-8)
    assert run.xva.credit_adjustment.dva == pytest.approx(22.935407921755914, abs=1e-8)


def test_raw_ois_quote_cannot_override_selected_discount(tmp_path):
    copied = tmp_path / "Input"
    copytree(INPUT, copied)
    altered = copied / "funding_zero_20260105.txt"
    original = INPUT / altered.name
    altered.write_text(original.read_text().replace("/OIS/A360/1Y 0.019", "/OIS/A360/1Y 0.049"))
    baseline = _run(path_count=64)
    changed = _run(path_count=64, ore_xml=copied / "ore.xml",
                   projection_quote_file=copied / "ibor_projection_20260105.txt",
                   swaption_quote_file=copied / "swaption_quotes_20260105.txt",
                   credit_curveconfig_file=copied / "credit_curveconfig.xml",
                   credit_conventions_file=copied / "credit_conventions.xml",
                   credit_market_file=copied / "credit_market_20260105.txt",
                   funding_quote_file=altered)
    assert changed.funding_source_digests["OIS"] == baseline.funding_source_digests["OIS"]
    assert changed.funding.curve_roles[0] == baseline.funding.curve_roles[0]
    assert changed.computed_metrics == baseline.computed_metrics


def test_payment_gap_and_zero_funding_spread(run):
    close = run.xva.raw_closeout.closeout_dates[0]
    close_row = run.xva.scenario.paths.grid.calendar_dates.index(close)
    np.testing.assert_allclose(
        run.xva.deflated_closeout.values[0],
        np.asarray(run.xva.raw_closeout.raw_exposure[0]) /
        run.xva.scenario.paths.numeraires["EUR"][close_row], rtol=0, atol=1e-12)
    payment = date(2027, 1, 7)
    assert any(payment_id in included for included in run.xva.gap_cashflows.included_payment_ids
               for payment_id, day in zip(run.xva.paid_ledger.payment_ids,
                                          run.xva.paid_ledger.payment_dates) if day == payment)
    dates = run.xva.scenario.paths.grid.calendar_dates
    cp = run.counterparty_credit.survival(dates, obligor="CPTY_A")
    own = run.own_credit.survival(dates, obligor="BANK")
    views, _ = build_raw_funding_views(
        asof=date(2026, 1, 5), quote_file=INPUT / "funding_zero_20260105.txt",
        conventions_file=INPUT / "conventions.xml", dates=dates, roles=FUNDING_ROLES)
    zero = calculate_funding(identity=run.funding.identity,
        marks_identity=run.xva.marks.identity, numeraire_identity=run.xva.numeraires.identity,
        dates=dates, path_ids=run.funding.identity.path_ids,
        signed_marks=run.xva.marks.marks[0], numeraires=run.xva.numeraires.values,
        ois_curve=views["OIS"], borrow_curve=views["OIS"], lend_curve=views["OIS"],
        counterparty_survival=cp, own_survival=own)
    assert zero.fca == zero.fba == zero.fva == 0
    assert run.xva.credit_adjustment.cva == run.computed_metrics["cva"]


def test_cumdividend_gain_family_bound(run):
    scenario = run.xva.scenario
    values = scenario.values
    num = scenario.paths.numeraires["EUR"]
    gains = values.values / num + np.cumsum(values.paid_cashflows / num, axis=0)
    for row in gains:
        se = row.std(ddof=1) / np.sqrt(len(row))
        assert abs(row.mean() - values.values[0, 0]) <= 5 * se + 1e-8


def test_wrong_obligor_or_credit_curve_rejected(tmp_path):
    with pytest.raises(ValueError, match="counterparty curve"):
        _run(counterparty_curve_id="BANK-CDS", path_count=2)
    copied = tmp_path / "Input"
    copytree(INPUT, copied)
    portfolio = copied / "portfolio_swap.xml"
    original_portfolio = portfolio.read_text()
    portfolio.write_text(original_portfolio.replace(
        "<CounterParty>CPTY_A</CounterParty>",
        "<CounterParty>OTHER_LEGAL_ENTITY</CounterParty>"))
    copied_inputs = dict(
        ore_xml=copied / "ore.xml", projection_quote_file=copied / "ibor_projection_20260105.txt",
        swaption_quote_file=copied / "swaption_quotes_20260105.txt",
        credit_curveconfig_file=copied / "credit_curveconfig.xml",
        credit_conventions_file=copied / "credit_conventions.xml",
        credit_market_file=copied / "credit_market_20260105.txt",
        funding_quote_file=copied / "funding_zero_20260105.txt", path_count=2)
    with pytest.raises(ValueError, match="legal counterparty"):
        _run(**copied_inputs)
    portfolio.write_text(original_portfolio)
    config = (copied / "credit_curveconfig.xml").read_text().replace(
        "Yield/EUR/EUR6M", "Yield/EUR/OTHER")
    wrong = copied / "credit_curveconfig.xml"
    wrong.write_text(config)
    with pytest.raises(ValueError, match="configured discount curve"):
        _run(**copied_inputs)
    config = (INPUT / "credit_curveconfig.xml").read_text().replace(
        "<Currency>EUR</Currency>", "<Currency>USD</Currency>", 1)
    wrong.write_text(config)
    with pytest.raises(ValueError, match="recovery quote|currency"):
        _run(**copied_inputs)
