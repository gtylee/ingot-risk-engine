from datetime import date
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ingot.adapters.ore_credit_input import parse_spread_cds_inputs
from ingot.collateral import CloseoutSchedule, CsaTerms
from ingot.exposure.kernels import CreditInputs
from ingot.exposure.lifecycle_credit import BoundNettingCredit
from ingot.adapters.scenario_inputs.raw_fx_mpor import (bootstrap_raw_fx_usd_credit,
                                                 bound_raw_fx_credit,
                                                 value_fx_mpor_credit)
from ingot.adapters.scenario_inputs.raw_stochastic_fx import price_raw_stochastic_gbpusd_forward
from ingot.simulation import LGMParams

SOURCE = Path(__file__).resolve().parents[3] / "tests/fixtures/gbp_usd_ois_bootstrap/Input/ore.xml"
ASOF = date(2016, 2, 5)
BEFORE, SETTLEMENT, AFTER = date(2017, 2, 7), date(2017, 2, 8), date(2017, 2, 9)
CONVENTIONS = """<Conventions><CDS><Id>STD</Id><SettlementDays>0</SettlementDays>
<Calendar>WeekendsOnly</Calendar><Frequency>Quarterly</Frequency>
<PaymentConvention>Following</PaymentConvention><Rule>CDS2015</Rule>
<DayCounter>A360</DayCounter><SettlesAccrual>true</SettlesAccrual>
<PaysAtDefaultTime>true</PaysAtDefaultTime></CDS></Conventions>"""


def raw_credit(obligor, discount_id, spreads):
    config = f"""<DefaultCurves><DefaultCurve><CurveId>{obligor}</CurveId>
<Currency>USD</Currency><Type>SpreadCDS</Type><DiscountCurve>{discount_id}</DiscountCurve>
<DayCounter>A365</DayCounter>
<RecoveryRate>RECOVERY_RATE/RATE/{obligor}/SR/USD</RecoveryRate>
<Quotes>{''.join(f'<Quote>CDS/CREDIT_SPREAD/{obligor}/SR/USD/{tenor}Y</Quote>'
                  for tenor in (1, 3, 5))}</Quotes><Conventions>STD</Conventions>
</DefaultCurve></DefaultCurves>"""
    market = "\n".join([f"20160205 RECOVERY_RATE/RATE/{obligor}/SR/USD 0.4"] +
                       [f"20160205 CDS/CREDIT_SPREAD/{obligor}/SR/USD/{tenor}Y {spread}"
                        for tenor, spread in zip((1, 3, 5), spreads)])
    return parse_spread_cds_inputs(asof=ASOF, curve_id=obligor,
                                   curveconfig_xml=config, conventions_xml=CONVENTIONS,
                                   market_text=market, obligor=obligor)


def scenario(extra=()):
    models = {ccy: LGMParams.constant(alpha, .03, model_reference_date=ASOF,
              model_day_counter="ACT/365F", provenance=f"manual-{ccy}-fx-mpor")
              for ccy, alpha in (("GBP", .012), ("USD", .016))}
    return price_raw_stochastic_gbpusd_forward(
        SOURCE, trade_id="FX_GBP_USD_1Y",
        observation_dates=(BEFORE, AFTER, *extra), models=models,
        fx_volatility_assumption=.1,
        correlation_assumption=((1., .25, -.2), (.25, 1., .3), (-.2, .3, 1.)),
        path_count=12_000, seed=231, run_id="raw-fx-mpor",
    )


def raw_bindings(run, schedule):
    discount_id = run.market.provenance["discount:USD"]["curve_id"]
    curves = bootstrap_raw_fx_usd_credit(
        run, raw_credit("CPTY_A", discount_id, (.01, .012, .014)),
        raw_credit("BANK", discount_id, (.008, .010, .012)),
    )
    endpoint = bound_raw_fx_credit(run, curves, run.values.dates)
    closeout = bound_raw_fx_credit(run, curves, (ASOF,) + schedule.default_dates)
    return curves, endpoint, closeout


def test_sourced_credit_settlement_gap_single_deflation_and_distinct_metrics():
    run = scenario()
    schedule = CloseoutSchedule((BEFORE, SETTLEMENT), (SETTLEMENT, AFTER))
    curves, endpoint, closeout = raw_bindings(run, schedule)
    assert curves.counterparty.obligor == run.trade.counterparty
    assert curves.own.obligor == "BANK"
    assert max(map(abs, curves.counterparty.quote_residuals)) < 1e-10
    assert max(map(abs, curves.own.instrument_residuals)) < 1e-10
    result = value_fx_mpor_credit(run, schedule, endpoint, closeout,
                                  credit_source_kind="raw_typed", terms=CsaTerms(currency="USD"))
    assert result.endpoint.adjustment.cva >= 0
    assert result.closeout_adjustment.cva >= 0
    assert result.endpoint.adjustment.cva != result.closeout_adjustment.cva
    assert result.closeout_adjustment.credit_provenance.startswith("SpreadCDS:USD:")
    assert result.raw_closeout.identity == result.deflated_closeout.identity == run.paths.identity
    assert result.paid_ledger.payment_dates == (SETTLEMENT,)
    assert result.gap_cashflows.included_payment_ids == (result.paid_ledger.payment_ids, ())
    ix_pay = run.values.dates.index(SETTLEMENT)
    ix_close = run.values.dates.index(AFTER)
    paid = run.values.paid_cashflows[ix_pay]
    np.testing.assert_allclose(paid,
        run.trade.bought_amount * run.paths.fx_spot[ix_pay] - run.trade.sold_amount,
        rtol=1e-12, atol=1e-8)
    assert np.all(run.trade.bought_amount * run.paths.fx_spot[ix_pay] > 0)
    assert run.trade.sold_amount > 0
    ratio = np.exp(run.paths.log_domestic_account[ix_close] - run.paths.log_domestic_account[ix_pay])
    np.testing.assert_allclose(result.gap_cashflows.amounts[0], paid, rtol=0, atol=0)
    np.testing.assert_allclose(result.raw_closeout.raw_exposure[0], paid, rtol=0, atol=0)
    assert np.all(np.asarray(result.raw_closeout.raw_exposure[1]) == 0)
    np.testing.assert_allclose(result.deflated_closeout.values[0],
        paid / np.exp(run.paths.log_domestic_account[ix_pay]), rtol=1e-12, atol=1e-10)
    assert np.all(np.asarray(result.deflated_closeout.values[1]) == 0)
    np.testing.assert_array_equal(result.endpoint.discounted_cumulative_gain,
        run.values.deflated_marks + np.cumsum(run.values.deflated_cashflows, axis=0))
    # A later closeout accumulates the same paid settlement at the domestic account.
    later = CloseoutSchedule((BEFORE,), (AFTER,))
    later_bound = bound_raw_fx_credit(run, curves, (ASOF, BEFORE))
    delayed = value_fx_mpor_credit(run, later, endpoint, later_bound,
                                   credit_source_kind="raw_typed", terms=CsaTerms(currency="USD"))
    np.testing.assert_allclose(delayed.gap_cashflows.amounts[0], paid * ratio,
                               rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(delayed.deflated_closeout.values[0],
                               paid / np.exp(run.paths.log_domestic_account[ix_pay]),
                               rtol=1e-12, atol=1e-10)


def test_zero_credit_full_recovery_and_wrong_obligor_discount_source():
    run = scenario()
    schedule = CloseoutSchedule((BEFORE,), (AFTER,))
    _, endpoint, closeout = raw_bindings(run, schedule)
    def synthetic(dates, recovery=0, survival=None):
        values = survival or (1,) * len(dates)
        credit = CreditInputs(dates, values, values, recovery, recovery,
                              run.paths.identity.day_counter, "synthetic_nodes:zero")
        return BoundNettingCredit(run.trade.netting_set, "USD", run.paths.identity,
                                  run.trade.counterparty, "BANK", credit)
    zero = value_fx_mpor_credit(run, schedule, synthetic(run.values.dates),
                                synthetic((ASOF, BEFORE)), credit_source_kind="synthetic_nodes",
                                terms=CsaTerms(currency="USD"))
    assert zero.endpoint.adjustment.cva == zero.endpoint.adjustment.dva == 0
    assert zero.closeout_adjustment.cva == zero.closeout_adjustment.dva == 0
    full = value_fx_mpor_credit(run, schedule, synthetic(run.values.dates, 1, (1,.9,.8,.7)),
                                synthetic((ASOF, BEFORE), 1, (1,.9)),
                                credit_source_kind="synthetic_nodes", terms=CsaTerms(currency="USD"))
    assert full.endpoint.adjustment.cva == full.endpoint.adjustment.dva == 0
    assert full.closeout_adjustment.cva == full.closeout_adjustment.dva == 0
    with pytest.raises(ValueError, match="obligor"):
        bootstrap_raw_fx_usd_credit(run, raw_credit("WRONG", "USD1D", (.01,.012,.014)),
                                    raw_credit("BANK", "USD1D", (.008,.010,.012)))
    with pytest.raises(ValueError, match="discount source"):
        bootstrap_raw_fx_usd_credit(run, raw_credit("CPTY_A", "OTHER", (.01,.012,.014)),
                                    raw_credit("BANK", "OTHER", (.008,.010,.012)))


def test_grid_refinement_preserves_discounted_payment_expectation():
    coarse = scenario()
    fine = scenario((date(2016, 8, 5),))
    schedule = CloseoutSchedule((BEFORE,), (AFTER,))
    _, ce, cc = raw_bindings(coarse, schedule)
    _, fe, fc = raw_bindings(fine, schedule)
    a = value_fx_mpor_credit(coarse, schedule, ce, cc,
                             credit_source_kind="raw_typed", terms=CsaTerms(currency="USD"))
    b = value_fx_mpor_credit(fine, schedule, fe, fc,
                             credit_source_kind="raw_typed", terms=CsaTerms(currency="USD"))
    x, y = np.asarray(a.deflated_closeout.values[0]), np.asarray(b.deflated_closeout.values[0])
    se = np.sqrt(x.var(ddof=1) / x.size + y.var(ddof=1) / y.size)
    assert abs(x.mean() - y.mean()) <= 5 * se + 1e-8
    assert a.raw_closeout.gap_source_payment_ids == b.raw_closeout.gap_source_payment_ids


def test_same_provenance_cannot_hide_recovery_survival_or_clock_mismatch():
    run = scenario()
    schedule = CloseoutSchedule((BEFORE,), (AFTER,))
    _, endpoint, closeout = raw_bindings(run, schedule)
    def reject(changed_credit):
        with pytest.raises(ValueError, match="clock, recovery and overlapping survival"):
            value_fx_mpor_credit(run, schedule, endpoint,
                                 replace(closeout, credit=changed_credit),
                                 credit_source_kind="raw_typed", terms=CsaTerms(currency="USD"))
    reject(replace(closeout.credit, counterparty_recovery=1))
    reject(replace(closeout.credit, own_recovery=1))
    reject(replace(closeout.credit, counterparty_survival=(1, 0)))
    reject(replace(closeout.credit, own_survival=(1, 0)))
    reject(replace(closeout.credit, clock_id="ACT/360"))


def test_qualified_usd_discount_curve_id_preserves_raw_source_label():
    run = scenario()
    qualified = "Yield/USD/USD1D"
    curves = bootstrap_raw_fx_usd_credit(
        run, raw_credit("CPTY_A", qualified, (.01, .012, .014)),
        raw_credit("BANK", qualified, (.008, .010, .012)))
    assert curves.counterparty.discount_curve_id == qualified
    assert curves.own.discount_curve_id == qualified
    schedule = CloseoutSchedule((BEFORE,), (AFTER,))
    endpoint = bound_raw_fx_credit(run, curves, run.values.dates)
    closeout = bound_raw_fx_credit(run, curves, (ASOF, BEFORE))
    result = value_fx_mpor_credit(run, schedule, endpoint, closeout,
                                  credit_source_kind="raw_typed", terms=CsaTerms(currency="USD"))
    assert qualified in result.closeout_adjustment.credit_provenance
