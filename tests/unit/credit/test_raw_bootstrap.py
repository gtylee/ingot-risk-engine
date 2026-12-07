import json
from datetime import date
from math import exp, log
import subprocess
import sys

import pytest
import QuantLib as ql

from ingot.adapters.ore_credit_input import parse_spread_cds_inputs
from ingot.credit.bootstrap import (
    SpreadCdsHelperSemantics,
    bootstrap_spread_cds,
    credit_inputs_on_dates,
)


ASOF = date(2026, 1, 5)
DIGEST = "a" * 64
CONVENTIONS = """<Conventions><CDS><Id>STD</Id><SettlementDays>1</SettlementDays>
<Calendar>WeekendsOnly</Calendar><Frequency>Quarterly</Frequency>
<PaymentConvention>Following</PaymentConvention><Rule>CDS2015</Rule>
<DayCounter>A360</DayCounter><SettlesAccrual>true</SettlesAccrual>
<PaysAtDefaultTime>true</PaysAtDefaultTime></CDS></Conventions>"""


def config(obligor="BANK", discount="Yield/USD/OIS", type_="SpreadCDS", currency="USD"):
    return f"""<DefaultCurves><DefaultCurve><CurveId>{obligor}</CurveId>
<Currency>{currency}</Currency><Type>{type_}</Type><DiscountCurve>{discount}</DiscountCurve>
<DayCounter>A365</DayCounter><RecoveryRate>RECOVERY_RATE/RATE/{obligor}/SR/{currency}</RecoveryRate>
<Quotes><Quote>CDS/CREDIT_SPREAD/{obligor}/SR/{currency}/1Y</Quote>
<Quote>CDS/CREDIT_SPREAD/{obligor}/SR/{currency}/3Y</Quote>
<Quote>CDS/CREDIT_SPREAD/{obligor}/SR/{currency}/5Y</Quote></Quotes>
<Conventions>STD</Conventions></DefaultCurve></DefaultCurves>"""


def market(obligor="BANK", recovery=.4, spreads=(.01, .012, .014), currency="USD"):
    return "\n".join([f"20260105 RECOVERY_RATE/RATE/{obligor}/SR/{currency} {recovery}"] +
                     [f"20260105 CDS/CREDIT_SPREAD/{obligor}/SR/{currency}/{tenor}Y {spread}"
                      for tenor, spread in zip((1, 3, 5), spreads)])


def discount():
    return ql.YieldTermStructureHandle(
        ql.FlatForward(ql.Date(5, 1, 2026), .02, ql.Actual365Fixed()))


@pytest.mark.parametrize("obligor", ["BANK", "CPTY_A"])
def test_raw_multi_maturity_bootstrap_reprices_and_samples(obligor):
    raw = parse_spread_cds_inputs(asof=ASOF, curve_id=obligor,
                                  curveconfig_xml=config(obligor),
                                  conventions_xml=CONVENTIONS,
                                  market_text=market(obligor), obligor=obligor)
    curve = bootstrap_spread_cds(raw, discount_curves={"Yield/USD/OIS": discount()},
                                 discount_source_digests={"Yield/USD/OIS": DIGEST})
    assert curve.recovery == .4
    assert curve.day_count == "Actual/365 (Fixed)"
    assert curve.discount_curve_id == "Yield/USD/OIS"
    assert len(curve.pillar_dates) == 3
    assert max(map(abs, curve.quote_residuals)) <= 1e-10
    assert max(map(abs, curve.instrument_residuals)) <= 1e-10
    assert curve.currency == "USD"
    assert curve.discount_source_digest == DIGEST
    assert all(a > b for a, b in zip(curve.pillar_survival, curve.pillar_survival[1:]))
    # First-year survival is close to the flat-hazard hand estimate
    # exp(-spread * time / loss-given-default).
    assert curve.pillar_survival[0] == pytest.approx(0.984, abs=.003)
    assert curve.survival(curve.pillar_dates, obligor=obligor) == pytest.approx(curve.pillar_survival)
    assert {key for key, _ in curve.source_digests} == {"curveconfig", "conventions", "market"}
    with pytest.raises(ValueError, match="obligor"):
        curve.survival(curve.pillar_dates, obligor="OTHER")


def test_source_helper_bootstrap_can_skip_only_independent_trade_reconstruction():
    raw = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                  conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    result = bootstrap_spread_cds(
        raw, discount_curves={"Yield/USD/OIS": discount()},
        discount_source_digests={"Yield/USD/OIS": DIGEST}, validate_instruments=False,
    )
    assert result.quote_residuals == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    assert result.instrument_residuals == ()


def test_ore_spread_cds_mode_uses_source_helper_dates_and_reprices_quotes():
    raw = parse_spread_cds_inputs(
        asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
        conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK",
    )
    args = {
        "discount_curves": {"Yield/USD/OIS": discount()},
        "discount_source_digests": {"Yield/USD/OIS": DIGEST},
    }
    quantlib = bootstrap_spread_cds(raw, **args)
    ore = bootstrap_spread_cds(
        raw, **args, helper_semantics=SpreadCdsHelperSemantics.ORE,
    )

    assert ore.pillar_dates == quantlib.pillar_dates
    assert ore.pillar_survival != pytest.approx(quantlib.pillar_survival, abs=1e-8)
    assert max(map(abs, ore.quote_residuals)) <= 1e-10
    assert max(map(abs, ore.instrument_residuals)) <= 1e-10
    assert ore.curve_id == quantlib.curve_id == "BANK"


def test_spread_cds_sampling_interpolates_survival_probabilities_loglinearly():
    raw = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                  conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    curve = bootstrap_spread_cds(
        raw, discount_curves={"Yield/USD/OIS": discount()},
        discount_source_digests={"Yield/USD/OIS": DIGEST}, validate_instruments=False,
    )
    query = date(2026, 7, 5)
    first_pillar = curve.pillar_dates[0]
    assert ASOF < query < first_pillar
    counter = ql.Actual365Fixed()
    elapsed = counter.yearFraction(ql.Date.from_date(ASOF), ql.Date.from_date(query))
    width = counter.yearFraction(ql.Date.from_date(ASOF), ql.Date.from_date(first_pillar))
    expected = exp(log(curve.pillar_survival[0]) * elapsed / width)
    assert curve.survival((query,), obligor="BANK") == pytest.approx((expected,), abs=1e-15)


def test_missing_quote_recovery_and_discount_mapping_fail_closed():
    without_discount = config().replace("<DiscountCurve>Yield/USD/OIS</DiscountCurve>", "")
    with pytest.raises(ValueError, match="missing DiscountCurve"):
        parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=without_discount,
                                conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    with pytest.raises(ValueError, match="missing market quote"):
        parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                conventions_xml=CONVENTIONS,
                                market_text="\n".join(market().splitlines()[:-1]), obligor="BANK")
    with pytest.raises(ValueError, match="recovery"):
        parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                conventions_xml=CONVENTIONS,
                                market_text=market(recovery=1), obligor="BANK")
    raw = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                  conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    with pytest.raises(ValueError, match="configured discount curve"):
        bootstrap_spread_cds(raw, discount_curves={"Yield/USD/WRONG": discount()},
                             discount_source_digests={"Yield/USD/WRONG": DIGEST})
    with pytest.raises(ValueError, match="source digest"):
        bootstrap_spread_cds(raw, discount_curves={"Yield/USD/OIS": discount()},
                             discount_source_digests={})


def test_identical_repeated_raw_quotes_are_accepted_but_conflicting_rows_fail():
    repeated = market() + "\n" + market().splitlines()[0]
    raw = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                  conventions_xml=CONVENTIONS, market_text=repeated, obligor="BANK")
    assert raw.extrapolation
    with pytest.raises(ValueError, match="conflicting duplicate"):
        parse_spread_cds_inputs(
            asof=ASOF, curve_id="BANK", curveconfig_xml=config(), conventions_xml=CONVENTIONS,
            market_text=repeated + "\n20260105 RECOVERY_RATE/RATE/BANK/SR/USD 0.45", obligor="BANK")
    explicit = config().replace("</DefaultCurve>", "<Extrapolation>false</Extrapolation></DefaultCurve>")
    no_extrap = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=explicit,
                                        conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    assert not no_extrap.extrapolation


def test_wrong_obligor_and_unsupported_type_rejected():
    with pytest.raises(ValueError, match="obligor"):
        parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                conventions_xml=CONVENTIONS, market_text=market(), obligor="OTHER")
    with pytest.raises(ValueError, match="only SpreadCDS"):
        parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(type_="Price"),
                                conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")


def test_existing_credit_input_adapter_uses_requested_obligors():
    curves = []
    for obligor in ("BANK", "CPTY_A"):
        raw = parse_spread_cds_inputs(asof=ASOF, curve_id=obligor,
                                      curveconfig_xml=config(obligor),
                                      conventions_xml=CONVENTIONS,
                                      market_text=market(obligor), obligor=obligor)
        curves.append(bootstrap_spread_cds(raw, discount_curves={"Yield/USD/OIS": discount()},
                                           discount_source_digests={"Yield/USD/OIS": DIGEST}))
    dates = (ASOF, date(2026, 7, 5), date(2027, 1, 5))
    sampled = credit_inputs_on_dates(curves[0], curves[1], dates,
                                     counterparty_obligor="BANK", own_obligor="CPTY_A",
                                     clock_id="Actual/365 (Fixed)")
    assert sampled.dates == dates
    assert sampled.counterparty_survival[0] == sampled.own_survival[0] == 1
    assert sampled.counterparty_recovery == sampled.own_recovery == .4
    assert "USD" in sampled.provenance and DIGEST in sampled.provenance
    with pytest.raises(ValueError, match="obligor"):
        credit_inputs_on_dates(curves[0], curves[1], dates,
                               counterparty_obligor="WRONG", own_obligor="CPTY_A",
                               clock_id="Actual/365 (Fixed)")


def test_independent_process_pinned_pythonore_helper_recipe():
    """Pinned PythonORE 2d13a0e9a recipe, run without importing its runtime."""
    raw = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                  conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    ours = bootstrap_spread_cds(raw, discount_curves={"Yield/USD/OIS": discount()},
                                discount_source_digests={"Yield/USD/OIS": DIGEST})
    code = """import json, QuantLib as ql
ref=ql.Date(5,1,2026)
ql.Settings.instance().evaluationDate=ref
d=ql.YieldTermStructureHandle(ql.FlatForward(ref,.02,ql.Actual365Fixed()))
helpers=[ql.SpreadCdsHelper(ql.QuoteHandle(ql.SimpleQuote(s)),ql.Period(t,ql.Years),1,
  ql.WeekendsOnly(),ql.Quarterly,ql.Following,ql.DateGeneration.CDS2015,
  ql.Actual360(),.4,d,True,True,ql.Date(),model=ql.CreditDefaultSwap.Midpoint)
  for t,s in ((1,.01),(3,.012),(5,.014))]
curve=ql.PiecewiseFlatHazardRate(ref,helpers,ql.Actual365Fixed())
print(json.dumps([[h.pillarDate().ISO(),curve.survivalProbability(h.pillarDate())]
                  for h in helpers]))
"""
    process = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, check=True)
    independent = json.loads(process.stdout)
    assert [row[0] for row in independent] == [day.isoformat() for day in ours.pillar_dates]
    assert [row[1] for row in independent] == pytest.approx(ours.pillar_survival, abs=1e-10)


def test_last_period_day_count_duplicate_and_unknown_economic_field_rejected():
    for extra in ("<LastPeriodDayCounter>A360</LastPeriodDayCounter>",
                  "<DayCounter>A365</DayCounter>",
                  "<UpfrontSettlementDays>3</UpfrontSettlementDays>"):
        altered = CONVENTIONS.replace("</CDS>", extra + "</CDS>")
        with pytest.raises(ValueError, match="unsupported|duplicate"):
            parse_spread_cds_inputs(asof=ASOF, curve_id="BANK",
                                    curveconfig_xml=config(), conventions_xml=altered,
                                    market_text=market(), obligor="BANK")
    altered = config().replace("</DefaultCurve>",
                               "<DiscountCurve>Yield/USD/OTHER</DiscountCurve></DefaultCurve>")
    with pytest.raises(ValueError, match="duplicate"):
        parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=altered,
                                conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")


def test_altered_coupon_day_count_changes_calibrated_survival():
    raw_a = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                    conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    raw_b = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                    conventions_xml=CONVENTIONS.replace("<DayCounter>A360</DayCounter>",
                                                                           "<DayCounter>A365</DayCounter>"),
                                    market_text=market(), obligor="BANK")
    args = {"discount_curves": {"Yield/USD/OIS": discount()},
            "discount_source_digests": {"Yield/USD/OIS": DIGEST}}
    curve_a = bootstrap_spread_cds(raw_a, **args)
    curve_b = bootstrap_spread_cds(raw_b, **args)
    assert curve_a.pillar_survival != pytest.approx(curve_b.pillar_survival, abs=1e-8)
    assert max(map(abs, curve_b.instrument_residuals)) <= 1e-10


def test_changed_configured_discount_curve_changes_survival():
    raw = parse_spread_cds_inputs(asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
                                  conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    base = bootstrap_spread_cds(raw, discount_curves={"Yield/USD/OIS": discount()},
                                discount_source_digests={"Yield/USD/OIS": DIGEST})
    high_rate = ql.YieldTermStructureHandle(
        ql.FlatForward(ql.Date(5, 1, 2026), .08, ql.Actual365Fixed()))
    changed = bootstrap_spread_cds(raw, discount_curves={"Yield/USD/OIS": high_rate},
                                   discount_source_digests={"Yield/USD/OIS": "b" * 64})
    assert base.pillar_survival != pytest.approx(changed.pillar_survival, abs=1e-8)
    assert changed.discount_source_digest == "b" * 64


def test_bootstrap_uses_explicit_currency_and_qualified_discount_curve_id():
    discount_id = "Yield/GBP/GBP-OIS-CUSTOM"
    gbp = parse_spread_cds_inputs(
        asof=ASOF, curve_id="BANK", curveconfig_xml=config(discount=discount_id, currency="GBP"),
        conventions_xml=CONVENTIONS, market_text=market(currency="GBP"), obligor="BANK")
    curve = bootstrap_spread_cds(
        gbp, discount_curves={discount_id: discount()},
        discount_source_digests={discount_id: DIGEST})
    usd = parse_spread_cds_inputs(
        asof=ASOF, curve_id="BANK", curveconfig_xml=config(),
        conventions_xml=CONVENTIONS, market_text=market(), obligor="BANK")
    usd_curve = bootstrap_spread_cds(
        usd, discount_curves={"Yield/USD/OIS": discount()},
        discount_source_digests={"Yield/USD/OIS": DIGEST})
    assert curve.currency == "GBP"
    assert curve.discount_curve_id == discount_id
    assert curve.pillar_dates == usd_curve.pillar_dates
    assert curve.pillar_survival == pytest.approx(usd_curve.pillar_survival, abs=0)
    assert curve.quote_residuals == pytest.approx(usd_curve.quote_residuals, abs=0)
