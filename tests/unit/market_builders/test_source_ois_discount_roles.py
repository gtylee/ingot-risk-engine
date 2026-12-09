"""Independent live OIS pricing and source-role parity across all generic lanes."""
from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_ois_inputs import resolve_ois_convention
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.errors import UnsupportedInputError
from ingot.market.curves import build_helper_curve_with_evidence
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows

ASOF = date(2024,1,2)
QL_ASOF = ql.Date.from_date(ASOF)
CURVE_ID, DISC_ID = "OVERNIGHT-PROJECTION", "EXTERNAL-DISCOUNT"
KEYS = tuple(f"IR_SWAP/RATE/EUR/2D/1D/{tenor}" for tenor in ("1Y","5Y","10Y"))
QUOTES = dict(zip(KEYS,(.03,.045,.05),strict=True))


def source_files(tmp_path, *, projection=CURVE_ID, discount=DISC_ID, additional_terms="",
                 extra_segment="", index="EUR-EONIA"):
    configuration = tmp_path/"curveconfig.xml"
    conventions = tmp_path/"conventions.xml"
    market = tmp_path/"market.txt"

    def config(curve_id,discount_id,projection_id,quote_keys):
        return f"""<YieldCurve>
          <CurveId>{curve_id}</CurveId><Currency>EUR</Currency>
          <DiscountCurve>{discount_id}</DiscountCurve>
          <Segments><Simple><Type>OIS</Type><Conventions>ON</Conventions>
          <ProjectionCurve>{projection_id}</ProjectionCurve>{extra_segment}
          <Quotes>{''.join(f'<Quote>{q}</Quote>' for q in quote_keys)}</Quotes>
          </Simple></Segments><YieldCurveDayCounter>A365</YieldCurveDayCounter>
          <InterpolationVariable>Discount</InterpolationVariable><InterpolationMethod>LogLinear</InterpolationMethod>
          </YieldCurve>"""

    configuration.write_text("<CurveConfiguration><YieldCurves>"+
        config(CURVE_ID,discount,projection,KEYS)+config(DISC_ID,DISC_ID,DISC_ID,(KEYS[0],))+
        "</YieldCurves></CurveConfiguration>")
    # Missing EOM is intentional: native defaults false, not a missing input.
    conventions.write_text(f"""<Conventions><OIS><Id>ON</Id><SpotLag>2</SpotLag>
      <Index>{index}</Index><FixedDayCounter>A360</FixedDayCounter>
      <FixedFrequency>Annual</FixedFrequency><FixedConvention>Following</FixedConvention>
      <FixedPaymentConvention>Following</FixedPaymentConvention>{additional_terms}</OIS></Conventions>""")
    market.write_text("".join(f"20240102 {key} {value}\n" for key,value in QUOTES.items()))
    return dict(curve_config_file=configuration,conventions_file=conventions,market_file=market)


@pytest.mark.parametrize("index_name", ["EUR-EONIA", "EUR-CUSTOMON"])
def test_selected_overnight_override_calibrates_ordinary_ois_but_not_advanced_ccs(tmp_path, index_name):
    files = source_files(tmp_path, discount=CURVE_ID, index=index_name)
    conventions = files["conventions_file"]
    conventions.write_text(conventions.read_text().replace("</Conventions>",
        f"<OvernightIndex><Id>{index_name}</Id><FixingCalendar>TARGET</FixingCalendar>"
        "<DayCounter>A365</DayCounter><SettlementDays>1</SettlementDays>"
        "</OvernightIndex></Conventions>"))
    spec = resolve_curve_specs(SimpleNamespace(**files), {CURVE_ID})[CURVE_ID]
    assert spec.index_overrides[index_name].overnight
    closure = build_ore_helper_curve(asof=ASOF, curve_id=CURVE_ID, **files, capture_cashflows=True)
    previous = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = QL_ASOF
    try:
        index = ql.OvernightIndex("independent-on", 1, ql.EURCurrency(), ql.TARGET(),
                                  ql.Actual365Fixed())
        helpers = [ql.OISRateHelper(2, ql.Period(tenor), rate, index,
                    telescopicValueDates=True, paymentLag=0, paymentFrequency=ql.Annual,
                    paymentConvention=ql.Following, paymentCalendar=ql.TARGET(),
                    averagingMethod=ql.RateAveraging.Compound, endOfMonth=False,
                    fixedCalendar=ql.TARGET(), rule=ql.DateGeneration.Backward,
                    convention=ql.ModifiedFollowing, fixedDayCount=ql.Actual360())
                   for tenor, rate in zip(("1Y", "5Y", "10Y"), QUOTES.values(), strict=True)]
        curve = ql.PiecewiseLogLinearDiscount(QL_ASOF, helpers, ql.Actual365Fixed())
        assert_nodes(closure.curve, tuple((d.serialNumber(), curve.discount(d)) for d in curve.dates()))
    finally:
        ql.Settings.instance().evaluationDate = previous
    assert max(abs(p.residual) for p in closure.pillars) < 1e-10
    with pytest.raises((UnsupportedInputError, ValueError), match="unsupported|Unsupported"):
        build_ccs_source_yield_curve(asof=ASOF, reference=f"Yield/EUR/{CURVE_ID}",
                                    **files, available_curves={})



def independent_ql(discount_rate, *, payment_lag=0):
    """Native library construction outside any INGOT builder or helper."""
    previous = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = QL_ASOF
    try:
        discount = ql.FlatForward(QL_ASOF,discount_rate,ql.Actual365Fixed())
        handle = ql.YieldTermStructureHandle(discount)
        index = ql.Eonia()
        helpers = [ql.OISRateHelper(2,ql.Period(tenor),rate,index,handle,
                    telescopicValueDates=True,paymentLag=payment_lag,paymentFrequency=ql.Annual,
                    paymentConvention=ql.Following,paymentCalendar=index.fixingCalendar(),
                    averagingMethod=ql.RateAveraging.Compound,endOfMonth=False,
                    fixedCalendar=index.fixingCalendar(),rule=ql.DateGeneration.Backward,
                    convention=ql.ModifiedFollowing,fixedDayCount=ql.Actual360())
                   for tenor,rate in zip(("1Y","5Y","10Y"),QUOTES.values(),strict=True)]
        curve = ql.PiecewiseLogLinearDiscount(QL_ASOF,helpers,ql.Actual365Fixed())
        nodes = tuple((day.serialNumber(),curve.discount(day)) for day in curve.dates())
        return discount,nodes
    finally:
        ql.Settings.instance().evaluationDate = previous


def assert_nodes(actual,nodes):
    assert tuple(day.serialNumber() for day,_ in actual.nodes())==tuple(day for day,_ in nodes)
    np.testing.assert_allclose([df for _,df in actual.nodes()],[df for _,df in nodes],
                               atol=2e-13,rtol=0.)


@pytest.mark.parametrize("payment_lag",[0,2])
def test_external_discount_changes_all_ois_lanes_and_cashflows_close(tmp_path,payment_lag):
    files=source_files(tmp_path,additional_terms=f"<PaymentLag>{payment_lag}</PaymentLag><RateCutoff>1</RateCutoff>")
    spec=resolve_curve_specs(SimpleNamespace(**files),{CURVE_ID})[CURVE_ID]
    assert spec.helper_segments[0].ois.end_of_month is False
    assert spec.helper_segments[0].ois.rate_cutoff == 1
    results=[]
    for discount_rate in (.005,.12):
        discount,nodes=independent_ql(discount_rate,payment_lag=payment_lag)
        dep={DISC_ID:discount}
        curve,pillars=build_helper_curve_with_evidence(ASOF,spec,QUOTES,dependency_curves=dep)
        closure=build_helper_curve_with_cashflows(ASOF,spec,QUOTES,dependency_curves=dep)
        xml=build_ore_helper_curve(asof=ASOF,curve_id=CURVE_ID,**files,
                                   dependency_curves=dep,capture_cashflows=True)
        ccs=build_ccs_source_yield_curve(asof=ASOF,reference=f"Yield/EUR/{CURVE_ID}",**files,
            available_curves={f"Yield/EUR/{DISC_ID}":discount},capture_cashflows=True)
        for result in (curve,closure.curve,xml.curve,ccs.curve):
            assert_nodes(result,nodes)
        assert len(pillars)==3 and max(abs(row.residual) for row in pillars)<1e-10
        assert xml.cashflows==closure.cashflows==ccs.cashflows
        for group in closure.cashflows:
            assert len(group.cashflows)>1
            # Independently discount the full fixed and projected floating legs.
            for flow in group.cashflows:
                assert flow.discount_factor==pytest.approx(
                    discount.discount(ql.Date.from_date(flow.pay_date)),abs=1e-14)
            assert sum(row.amount*row.discount_factor for row in group.cashflows)==pytest.approx(0.,abs=2e-6)
        for name,path in files.items():
            assert name in dict(xml.source_sha256)
            from hashlib import sha256
            assert dict(xml.source_sha256)[name]==sha256(path.read_bytes()).hexdigest()
        results.append(curve.discount(curve.maxDate()))
    assert abs(results[0]-results[1])>.005


def test_missing_discount_and_wrong_date_are_not_silently_self_discounted(tmp_path):
    files=source_files(tmp_path)
    spec=resolve_curve_specs(SimpleNamespace(**files),{CURVE_ID})[CURVE_ID]
    for build in (build_helper_curve_with_evidence,build_helper_curve_with_cashflows):
        with pytest.raises(ValueError,match="discount"):
            build(ASOF,spec,QUOTES)
        wrong=ql.FlatForward(QL_ASOF+1,.02,ql.Actual365Fixed())
        with pytest.raises(ValueError,match="reference date"):
            build(ASOF,spec,QUOTES,dependency_curves={DISC_ID:wrong})
    with pytest.raises(UnsupportedInputError,match="discount"):
        build_ore_helper_curve(asof=ASOF,curve_id=CURVE_ID,**files)
    with pytest.raises(UnsupportedInputError,match="discount"):
        build_ccs_source_yield_curve(asof=ASOF,reference=f"Yield/EUR/{CURVE_ID}",**files,available_curves={})


@pytest.mark.parametrize("external_discount",[False,True])
def test_external_projection_is_explicitly_outside_ql_helper_scope(tmp_path,external_discount):
    discount_id=DISC_ID if external_discount else CURVE_ID
    files=source_files(tmp_path,projection=DISC_ID,discount=discount_id)
    spec=resolve_curve_specs(SimpleNamespace(**files),{CURVE_ID})[CURVE_ID]
    dependency=ql.FlatForward(QL_ASOF,.03,ql.Actual365Fixed())
    dep={DISC_ID:dependency} if external_discount else {}
    expected="both external" if external_discount else "external projection"
    for build in (build_helper_curve_with_evidence,build_helper_curve_with_cashflows):
        with pytest.raises(UnsupportedInputError,match=expected):
            build(ASOF,spec,QUOTES,dependency_curves=dep)
    with pytest.raises(UnsupportedInputError,match="projection"):
        build_ore_helper_curve(asof=ASOF,curve_id=CURVE_ID,**files,dependency_curves=dep)
    with pytest.raises(UnsupportedInputError,match=expected):
        build_ccs_source_yield_curve(asof=ASOF,reference=f"Yield/EUR/{CURVE_ID}",**files,
            available_curves={f"Yield/EUR/{key}":value for key,value in dep.items()})


def test_ois_unsupported_observation_semantics_and_bad_index_rejected(tmp_path):
    files=source_files(tmp_path,additional_terms="<LookbackDays>2</LookbackDays>")
    with pytest.raises(UnsupportedInputError,match="unsupported fields"):
        resolve_curve_specs(SimpleNamespace(**files),{CURVE_ID})
    files=source_files(tmp_path,index="USD-SOFR")
    with pytest.raises(UnsupportedInputError, match="currency"):
        resolve_curve_specs(SimpleNamespace(**files), {CURVE_ID})


def test_source_ois_quote_dates_and_nonfinite_values_fail_closed(tmp_path):
    files=source_files(tmp_path)
    spec=resolve_curve_specs(SimpleNamespace(**files),{CURVE_ID})[CURVE_ID]
    dep={DISC_ID:ql.FlatForward(QL_ASOF,.03,ql.Actual365Fixed())}
    with pytest.raises(UnsupportedInputError,match="finite"):
        build_helper_curve_with_evidence(ASOF,spec,{**QUOTES,KEYS[0]:float("nan")},dependency_curves=dep)
    # Native QuantExt has a separate DatedOISRateHelper; no approximation by
    # silently treating date-like source keys as tenor-based helpers.
    config=files["curve_config_file"]
    config.write_text(config.read_text().replace(KEYS[-1],"IR_SWAP/RATE/EUR/20240104/1D/20340104"))
    with pytest.raises(UnsupportedInputError,match="dated OIS"):
        resolve_curve_specs(SimpleNamespace(**files),{CURVE_ID})


def test_native_par_ois_is_distinct_from_source_calibration_helper(tmp_path):
    from ingot.risk_factors import RiskFactorKey
    from ingot.sensitivity.par_instruments import RateParInstrument, par_rate_and_pillar

    files=source_files(tmp_path,additional_terms="<PaymentLag>5</PaymentLag>")
    config=files["conventions_file"]
    config.write_text(config.read_text().replace("<SpotLag>2</SpotLag>","<SpotLag>0</SpotLag>")
                         .replace("<FixedFrequency>Annual</FixedFrequency>","<FixedFrequency>Semiannual</FixedFrequency>"))
    spec=resolve_curve_specs(SimpleNamespace(**files),{CURVE_ID})[CURVE_ID]
    discount=ql.FlatForward(QL_ASOF,.12,ql.Actual365Fixed())
    curve,pillars=build_helper_curve_with_evidence(ASOF,spec,QUOTES,dependency_curves={DISC_ID:discount})
    previous=ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate=QL_ASOF
    try:
        par_spec=RateParInstrument(RiskFactorKey("YIELD_CURVE",CURVE_ID,{"tenor":"5Y"}),
            "5Y","OIS","ON","EUR","EUR-EONIA",False,
            fixed_calendar=ql.TARGET(),fixed_tenor=ql.Period("6M"),
            fixed_convention=ql.Following,fixed_day_count=ql.Actual360())
        rate,pillar=par_rate_and_pillar(par_spec,QL_ASOF,discount,curve,at_par=True)
        independent=ql.MakeOIS(ql.Period("5Y"),
            ql.Eonia(ql.YieldTermStructureHandle(curve)),0.,
            telescopicValueDates=True,discountingTermStructure=ql.YieldTermStructureHandle(discount))
        assert rate==pytest.approx(independent.fairRate(),abs=1e-13)
        assert pillar==independent.maturityDate()
        assert abs(rate-QUOTES[KEYS[1]])>1e-4
        assert pillar.to_date()!=pillars[1].maturity
    finally:
        ql.Settings.instance().evaluationDate=previous
