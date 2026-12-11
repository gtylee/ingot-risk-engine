"""Composite source identity, calibration economics and native observation geometry."""
from dataclasses import replace
from datetime import date, timedelta
from math import log
from types import SimpleNamespace

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.errors import UnsupportedInputError
from ingot.market.curves import build_helper_curve_with_evidence
from ingot.market_builders.average_ois_geometry import resolve_average_ois_geometry
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows

ASOF=date(2024,1,2)
CURVE="PROJECTION"
DISCOUNT="EXTERNAL"
TENORS=("1Y","3Y")
RATE_IDS=tuple(f"IR_SWAP/RATE/USD/2D/3M/{tenor}" for tenor in TENORS)
SPREAD_IDS=tuple(f"BASIS_SWAP/BASIS_SPREAD/3M/1D/USD/{tenor}" for tenor in TENORS)
QUOTES=dict(zip((*RATE_IDS,*SPREAD_IDS),(.035,.04,.005,.009),strict=True))


def source_files(tmp_path,*,discount=CURVE,projection=CURVE,extra_segment=""):
    config=tmp_path/"curveconfig.xml"
    convention=tmp_path/"conventions.xml"
    market=tmp_path/"market.txt"
    pairs="".join(f"<CompositeQuote><RateQuote>{rate}</RateQuote>"
                  f"<SpreadQuote>{spread}</SpreadQuote></CompositeQuote>"
                  for rate,spread in zip(RATE_IDS,SPREAD_IDS,strict=True))
    def curve_xml(curve,discount,projection):
        return f"""<YieldCurve><CurveId>{curve}</CurveId><Currency>USD</Currency>
          <DiscountCurve>{discount}</DiscountCurve><Segments>
          <AverageOIS><Type>Average OIS</Type><Conventions>AVG-ON</Conventions>
          <ProjectionCurve>{projection}</ProjectionCurve>{extra_segment}<Quotes>{pairs}</Quotes>
          </AverageOIS></Segments><YieldCurveDayCounter>A365</YieldCurveDayCounter>
          <InterpolationVariable>Discount</InterpolationVariable>
          <InterpolationMethod>LogLinear</InterpolationMethod><Extrapolation>true</Extrapolation></YieldCurve>"""
    config.write_text("<CurveConfiguration><YieldCurves>"
                      +curve_xml(CURVE,discount,projection)+curve_xml(DISCOUNT,DISCOUNT,DISCOUNT)
                      +"</YieldCurves></CurveConfiguration>")
    convention.write_text("""<Conventions><AverageOIS><Id>AVG-ON</Id><SpotLag>2</SpotLag>
      <FixedTenor>6M</FixedTenor><FixedDayCounter>30/360</FixedDayCounter>
      <FixedCalendar>US</FixedCalendar><FixedConvention>MF</FixedConvention>
      <FixedPaymentConvention>MF</FixedPaymentConvention><Index>USD-FedFunds</Index>
      <OnTenor>3M</OnTenor><RateCutoff>2</RateCutoff></AverageOIS></Conventions>""")
    market.write_text("".join(f"{ASOF} {k} {v}\n" for k,v in QUOTES.items()))
    return dict(curve_config_file=config,conventions_file=convention,market_file=market)


def test_average_ois_rejects_nondefault_prefix_priority(tmp_path):
    files=source_files(tmp_path)
    config=files["curve_config_file"]
    quote="MM/RATE/USD/0D/1M"
    prefix=f"<Simple><Type>Deposit</Type><Conventions>DEP</Conventions><Priority>3</Priority>"
    prefix+=f"<Quotes><Quote>{quote}</Quote></Quotes></Simple>"
    config.write_text(config.read_text().replace("<Segments>","<Segments>"+prefix))
    conventions=files["conventions_file"]
    conventions.write_text(conventions.read_text().replace("</Conventions>",
        "<Deposit><Id>DEP</Id><IndexBased>false</IndexBased><Calendar>US</Calendar>"
        "<Convention>MF</Convention><EOM>false</EOM><DayCounter>A360</DayCounter>"
        "<SettlementDays>0</SettlementDays></Deposit></Conventions>"))
    market=files["market_file"]
    market.write_text(market.read_text()+f"{ASOF} {quote} .02\n")
    spec=resolve_curve_specs(SimpleNamespace(**files),{CURVE})[CURVE]
    assert spec.helper_segments[0].priority==3
    with pytest.raises(UnsupportedInputError,match="nondefault prefix/overlap policy"):
        build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files)


def test_average_ois_rejects_selected_overnight_index_override(tmp_path):
    files=source_files(tmp_path)
    conventions=files["conventions_file"]
    conventions.write_text(conventions.read_text().replace("</Conventions>",
        "<OvernightIndex><Id>USD-FedFunds</Id><FixingCalendar>US</FixingCalendar>"
        "<DayCounter>A365</DayCounter><SettlementDays>1</SettlementDays>"
        "</OvernightIndex></Conventions>"))
    with pytest.raises(UnsupportedInputError,match="selected OvernightIndex override"):
        resolve_curve_specs(SimpleNamespace(**files),{CURVE})
    with pytest.raises(UnsupportedInputError,match="selected OvernightIndex override"):
        build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files)


@pytest.mark.parametrize("external",[False,True])
def test_composite_roles_cashflows_and_both_quote_components(tmp_path,external):
    files=source_files(tmp_path,discount=DISCOUNT if external else CURVE)
    spec=resolve_curve_specs(SimpleNamespace(**files),{CURVE})[CURVE]
    assert {x.quote_id for x in spec.quote_specs}==QUOTES.keys()
    assert tuple(x.rate_quote_id for x in spec.helper_segments[0].average_ois_quotes)==RATE_IDS
    deps={DISCOUNT:ql.FlatForward(ql.Date.from_date(ASOF),.12,ql.Actual365Fixed())} if external else {}
    curve,pillars=build_helper_curve_with_evidence(ASOF,spec,QUOTES,dependency_curves=deps)
    closure=build_helper_curve_with_cashflows(ASOF,spec,QUOTES,dependency_curves=deps)
    raw=build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files,dependency_curves=deps,capture_cashflows=True)
    ccs=build_ccs_source_yield_curve(asof=ASOF,reference=f"Yield/USD/{CURVE}",**files,
        available_curves={f"Yield/USD/{k}":v for k,v in deps.items()},capture_cashflows=True)
    for other in (closure.curve,raw.curve,ccs.curve):
        np.testing.assert_allclose(other.data(),curve.data(),atol=1e-15,rtol=0)
    assert closure.pillars==pillars==raw.pillars==ccs.pillars
    assert closure.cashflows==raw.cashflows==ccs.cashflows
    report_discount=deps[DISCOUNT] if external else curve
    for i,(pillar,group) in enumerate(zip(pillars,closure.cashflows,strict=True)):
        assert pillar.quote_key==SPREAD_IDS[i]
        assert dict(pillar.source_quote_components)=={RATE_IDS[i]:QUOTES[RATE_IDS[i]],SPREAD_IDS[i]:QUOTES[SPREAD_IDS[i]]}
        assert pillar.target_quote_id==RATE_IDS[i]
        assert pillar.target_implied_quote==pytest.approx(QUOTES[RATE_IDS[i]],abs=1e-12)
        by_leg={leg:[r for r in group.cashflows if r.leg_no==leg] for leg in range(3)}
        assert len(by_leg[1])==len(by_leg[2])==2*len(by_leg[0])
        for row in group.cashflows:
            assert row.discount_factor==pytest.approx(report_discount.discount(ql.Date.from_date(row.pay_date)),abs=1e-14)
        assert sum(r.amount*r.discount_factor for r in group.cashflows)==pytest.approx(0.,abs=1e-6)
    # Independent source components move the solved projection node, with
    # opposite directions for a higher fixed rate and higher paid basis spread.
    changes=[]
    for key in (RATE_IDS[-1],SPREAD_IDS[-1]):
        bumped,_=build_helper_curve_with_evidence(ASOF,spec,{**QUOTES,key:QUOTES[key]+.0001},dependency_curves=deps)
        changes.append(bumped.data()[-1]-curve.data()[-1])
    assert changes[0]<-1e-5 and changes[1]>1e-5


def test_composite_source_must_be_complete_and_exact(tmp_path):
    files=source_files(tmp_path)
    market=files["market_file"]
    original=market.read_text()
    key=RATE_IDS[-1]
    baseline=build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files)
    market.write_text(original+f"{ASOF} {key} {QUOTES[key]}\n")
    result=build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files)
    assert len(result.pillars)==len(TENORS)
    assert result.curve.data()==baseline.curve.data()
    market.write_text(original+f"{ASOF} {key} 0.9\n")
    # Pinned ORE CSVLoader inserts MarketDatum objects into a set whose key is
    # (date, quote ID); the first row wins and a conflicting later value is
    # ignored. Keep this behavior explicit rather than rejecting the source.
    from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
    quotes, duplicates=read_ore_market_quotes(market,ASOF,{key})
    assert quotes[key]==QUOTES[key]
    assert len(duplicates)==1 and duplicates[0].kept_value==QUOTES[key]
    assert duplicates[0].skipped_value==0.9
    conflict=build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files)
    assert conflict.curve.data()==baseline.curve.data()
    assert conflict.pillars==baseline.pillars
    market.write_text("\n".join(line for line in original.splitlines() if key not in line)+"\n")
    with pytest.raises(UnsupportedInputError,match="missing selected"):
        build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files)


@pytest.mark.parametrize("mode",["maturity","nondefault","external_projection"])
def test_unrepresented_average_ois_is_explicit(tmp_path,mode):
    files=source_files(tmp_path,projection=DISCOUNT if mode=="external_projection" else CURVE,
        extra_segment="<Priority>3</Priority>" if mode=="nondefault" else "")
    if mode=="maturity":
        config=files["curve_config_file"]
        config.write_text(config.read_text().replace(SPREAD_IDS[-1],SPREAD_IDS[-1].replace("3Y","4Y")))
    with pytest.raises(UnsupportedInputError,match={"maturity":"maturities differ","nondefault":"overlap/priority",
                          "external_projection":"projection curve"}[mode]):
        build_ore_helper_curve(asof=ASOF,curve_id=CURVE,**files)


def test_cutoff_uses_native_one_calendar_day_not_previous_fixing(tmp_path):
    files=source_files(tmp_path)
    terms=resolve_curve_specs(SimpleNamespace(**files),{CURVE})[CURVE].helper_segments[0].average_ois
    geometry=resolve_average_ois_geometry(ASOF,terms,"1Y","USD")
    coupon=geometry.overnight[0]
    assert max(coupon.weights)==pytest.approx(4/360) # Good Friday and Easter weekend nearby
    assert len(coupon.value_dates)>len(coupon.native_value_dates)
    assert coupon.effective_fixing_dates[-2:]==(coupon.fixing_date,)*2
    boundary=coupon.native_value_dates[coupon.native_cutoff_index]
    end=coupon.native_value_dates[-1]
    dates=[ASOF,boundary,boundary+timedelta(days=1),end]
    dfs=[1.,.99,.989,.98]
    curve=ql.DiscountCurve([ql.Date.from_date(d) for d in dates],dfs,ql.Actual360())
    start_df=curve.discount(ql.Date.from_date(coupon.native_value_dates[0]))
    expected=log(start_df/(.99*(.989/.99)**((end-boundary).days)))/sum(coupon.native_weights)
    assert coupon.forecast_rate(curve)==pytest.approx(expected,abs=1e-14)
    uncapped=resolve_average_ois_geometry(ASOF,replace(terms,rate_cutoff=0),"1Y","USD").overnight[0]
    assert abs(uncapped.forecast_rate(curve)-coupon.forecast_rate(curve))>.01



def test_report_candidate_recognizes_composite_segment():
    from xml.etree import ElementTree as ET
    from ingot.adapters.report_inputs.curvebuilding_source_candidates import supports_ccs_source_recipe
    node=ET.fromstring("<YieldCurve><Segments><Simple><Type>OIS</Type></Simple>"
                       "<AverageOIS><Type>Average OIS</Type></AverageOIS></Segments></YieldCurve>")
    assert supports_ccs_source_recipe(node)
