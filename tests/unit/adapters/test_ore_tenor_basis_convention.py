"""Native source convention defaults and overrides remain distinct."""
from xml.etree import ElementTree as ET

from ingot.adapters.ore_term_curve_inputs import _tenor_basis_convention


def test_native_term_basis_omitted_fields():
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>GBP-LIBOR-6M</PayIndex><ReceiveIndex>GBP-LIBOR-3M</ReceiveIndex>
    </TenorBasisSwap></Conventions>''')
    parsed=_tenor_basis_convention(root,'basis')
    assert parsed.receive_frequency=='3M' and parsed.spread_on_receive
    assert not parsed.include_spread and parsed.subperiod_coupon_type=='Compounding'


def test_native_term_basis_explicit_fields_preserved():
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>USD-LIBOR-6M</PayIndex><ReceiveIndex>USD-LIBOR-3M</ReceiveIndex>
        <ReceiveFrequency>6M</ReceiveFrequency><SpreadOnRec>false</SpreadOnRec>
        <IncludeSpread>true</IncludeSpread><SubPeriodsCouponType>Averaging</SubPeriodsCouponType>
    </TenorBasisSwap></Conventions>''')
    parsed=_tenor_basis_convention(root,'basis')
    assert parsed.receive_frequency=='6M' and not parsed.spread_on_receive
    assert parsed.include_spread and parsed.subperiod_coupon_type=='Averaging'


def test_native_term_basis_unrepresented_pay_frequency_rejected():
    import pytest
    from ingot.errors import UnsupportedInputError
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>GBP-LIBOR-6M</PayIndex><ReceiveIndex>GBP-LIBOR-3M</ReceiveIndex>
        <PayFrequency>1Y</PayFrequency>
    </TenorBasisSwap></Conventions>''')
    with pytest.raises(UnsupportedInputError,match="PayFrequency"):
        _tenor_basis_convention(root,'basis')


def test_native_overnight_basis_preserves_explicit_quarterly_coupon_frequencies():
    root=ET.fromstring('''<Conventions><TenorBasisSwap><Id>basis</Id>
        <PayIndex>USD-FedFunds</PayIndex><ReceiveIndex>USD-SOFR</ReceiveIndex>
        <PayFrequency>3M</PayFrequency><ReceiveFrequency>3M</ReceiveFrequency>
        <SpreadOnRec>true</SpreadOnRec><IncludeSpread>false</IncludeSpread>
        <SubPeriodsCouponType>Compounding</SubPeriodsCouponType>
    </TenorBasisSwap></Conventions>''')
    terms=_tenor_basis_convention(root,'basis')
    assert terms.pay_frequency=='3M'
    assert terms.receive_frequency=='3M'


def test_compounded_overnight_basis_uses_quarterly_overnight_legs():
    import QuantLib as ql
    from ingot.conventions.indices import resolve_index
    from ingot.market_builders.tenor_basis import (
        _resolved_tenor_basis, fair_overnight_tenor_basis_quote,
    )
    from ingot.market_types import ResolvedTenorBasisConventionSpec

    asof=ql.Date(10,2,2025)
    old=ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate=asof
    try:
        curve=ql.FlatForward(asof,0.04,ql.Actual365Fixed())
        terms=ResolvedTenorBasisConventionSpec(
            "USD-SOFR-FedFunds-3M-BASIS","USD-FedFunds","USD-SOFR",
            "3M","3M",True,False,"Compounding")
        assert resolve_index(terms.pay_index).overnight
        assert resolve_index(terms.receive_index).overnight
        maturity,pay_leg,_,receive_coupons,_=_resolved_tenor_basis(
            ql.Period(6,ql.Months),curve,curve,curve,asof,terms,{})
        assert maturity==ql.Date(11,8,2025)
        assert len(pay_leg)==len(receive_coupons)==2
        assert all(abs(row.spread_accrual_fraction-0.25)<0.01 for row in receive_coupons)
        resolved_maturity,spread=fair_overnight_tenor_basis_quote(
            ql.Period(6,ql.Months),curve,curve,curve,asof,terms,{})
        assert resolved_maturity==maturity
        assert abs(spread)<1e-10
    finally:
        ql.Settings.instance().evaluationDate=old


def test_source_overnight_basis_uses_published_asof_fixings_and_restores_history(tmp_path):
    from datetime import date
    import QuantLib as ql
    from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
    from ingot.conventions.indices import make_index

    asof = date(2025, 2, 10)
    qdate = ql.Date.from_date(asof)
    config = tmp_path / "curve.xml"
    conventions = tmp_path / "terms.xml"
    market = tmp_path / "market.txt"
    fixings = tmp_path / "fixings.txt"
    config.write_text("""<CurveConfiguration><YieldCurves><YieldCurve>
      <CurveId>pay-on</CurveId><Currency>USD</Currency><DiscountCurve/>
      <Segments><Simple><Type>Deposit</Type><Conventions>deposit</Conventions>
        <Quotes><Quote>MM/RATE/USD/0D/1D</Quote></Quotes></Simple>
      <TenorBasis><Type>Tenor Basis Swap</Type><Conventions>basis</Conventions>
        <ProjectionCurvePay>pay-on</ProjectionCurvePay>
        <ProjectionCurveReceive>receive-on</ProjectionCurveReceive>
        <Quotes><Quote>BASIS_SWAP/BASIS_SPREAD/1D/1D/USD/SOFR_FedFunds/6M</Quote></Quotes>
      </TenorBasis></Segments><InterpolationVariable>Discount</InterpolationVariable>
      <InterpolationMethod>LogLinear</InterpolationMethod><YieldCurveDayCounter>A365</YieldCurveDayCounter>
      </YieldCurve><YieldCurve><CurveId>receive-on</CurveId><Currency>USD</Currency>
        <Segments><Simple><Type>Deposit</Type><Conventions>sofr-deposit</Conventions>
          <Quotes><Quote>MM/RATE/USD/SOFR/0D/1D</Quote></Quotes></Simple></Segments>
        <InterpolationVariable>Discount</InterpolationVariable><InterpolationMethod>LogLinear</InterpolationMethod>
      </YieldCurve></YieldCurves></CurveConfiguration>""")
    conventions.write_text("""<Conventions>
      <Deposit><Id>deposit</Id><IndexBased>true</IndexBased><Index>USD-FedFunds</Index></Deposit>
      <Deposit><Id>sofr-deposit</Id><IndexBased>true</IndexBased><Index>USD-SOFR</Index></Deposit>
      <TenorBasisSwap><Id>basis</Id><PayIndex>USD-FedFunds</PayIndex><ReceiveIndex>USD-SOFR</ReceiveIndex>
      <PayFrequency>3M</PayFrequency><ReceiveFrequency>3M</ReceiveFrequency><SpreadOnRec>true</SpreadOnRec>
      <IncludeSpread>false</IncludeSpread><SubPeriodsCouponType>Compounding</SubPeriodsCouponType>
      </TenorBasisSwap></Conventions>""")
    market.write_text("""20250210 MM/RATE/USD/0D/1D 0.04
20250210 BASIS_SWAP/BASIS_SPREAD/1D/1D/USD/SOFR_FedFunds/6M 0.001
""")
    fixings.write_text("")
    dependency = ql.FlatForward(qdate, 0.043, ql.Actual365Fixed())
    kwargs = dict(asof=asof, curve_id="pay-on", curve_config_file=config,
        conventions_file=conventions, market_file=market, fixings_file=fixings,
        dependency_curves={"receive-on": dependency})
    index = make_index("USD-FedFunds")
    original = tuple(zip(index.timeSeries().dates(), index.timeSeries().values()))
    try:
        index.clearFixings()
        index.addFixing(qdate, 0.08)
        absent = build_ore_helper_curve(**kwargs)
        fixings.write_text("20250210 USD-FedFunds 0.05\n20250210 USD-SOFR 0.03\n")
        observed = build_ore_helper_curve(**kwargs)
        assert index.timeSeries()[qdate] == 0.08
        assert observed.spec.calibration_fixings[("USD-FEDFUNDS", asof)] == 0.05
        assert observed.spec.calibration_fixings[("USD-SOFR", asof)] == 0.03
        end = ql.Date(11, 8, 2025)
        assert abs(observed.curve.discount(end) - absent.curve.discount(end)) > 1e-5
        assert all(abs(p.residual) < 1e-8 for p in observed.pillars)
        assert {use.field_name: use.token for use in observed.currency_uses
                if use.convention_id == "basis" and use.token_kind == "index"} == {
                    "PayIndex": "USD-FedFunds", "ReceiveIndex": "USD-SOFR"}

        import pytest
        from ingot.adapters.market_inputs.ore_helper_curve import _selected_helper_currency_uses
        from ingot.errors import UnsupportedInputError

        original_xml = conventions.read_text()
        for field, token, wrong_token in (("PayIndex", "USD-FedFunds", "USD-SOFR"),
                                          ("ReceiveIndex", "USD-SOFR", "USD-FedFunds")):
            element = f"<{field}>{token}</{field}>"
            for replacement in ("", element * 2, f"<{field}>{wrong_token}</{field}>"):
                conventions.write_text(original_xml.replace(element, replacement))
                with pytest.raises(UnsupportedInputError, match=f"basis.*{field} differs"):
                    _selected_helper_currency_uses(observed.spec, observed.pillars, config, conventions)
    finally:
        index.clearFixings()
        if original:
            index.addFixings([r[0] for r in original], [r[1] for r in original])
