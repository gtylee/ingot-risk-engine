from types import SimpleNamespace

import pytest

from ingot.adapters.risk_inputs.ore_xva_sensitivity import resolve_xva_sensitivity
from ingot.adapters.risk_inputs.ore_xva_sensitivity_vols import (
    _bilinear_flat, _linear_flat, _ore_pinned_atm_recast_spread,
)
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml


def _section(role, values):
    return SimpleNamespace(selector=SimpleNamespace(
        objects={role: SimpleNamespace(values=values)}))


def _definitions():
    return parse_sensitivity_xml("""<SensitivityAnalysis>
      <DiscountCurves>
        <DiscountCurve ccy="EUR"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
          <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors>
          <ParConversion><Instruments>OIS,OIS</Instruments><SingleCurve>true</SingleCurve>
            <Conventions><Convention id="OIS">EUR-OIS</Convention></Conventions></ParConversion>
        </DiscountCurve>
        <DiscountCurve ccy="USD"><ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
          <ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors>
        </DiscountCurve>
      </DiscountCurves>
      <IndexCurves><IndexCurve index="EUR-EURIBOR-6M"><ShiftType>Absolute</ShiftType>
        <ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors>
      </IndexCurve><IndexCurve index="USD-LIBOR-3M"><ShiftType>Absolute</ShiftType>
        <ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors>
      </IndexCurve></IndexCurves>
      <FxSpots><FxSpot ccypair="USDEUR"><ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
        <ShiftScheme>Central</ShiftScheme></FxSpot></FxSpots>
      <CreditCurves><CreditCurve name="CPTY_A"><Currency>USD</Currency><ShiftType>Absolute</ShiftType>
        <ShiftSize>0.0001</ShiftSize><ShiftScheme>Forward</ShiftScheme><ShiftTenors>1Y,5Y</ShiftTenors>
      </CreditCurve></CreditCurves>
      <SwaptionVolatilities><SwaptionVolatility ccy="EUR"><ShiftType>Relative</ShiftType>
        <ShiftSize>0.01</ShiftSize><ShiftScheme>Forward</ShiftScheme><ShiftExpiries>5Y</ShiftExpiries>
        <ShiftStrikes>0</ShiftStrikes><ShiftTerms>5Y</ShiftTerms>
      </SwaptionVolatility><SwaptionVolatility ccy="USD"><ShiftType>Relative</ShiftType>
        <ShiftSize>0.01</ShiftSize><ShiftScheme>Forward</ShiftScheme><ShiftExpiries>5Y</ShiftExpiries>
        <ShiftStrikes>0</ShiftStrikes><ShiftTerms>5Y</ShiftTerms>
      </SwaptionVolatility></SwaptionVolatilities>
      <FxVolatilities><FxVolatility ccypair="EURUSD"><ShiftType>Relative</ShiftType>
        <ShiftSize>0.01</ShiftSize><ShiftScheme>Forward</ShiftScheme><ShiftExpiries>5Y</ShiftExpiries>
        <ShiftStrikes>0</ShiftStrikes>
      </FxVolatility></FxVolatilities>
      <ComputeGamma>false</ComputeGamma><UseSpreadedTermStructures>true</UseSpreadedTermStructures>
    </SensitivityAnalysis>""")


def _assembly():
    ref_spot = "FX/USDEUR/USDEUR"
    refs = {
        "DiscountingCurves": {"EUR": "Yield/EUR/EUR-OIS", "USD": "Yield/USD/USD-OIS"},
        "IndexForwardingCurves": {"EUR-EURIBOR-6M": "Yield/EUR/EUR6M",
                                   "USD-LIBOR-3M": "Yield/USD/USD3M"},
        "FxSpots": {"USDEUR": ref_spot},
        "DefaultCurves": {"CPTY_A": "Default/USD/CPTY_A"},
        "SwaptionVolatilities": {"EUR": "SwaptionVolatility/EUR/VEUR",
                                  "USD": "SwaptionVolatility/USD/VUSD"},
        "FxVolatilities": {"EURUSD": "FXVolatility/EUR/USD/VOL"},
    }
    role = SimpleNamespace(selector=SimpleNamespace(objects={
        name: SimpleNamespace(values=values) for name, values in refs.items()
    }))
    ccs = SimpleNamespace(
        fx_spots={ref_spot: SimpleNamespace(pair="USDEUR", quote_id="FX/RATE/USD/EUR")},
        swaption_surfaces={"SwaptionVolatility/EUR/VEUR": object(),
                           "SwaptionVolatility/USD/VUSD": object()},
        fx_vol_surfaces={"FXVolatility/EUR/USD/VOL": object()},
    )
    return SimpleNamespace(roles={"pricing": role}, ccs_calibration_market=ccs)


def test_classic_xva_resolves_fourteen_role_bound_factors_and_keeps_controls():
    result = resolve_xva_sensitivity(_definitions(), _assembly(), base_currency="EUR")

    assert len(result.shifts) == 14
    assert len({shift.key for shift in result.shifts}) == 14
    assert result.compute_gamma is False
    assert result.use_spreaded_term_structures is True
    assert result.shifts[0].label.ore_type == "DiscountCurve"
    assert result.shifts[0].key.coordinate_value("pillar") == "1Y"
    assert result.shifts[-3].key.kind == "SWAPTION_VOLATILITY"
    assert result.shifts[-1].key.kind == "FX_VOLATILITY"
    assert sum(shift.scheme == "central" for shift in result.shifts) == 1


def test_classic_xva_configured_vol_spread_interpolation_is_linear_and_flat():
    assert _linear_flat(((1.0, 0.01), (3.0, 0.03)), -1.0) == 0.01
    assert _linear_flat(((1.0, 0.01), (3.0, 0.03)), 2.0) == pytest.approx(0.02)
    assert _linear_flat(((1.0, 0.01), (3.0, 0.03)), 5.0) == 0.03
    grid = ((0.01, 0.02), (0.03, 0.04))
    assert _bilinear_flat((1.0, 3.0), (12.0, 36.0), grid, 2.0, 24.0) == pytest.approx(0.025)
    assert _bilinear_flat((1.0, 3.0), (12.0, 36.0), grid, 7.0, 48.0) == 0.04


def test_classic_xva_atm_vol_recast_matches_pinned_ore_upper_neighbor_behavior():
    times = (1.0, 5.0, 10.0)
    terms = (1.0, 5.0, 10.0)
    grid = ((0.01, 0.02, 0.03), (0.04, 0.05, 0.06),
            (0.07, 0.08, 0.09))

    # Pinned scenarioutilities.cpp overwrites the expiry/term weights in the
    # final singleton ATM strike dimension, so it selects upper neighbors.
    assert _ore_pinned_atm_recast_spread(times, terms, grid, 1.0, 10.0) == 0.06
    assert _ore_pinned_atm_recast_spread(times, terms, grid, 2.0, 10.0) == 0.06
    assert _ore_pinned_atm_recast_spread(times, terms, grid, 6.0, 6.0) == 0.09
    assert _ore_pinned_atm_recast_spread(times, terms, grid, 0.5, 0.5) == 0.01
