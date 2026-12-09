from dataclasses import replace
from datetime import date

import pytest

from ingot import (
    CalibrationRequest, calibrate_market, FlatCurve, DiscountRatioRecipe,
    SwaptionVolRecipe, SwapIndexCalibrationConvention, SwaptionCalibrationTarget, LgmFitRecipe,
)
from ingot.errors import UnsupportedInputError

ASOF = date(2024, 1, 31)
END = date(2054, 1, 31)

def flat(key, currency="EUR", rate=.02, anchor=ASOF, day_count="A365F"):
    return FlatCurve(curve_id=key, currency=currency, rate=rate, anchor_date=anchor,
                     end_date=END, day_count=day_count, extrapolate=True, provenance="test")

def ratio(key, base, num, den, currency="EUR"):
    return DiscountRatioRecipe(curve_id=key, currency=currency, base_curve_id=base,
                               numerator_curve_id=num, denominator_curve_id=den, provenance="test")

def test_dependency_order_ratio_and_transport():
    base, num, den = flat("base"), flat("num", rate=.03), flat("den", rate=.01)
    r = ratio("ratio","base","num","den")
    result = calibrate_market(request=CalibrationRequest(asof=ASOF,curves=(r,num,den,base)))
    assert result.curve("ratio").discount(5.) == pytest.approx(
        result.curve("base").discount(5.) * result.curve("num").discount(5.) / result.curve("den").discount(5.))
    assert tuple(c.curve_id for c in result.to_market_inputs().curves)==("ratio","num","den","base")
    with pytest.raises(ValueError,match="itself"):
        calibrate_market(request=CalibrationRequest(asof=ASOF,curves=(replace(r,base_curve_id="ratio"),num,den)))
    with pytest.raises(ValueError,match="missing"):
        calibrate_market(request=CalibrationRequest(asof=ASOF,curves=(r,num,den)))
    with pytest.raises(ValueError,match="duplicate"):
        CalibrationRequest(asof=ASOF,curves=(base,base))

def test_mixed_anchor_ratio_readable_but_no_transport():
    base=flat("base",anchor=date(2024,1,30))
    num,den=flat("num"),flat("den")
    r=ratio("ratio","base","num","den")
    result=calibrate_market(request=CalibrationRequest(asof=ASOF,curves=(r,base,num,den)))
    assert result.curve("ratio").discount(5.)>0
    with pytest.raises(UnsupportedInputError,match="losslessly"):
        result.to_market_inputs()
    assert len(result.to_market_inputs(curve_ids=("num","den")).curves)==2

def test_native_swaption_lgm_composition():
    d,p=flat("d"),flat("p",rate=.027,day_count="A360")
    conv=SwapIndexCalibrationConvention(swap_index_name="EUR-CMS-30Y",
        floating_index_name="EUR-EURIBOR-6M",fixed_frequency="1Y",fixed_day_count="A365F",
        discount_curve_id="d",projection_curve_id="p")
    s=SwaptionVolRecipe(surface_id="s",asof=ASOF,option_tenors=("1Y","2Y"),
        swap_tenors=("1Y","5Y"),volatilities=((.006,.007),(.0065,.0075)),
        short_index=conv,long_index=conv,calendar="TARGET",
        business_day_convention="ModifiedFollowing",day_count="A360",quote_type="Normal")
    model=LgmFitRecipe(model_id="m",surface=s,targets=(
        SwaptionCalibrationTarget(target_id="1",expiry="1Y",term="5Y"),
        SwaptionCalibrationTarget(target_id="2",expiry="2Y",term="5Y")),kappa=.03,model_day_count="A360")
    result=calibrate_market(request=CalibrationRequest(asof=ASOF,curves=(d,p),swaption_surfaces=(s,),lgm_models=(model,)))
    assert result.surface("s").volatility(expiry="1Y",term="5Y")==pytest.approx(.007)
    assert max(abs(row.price_residual) for row in result.model("m").residuals)<1e-10
    with pytest.raises(ValueError,match="identical"):
        CalibrationRequest(asof=ASOF,curves=(d,p),swaption_surfaces=(s,),lgm_models=(replace(model,surface=replace(s,quote_type="Lognormal")),))
