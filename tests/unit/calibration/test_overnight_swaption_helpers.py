"""Native overnight helper geometry, target amounts and explicit model scope."""
from datetime import date
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import (
    _curve_view, _instrument_for_target, _target_schedule,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_swap_index_terms
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.calibration.lgm import OvernightFloatingCoupon, OvernightSwaptionConvention, price_swaption
from ingot.calibration.lgm.coupon_projection import projected_coupon_amount
from ingot.calibration.lgm.pro_rata import compile_pro_rata_cashflows
from ingot.calibration.lgm.pro_rata_fit import fit_pro_rata_lgm
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.simulation import LGMParams


ASOF = date(2024, 1, 31)
HASHES = (("marketDataFile", "a" * 64), ("curveConfigFile", "b" * 64))


def test_selected_native_overnight_swap_index_override_is_not_ignored():
    conventions = ET.fromstring(
        "<Root><SwapIndex><Id>ON-SWAP</Id><Conventions>ON</Conventions></SwapIndex>"
        "<OIS><Id>ON</Id><Index>USD-FedFunds</Index><SpotLag>2</SpotLag>"
        "<FixedFrequency>Annual</FixedFrequency></OIS>"
        "<OvernightIndex><Id>USD-FedFunds</Id><FixingCalendar>US</FixingCalendar>"
        "<DayCounter>A365</DayCounter><SettlementDays>1</SettlementDays>"
        "</OvernightIndex></Root>"
    )
    with pytest.raises(UnsupportedInputError, match="selected OvernightIndex override"):
        resolve_swap_index_terms("ON-SWAP", conventions, ASOF)


def test_selected_term_swap_index_calendar_override_is_not_silently_reconstructed():
    conventions = ET.fromstring(
        "<Root><SwapIndex><Id>TERM-SWAP</Id><Conventions>TERM</Conventions></SwapIndex>"
        "<Swap><Id>TERM</Id><Index>EUR-EURIBOR-6M</Index>"
        "<FixedFrequency>Annual</FixedFrequency><FixedDayCounter>30/360</FixedDayCounter></Swap>"
        "<IborIndex><Id>EUR-EURIBOR-6M</Id><FixingCalendar>US</FixingCalendar>"
        "<DayCounter>ACT/360</DayCounter><SettlementDays>2</SettlementDays>"
        "<BusinessDayConvention>ModifiedFollowing</BusinessDayConvention>"
        "<EndOfMonth>true</EndOfMonth></IborIndex></Root>"
    )
    with pytest.raises(ExposureCcsMarketError, match="selected IborIndex override"):
        resolve_swap_index_terms("TERM-SWAP", conventions, ASOF)


@pytest.mark.parametrize(("tag", "averaging", "mode"), [
    ("OIS", ql.RateAveraging.Compound, "compound"),
    ("AverageOIS", ql.RateAveraging.Simple, "simple_telescopic"),
])
def test_overnight_ore_helper_replicates_premium_amounts_and_prorata(tag, averaging, mode):
    q_asof = ql.Date.from_date(ASOF)
    reference = "SwaptionVolatility/USD/ON"
    request = SimpleNamespace(factor="IR:USD", surface=SimpleNamespace(object_reference=reference))
    target = SimpleNamespace(term=SimpleNamespace(source="5Y"),
                             expiry=SimpleNamespace(source="2M"), strike_kind="ATM", ordinal=0)
    surface = SimpleNamespace(
        short_swap_index_base="USD-CMS-FEDFUNDS-1Y", swap_index_base="USD-CMS-FEDFUNDS-30Y",
        quote_type="Normal", source_sha256=HASHES,
        surface=ql.ConstantSwaptionVolatility(
            q_asof, ql.UnitedStates(ql.UnitedStates.Settlement), ql.Following,
            .012, ql.Actual360(), ql.Normal),
    )
    conventions = ET.fromstring(
        "<Root><SwapIndex><Id>USD-CMS-FEDFUNDS-1Y</Id><Conventions>ON</Conventions></SwapIndex>"
        "<SwapIndex><Id>USD-CMS-FEDFUNDS-30Y</Id><Conventions>ON</Conventions></SwapIndex>"
        f"<{tag}><Id>ON</Id><Index>USD-FedFunds</Index><SpotLag>2</SpotLag>"
        "<FixedDayCounter>30/360</FixedDayCounter><FixedFrequency>Annual</FixedFrequency>"
        f"</{tag}></Root>"
    )
    dates = [q_asof, ql.Date(31, 1, 2026), ql.Date(31, 1, 2034)]
    q_discount = ql.DiscountCurve(dates, [1., .95, .78], ql.Actual360(), ql.NullCalendar())
    q_projection = ql.DiscountCurve(dates, [1., .93, .74], ql.Actual365Fixed(), ql.NullCalendar())
    discount = _curve_view(q_discount, "Yield/USD/D", HASHES, role="discount")
    projection = _curve_view(q_projection, "Yield/USD/P", HASHES, role="projection")
    with source_curve_ql_state(ASOF, at_par_coupons=True):
        schedule = _target_schedule(request, target, surface, conventions, ASOF)
        instrument, _ = _instrument_for_target(
            request, target, surface, .012, discount, projection, "Yield/USD/P",
            conventions, ASOF, resolved_schedule=schedule)
        index = make_index("USD-FedFunds", forwarding_curve=q_projection)
        # The upstream Python QL1.44 wheel exposes settlementDays on
        # SwaptionHelper but ignores it in the O/N branch. The pinned ORE
        # fork explicitly uses spot lag. Construct the actual QL O/N swap
        # independently with that pinned geometry and vanilla Bachelier.
        calendar = index.fixingCalendar()
        expiry = calendar.advance(q_asof, ql.Period("2M"), index.businessDayConvention())
        start = calendar.advance(expiry, 2, ql.Days, index.businessDayConvention())
        end = calendar.advance(start, ql.Period("5Y"), index.businessDayConvention())
        dates = ql.Schedule(start, end, ql.Period("1Y"), calendar,
                            index.businessDayConvention(), index.businessDayConvention(),
                            ql.DateGeneration.Forward, False)
        def swap(rate):
            underlying = ql.OvernightIndexedSwap(
                ql.Swap.Receiver, [1.0], dates, rate, index.dayCounter(),
                [1.0], dates, index, 0., 0, ql.Following, ql.NullCalendar(),
                True, averaging)
            underlying.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(q_discount)))
            return underlying
        atm = swap(0.).fairRate()
        underlying = swap(atm)
        option = ql.Swaption(underlying, ql.EuropeanExercise(expiry))
        option.setPricingEngine(ql.BachelierSwaptionEngine(
            ql.YieldTermStructureHandle(q_discount), ql.QuoteHandle(ql.SimpleQuote(.012)),
            ql.Actual365Fixed()))
        assert isinstance(instrument.convention, OvernightSwaptionConvention)
        assert instrument.convention.averaging_method == mode
        # Native OvernightIndexedSwapIndex uses index DC, not the XML generic
        # OIS FixedDayCounter setting; helper spot lag is configured explicitly.
        assert instrument.convention.fixed_day_count == "ACT/360"
        assert instrument.quote.expiry == expiry.to_date()
        assert instrument.quote.swap_start == underlying.startDate().to_date()
        assert instrument.forward == pytest.approx(underlying.fairRate(), abs=2e-14)
        assert instrument.annuity == pytest.approx(abs(underlying.fixedLegBPS()) / 1e-4, abs=2e-14)
        assert instrument.target_price == pytest.approx(option.NPV(), abs=2e-14)
        for raw, coupon in zip(underlying.floatingLeg(), instrument.floating_schedule, strict=True):
            native = ql.as_overnight_indexed_coupon(raw)
            assert isinstance(coupon, OvernightFloatingCoupon)
            assert coupon.value_date == native.valueDates()[0].to_date()
            assert coupon.projection_maturity_date == native.valueDates()[-1].to_date()
            assert coupon.payment_date == native.date().to_date()
            assert projected_coupon_amount(coupon, projection) == pytest.approx(native.amount(), abs=3e-15)
        cashflows = compile_pro_rata_cashflows(instrument, discount, projection)
        assert cashflows.floating_to_fixed_ratio == 1
        fit = fit_pro_rata_lgm((instrument,), discount, projection,
                              model_clock="ACT/360", kappa=.03, max_alpha=.5, bracket_steps=48)
        assert abs(fit.price_residuals[0]) < 1e-12
        params = LGMParams.constant(.01, .03, model_reference_date=ASOF, model_day_counter="ACT/360")
        with pytest.raises(ValueError, match="overnight helper calibration requires the native proRata"):
            price_swaption(instrument, ASOF, discount, params, projection_curve=projection)
