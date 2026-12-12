"""A helper-only discount must have a price-role object and its own grid."""
from datetime import date
from types import SimpleNamespace

import pytest
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_xva_sensitivity_par import _helper_only_cds_discounts
from ingot.errors import UnsupportedInputError
from ingot.market_types import BuiltMarket


@pytest.fixture
def source(tmp_path):
    asof = date(2024, 1, 2)
    sim = tmp_path / "xva_market.xml"
    sim.write_text("""<Simulation><Market><Currencies><Currency>CAD</Currency></Currencies>
        <YieldCurves><Configuration><Tenors>1Y,5Y</Tenors></Configuration></YieldCurves>
        </Market></Simulation>""")
    entrypoint = tmp_path / "ore.xml"
    entrypoint.write_text("<ORE><Setup/></ORE>")
    pricing = "Yield/CAD/PRICING_CAD"
    simulation = "Yield/CAD/SIMULATION_CAD"
    price_curve = ql.FlatForward(ql.Date.from_date(asof), .03, ql.Actual365Fixed())
    sim_curve = ql.FlatForward(ql.Date.from_date(asof), .09, ql.Actual365Fixed())

    def role(reference):
        return SimpleNamespace(selector=SimpleNamespace(objects={"DiscountingCurves":
            SimpleNamespace(values={"CAD": reference})}))

    assembly = SimpleNamespace(
        roles={"pricing": role(pricing), "simulation": role(simulation)},
        available_curves={pricing: price_curve, simulation: sim_curve},
        ccs_calibration_market=None, entrypoint=entrypoint,
        source_files={"xvaSensitivityMarketConfigFile": sim},
    )
    # Keep the risk market empty: CAD is used only by the CDS helper.
    market = BuiltMarket(asof, "EUR", {}, {}, {}, {}, {})
    state = SimpleNamespace(market=SimpleNamespace(curve_grids={}, market=market))
    helper = SimpleNamespace(discount_currency="CAD")

    def resolve(*shifts, tracked=False):
        state.market.curve_grids = {"CAD": object()} if tracked else {}
        return _helper_only_cds_discounts(
            assembly, SimpleNamespace(use_spreaded_term_structures=True, shifts=shifts), state, (helper,))

    return resolve, assembly, price_curve, sim


def test_helper_only_discount_is_unshifted_pricing_source_not_simulation(source):
    resolve, _, price_curve, _ = source
    assert resolve() == {"CAD": price_curve}


@pytest.mark.parametrize("missing", ("reference", "object", "grid"))
def test_helper_only_discount_never_falls_back_to_an_unrelated_object(source, missing):
    resolve, assembly, _curve, sim = source
    if missing == "reference":
        assembly.roles["pricing"].selector.objects["DiscountingCurves"].values.clear()
        reason = "helper discount currency CAD has no selected pricing curve"
    elif missing == "object":
        del assembly.available_curves["Yield/CAD/PRICING_CAD"]
        reason = "selected XVA sensitivity curve is unavailable: Yield/CAD/PRICING_CAD"
    else:
        sim.write_text(sim.read_text().replace("<Configuration>", '<Configuration curve="EUR">'))
        reason = "no configured grid for discount curve 'CAD'"
    with pytest.raises((ValueError, UnsupportedInputError), match=reason):
        resolve()


@pytest.mark.parametrize("kind,scheme", (("relative", "forward"), ("absolute", "backward"),
                                          ("absolute", "central")))
def test_helper_only_par_discount_does_not_enable_unproven_shift_modes(source, kind, scheme):
    resolve, *_ = source
    shift = SimpleNamespace(kind=kind, scheme=scheme, key=SimpleNamespace(qualifier="TestCredit"))
    with pytest.raises(UnsupportedInputError, match=rf"requires absolute forward shifts; got {kind} {scheme}"):
        resolve(shift)


def test_existing_tracked_discount_route_is_outside_the_new_shift_guard(source):
    resolve, *_ = source
    shift = SimpleNamespace(kind="relative", scheme="backward", key=SimpleNamespace(qualifier="Tracked"))
    assert resolve(shift, tracked=True) == {}
