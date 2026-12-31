"""Cheap source admission tests independent of the local native oracle."""
from datetime import date
import math
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.exposure_ccs_streaming_population import require_streamed_scope, needs_compact_population
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio
from ingot.errors import UnsupportedInputError


def _scope(trades=3, dates=242, paths=2048):
    ids = tuple(f"swap-{i}" for i in range(trades))
    # No pricing or CSA economics are evaluated by the admission function.
    book = ExposureSwapPortfolio(SimpleNamespace(contracts=tuple(SimpleNamespace(trade_id=t) for t in ids)),
        None, ids, {t: ("cp", "net") for t in ids}, {t: date(2030, 1, 1) for t in ids})
    contract = SimpleNamespace(book=book, active_terms={"net": SimpleNamespace(currency="EUR", remuneration_index="EUR-EONIA", bilateral=True, active=True,
        eligible_collateral_currencies=("EUR",), call_frequency="1D", post_frequency="1D",
        margin_period_of_risk="2W", margin_period_days=14, independent_amount_type="FIXED",
        threshold_pay=0, threshold_receive=0, minimum_transfer_amount_pay=0, minimum_transfer_amount_receive=0,
        independent_amount_held=0, remuneration_spread_pay=0, remuneration_spread_receive=0)},
                               counterparty_by_netting_set={"net": "cp"})
    policy = SimpleNamespace(mpor_mode="ActualDate", paired=True, currency="EUR",
                             simulation=SimpleNamespace(samples=paths, grid=SimpleNamespace(kind="uniform",
                             spacing=SimpleNamespace(amount=1, unit="M")), sequence="SobolBrownianBridge",
                             ordering="Steps", direction_integers="JoeKuoD7", discretization="Exact",
                             day_counter="Actual/Actual (ISDA)"))
    paired = SimpleNamespace(valuation_dates=tuple(range(dates)), dates=tuple(range(dates * 2)),
                             lag=SimpleNamespace(amount=2, unit="W"))
    xml = ET.fromstring("""<Simulation><CrossAssetModel><Currencies>
      <Currency>EUR</Currency><Currency>USD</Currency><Currency>GBP</Currency>
      <Currency>CHF</Currency><Currency>JPY</Currency></Currencies></CrossAssetModel>
      <Market><AggregationScenarioDataIndices><Index>EUR-EONIA</Index><Index>EUR-EURIBOR-3M</Index>
      <Index>USD-LIBOR-3M</Index></AggregationScenarioDataIndices>
      <AggregationScenarioDataCurrencies><Currency>EUR</Currency><Currency>USD</Currency>
      </AggregationScenarioDataCurrencies></Market></Simulation>""")
    return contract, policy, paired, xml


def test_full_grid_exact_shape_admission():
    c, p, g, xml = _scope()
    assert require_streamed_scope(c, p, g, ET.tostring(xml), 256) == (
        (0, "EUR-EONIA"), (0, "EUR-EURIBOR-3M"), (0, "USD-LIBOR-3M"), (1, "USD"), (2, ""))


@pytest.mark.parametrize(("currency", "index", "eligible", "amounts"), [
    ("EUR", "EUR-EONIA", ("EUR",), (100000.0, 250000.0, 15000.0, 30000.0)),
    ("EUR", "EUR-EONIA", ("EUR",), (80000.0, 180000.0, 12000.0, 24000.0)),
    ("USD", "USD-FedFunds", ("USD",), (0.0, 0.0, 0.0, 0.0)),
    ("USD", "USD-FedFunds", ("USD",), (0.0, 0.0, 175000.0, 225000.0)),
])
def test_full_grid_admits_eur_and_usd_cash_terms(currency, index, eligible, amounts):
    c, p, g, xml = _scope()
    terms = c.active_terms["net"]
    terms.currency = currency
    terms.remuneration_index = index
    terms.eligible_collateral_currencies = eligible
    (terms.threshold_pay, terms.threshold_receive,
     terms.minimum_transfer_amount_pay, terms.minimum_transfer_amount_receive) = amounts
    if currency == "USD":
        market = xml.find("./Market")
        indices = market.find("./AggregationScenarioDataIndices")
        indices.clear()
        ET.SubElement(indices, "Index").text = "USD-FedFunds"
        assert require_streamed_scope(c, p, g, ET.tostring(xml), 256) == (
            (0, "USD-FedFunds"), (1, "USD"), (2, ""))
    else:
        assert require_streamed_scope(c, p, g, ET.tostring(xml), 256) == (
            (0, "EUR-EONIA"), (0, "EUR-EURIBOR-3M"), (0, "USD-LIBOR-3M"), (1, "USD"), (2, ""))


@pytest.mark.parametrize("amounts", [
    (100000.0, 250000.0, 0.0, 30000.0),
    (100000.0, 250000.0, 15000.0, 30001.0),
    (0.0, 0.0, 249999.0, 250000.0),
    (-1.0, 0.0, 0.0, 0.0),
    (float("inf"), 0.0, 0.0, 0.0),
])
def test_full_grid_admits_arbitrary_finite_nonnegative_eur_amounts(amounts):
    c, p, g, xml = _scope()
    terms = c.active_terms["net"]
    (terms.threshold_pay, terms.threshold_receive,
     terms.minimum_transfer_amount_pay, terms.minimum_transfer_amount_receive) = amounts
    if all(math.isfinite(x) and x >= 0 for x in amounts):
        assert require_streamed_scope(c, p, g, ET.tostring(xml), 256)
    else:
        with pytest.raises(UnsupportedInputError, match="compact source admission"):
            require_streamed_scope(c, p, g, ET.tostring(xml), 256)


@pytest.mark.parametrize("kwargs", [{"trades": 4}, {"dates": 243}, {"paths": 2049}])
def test_compact_shape_limits(kwargs):
    c, p, g, xml = _scope(**kwargs)
    with pytest.raises(UnsupportedInputError, match="compact source admission"):
        require_streamed_scope(c, p, g, ET.tostring(xml), 256)


@pytest.mark.parametrize("change", ["currency", "mixed-net", "inactive", "options", "sticky", "unpaired", "factor", "key", "slab", "spread", "ia", "timing", "lag", "sequence", "ordering", "non-eur"])
def test_compact_unsupported_source_scopes(change):
    c, p, g, xml = _scope()
    slab = 256
    if change == "currency":
        c.active_terms["net"].currency = "USD"
    elif change == "mixed-net":
        c.counterparty_by_netting_set["other"] = "cp2"
    elif change == "inactive":
        c.active_terms.clear()
    elif change == "options":
        c.book = SimpleNamespace(trade_ids=("option",))
    elif change == "sticky":
        p.mpor_mode = "StickyDate"
    elif change == "unpaired":
        p.paired = False
    elif change == "factor":
        ET.SubElement(xml.find("./CrossAssetModel/Currencies"), "Currency").text = "AUD"
    elif change == "key":
        ET.SubElement(xml.find("./Market/AggregationScenarioDataIndices"), "Index").text = "GBP-SONIA"
    elif change == "slab":
        slab = 257
    elif change == "spread":
        c.active_terms["net"].remuneration_spread_receive = 0.01
    elif change == "ia":
        c.active_terms["net"].independent_amount_held = 1
    elif change == "timing":
        c.active_terms["net"].call_frequency = "2D"
    elif change == "lag":
        g.lag.amount = 3
    elif change == "sequence":
        p.simulation.sequence = "MersenneTwister"
    elif change == "ordering":
        p.simulation.ordering = "Factors"
    elif change == "non-eur":
        p.currency = c.active_terms["net"].currency = "USD"

    with pytest.raises(UnsupportedInputError, match="compact source admission"):
        require_streamed_scope(c, p, g, ET.tostring(xml), slab)


def test_aggregation_only_limit_selects_compact_and_smaller_route_stays_legacy():
    c, p, g, xml = _scope(trades=1)
    assert len(g.dates) * p.simulation.samples == 991_232
    assert needs_compact_population(c, p, g, ET.tostring(xml))
    assert require_streamed_scope(c, p, g, ET.tostring(xml), 256)
    c, p, g, xml = _scope(dates=75)
    assert not needs_compact_population(c, p, g, ET.tostring(xml))


@pytest.mark.parametrize("family, name", [("Equities", "TestEquity"), ("Commodities", "TestCommodity"),
                                          ("CreditNames", "TestCredit"), ("InflationIndices", "TestInflation")])
def test_compact_model_refuses_uncorrelated_trailing_families_before_cube_read(family, name):
    from pathlib import Path
    from ingot.adapters.report_inputs.exposure_ccs_streaming_population import validate_compact_model
    source = Path(__file__).resolve().parents[3] / "fixtures/ore_exposure_model/Exposure/Input/simulation_lgm_fixed.xml"
    root = ET.parse(source).getroot()
    model = root.find("./CrossAssetModel")
    group = model.find(f"./{family}")
    if group is None:
        group = ET.SubElement(model, family)
    ET.SubElement(group, "Name").text = name
    with pytest.raises(UnsupportedInputError, match="unsupported factor families"):
        validate_compact_model(ET.tostring(root), None)


def test_compact_model_requires_simple_scenario():
    from pathlib import Path
    from ingot.adapters.report_inputs.exposure_ccs_streaming_population import validate_compact_model
    from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
    source = Path(__file__).resolve().parents[3] / "fixtures/ore_exposure_model/Exposure/Input/simulation_lgm_fixed.xml"
    raw = source.read_bytes()
    parsed = parse_ore_simulation_model(raw)
    policy = SimpleNamespace(currency=parsed.cross_asset.domestic_currency,
                             simulation=SimpleNamespace(samples=parsed.process.samples, seed=parsed.process.seed))
    validate_compact_model(raw, policy)
    root = ET.fromstring(raw)
    scenario = root.find("./Parameters/Scenario")
    if scenario is None:
        scenario = ET.SubElement(root.find("./Parameters"), "Scenario")
    scenario.text = "UnsupportedScenario"
    with pytest.raises(UnsupportedInputError, match="resolved IR/FX source identity"):
        validate_compact_model(ET.tostring(root), policy)


def test_compact_model_refuses_seed_outside_native_uint32_range():
    from pathlib import Path
    from ingot.adapters.report_inputs.exposure_ccs_streaming_population import validate_compact_model
    from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
    source = Path(__file__).resolve().parents[3] / "fixtures/ore_exposure_model/Exposure/Input/simulation_lgm_fixed.xml"
    root = ET.parse(source).getroot()
    root.find("./Parameters/Seed").text = str(2**32)
    parsed = parse_ore_simulation_model(ET.tostring(root))
    policy = SimpleNamespace(currency=parsed.cross_asset.domestic_currency,
                             simulation=SimpleNamespace(samples=parsed.process.samples, seed=parsed.process.seed))
    with pytest.raises(UnsupportedInputError, match="resolved IR/FX source identity"):
        validate_compact_model(ET.tostring(root), policy)


def test_widened_saved_cube_rejects_extra_family_before_hash_or_read(tmp_path, monkeypatch):
    from pathlib import Path
    from ingot.adapters.report_inputs import exposure_ccs_saved_cli as saved
    source = Path(__file__).resolve().parents[3] / "fixtures/ore_exposure_model/Exposure/Input/simulation_lgm_fixed.xml"
    contract, policy, paired, scope_xml = _scope()
    # Use the same known supported metadata/keys and add an uncorrelated
    # asset declaration that the low-level IR/FX parser would overlook.
    root = ET.parse(source).getroot()
    equities = root.find("./CrossAssetModel/Equities")
    if equities is None:
        equities = ET.SubElement(root.find("./CrossAssetModel"), "Equities")
    ET.SubElement(equities, "Name").text = "ExtraEquity"
    old_market = root.find("./Market")
    if old_market is not None:
        root.remove(old_market)
    root.append(scope_xml.find("./Market"))
    xml = tmp_path / "simulation.xml"
    xml.write_bytes(ET.tostring(root))
    policy.depth = 4
    policy.simulation.date_grid = SimpleNamespace(close_out_grid=paired)
    assembly = SimpleNamespace(simulation_source=SimpleNamespace(path=xml))
    for name in ("_digest", "read_ore_npv_cube", "read_ore_aggregation_scenario_data"):
        monkeypatch.setattr(saved, name, lambda *a, **kw: pytest.fail("cube accessed before source admission"))
    with pytest.raises(UnsupportedInputError, match="unsupported factor families"):
        saved._bind_cubes(tmp_path, {"cubeFile": "cube.csv.gz", "scenarioFile": "scenariodata.csv.gz"},
                          assembly, contract, policy)


@pytest.mark.parametrize("family", ["FxVolatilities", "CapFloorVolatilities"])
def test_compact_model_refuses_dynamic_market_volatility(family):
    from pathlib import Path
    from ingot.adapters.report_inputs.exposure_ccs_streaming_population import validate_compact_model
    source = Path(__file__).resolve().parents[3] / "fixtures/ore_exposure_model/Exposure/Input/simulation_lgm_fixed.xml"
    root = ET.parse(source).getroot()
    market = root.find("./Market")
    group = market.find(f"./{family}")
    if group is None:
        group = ET.SubElement(market, family)
    flag = group.find("./Simulate")
    if flag is None:
        flag = ET.SubElement(group, "Simulate")
    flag.text = "Y"
    with pytest.raises(UnsupportedInputError, match="stochastic volatility surfaces"):
        validate_compact_model(ET.tostring(root), None)
