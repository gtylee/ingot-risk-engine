"""Compare both Exposure yield root policies through the ordinary report builder."""
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.market_inputs.exposure_yield_plan import ExposureYieldSelection
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_heterogeneous_ordinary import (
    build_heterogeneous_ordinary_artifacts,
)
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES

from .cases import _stage, _treasury


def _reprice(entrypoint, selection):
    market = assemble_exposure_market(entrypoint, yield_selection=selection)
    reports, status, requested = build_heterogeneous_ordinary_artifacts(market)
    return market, reports, status, requested


def _shift_quote(source, quote_id, shift):
    lines = source.splitlines(keepends=True)
    positions = [i for i, line in enumerate(lines)
                 if line.startswith(f"20160205 {quote_id} ")]
    assert len(positions) == 1
    i = positions[0]
    day, key, value = lines[i].split()
    lines[i] = f"{day} {key} {float(value) + shift:.10f}\n"
    return "".join(lines)


@pytest.mark.skipif(not (NATIVE_EXAMPLES / "Exposure/Input/ore_fx.xml").is_file(),
                    reason="pinned Exposure source is unavailable")
def test_ordinary_fx_ir_on_bloated_yield_market(tmp_path):
    eur, _, _, forward, _ = _treasury(NATIVE_EXAMPLES)
    case = _stage(NATIVE_EXAMPLES, tmp_path, "fx", (eur, forward),
                  analytics=("npv", "cashflow", "simulation"), seed=801)
    entrypoint = case / "Input/ore.xml"
    ore = ET.parse(entrypoint)
    ore.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
    ore.write(entrypoint)

    configured, *wide_reports = _reprice(entrypoint, ExposureYieldSelection.CONFIGURED)
    portfolio, *selected_reports = _reprice(entrypoint, ExposureYieldSelection.PORTFOLIO)
    assert selected_reports == wide_reports
    assert portfolio.source_sha256 == configured.source_sha256
    assert portfolio.available_curves.keys() < configured.available_curves.keys()
    assert "Yield/CHF/CHF1D" in configured.available_curves.keys() - portfolio.available_curves.keys()
    assert portfolio.selected_curve_dependencies["Yield/USD/USD-IN-EUR"] == (
        "Yield/EUR/EUR1D", "Yield/EUR/EUR3M", "Yield/USD/USD3M")
    for ref, evidence in portfolio.curve_quote_evidence.items():
        assert evidence == configured.curve_quote_evidence[ref]
        curve = portfolio.available_curves[ref]
        other = configured.available_curves[ref]
        assert curve.dates() == other.dates()
        assert tuple(curve.discount(d) for d in curve.dates()) == tuple(
            other.discount(d) for d in other.dates())

    source = portfolio.source_files["marketDataFile"]
    original = source.read_text()
    source.write_text(_shift_quote(original, "IR_SWAP/RATE/CHF/2D/1D/5Y", 0.0001))
    with pytest.raises(ExposureMarketAssemblyError, match="source changed"):
        portfolio.assert_sources_unchanged()
    wide_unused, *unused_wide_reports = _reprice(entrypoint, ExposureYieldSelection.CONFIGURED)
    scoped_unused, *unused_scoped_reports = _reprice(entrypoint, ExposureYieldSelection.PORTFOLIO)
    assert unused_scoped_reports == unused_wide_reports == wide_reports
    assert scoped_unused.source_sha256["marketDataFile"] != portfolio.source_sha256["marketDataFile"]
    ref = "Yield/CHF/CHF1D"
    pillar = wide_unused.available_curves[ref].dates()[-1]
    assert wide_unused.available_curves[ref].discount(pillar) != configured.available_curves[ref].discount(pillar)

    for quote_id, shift in (("FX/RATE/EUR/USD", 0.0001), ("IR_SWAP/RATE/EUR/2D/6M/5Y", 0.0001)):
        source.write_text(_shift_quote(original, quote_id, shift))
        _, *wide_mutated = _reprice(entrypoint, ExposureYieldSelection.CONFIGURED)
        _, *scoped_mutated = _reprice(entrypoint, ExposureYieldSelection.PORTFOLIO)
        assert scoped_mutated == wide_mutated
        assert wide_mutated[0]["npv.csv"] != wide_reports[0]["npv.csv"]

    source.write_text("".join(line for line in original.splitlines(keepends=True)
                              if not line.startswith("20160205 FX/RATE/EUR/USD ")))
    for selection in ExposureYieldSelection:
        with pytest.raises(ValueError, match="FX/RATE/EUR/USD"):
            _reprice(entrypoint, selection)

    source.write_text(original)
    mappings = portfolio.source_files["marketConfigFile"]
    config = ET.parse(mappings)
    unused_alias = config.find("./DiscountingCurves[@id='xois_eur']/DiscountingCurve[@currency='CHF']")
    unused_alias.text = "Yield/EUR/EUR1D"
    config.write(mappings)
    with pytest.raises(ValueError, match="currency differs from its role binding"):
        _reprice(entrypoint, ExposureYieldSelection.CONFIGURED)
    _, *alias_reports = _reprice(entrypoint, ExposureYieldSelection.PORTFOLIO)
    assert alias_reports == selected_reports

    used_alias = config.find("./DiscountingCurves[@id='xois_eur']/DiscountingCurve[@currency='USD']")
    used_alias.text = "Yield/EUR/EUR1D"
    config.write(mappings)
    with pytest.raises(ValueError, match="currency differs from its role binding"):
        _reprice(entrypoint, ExposureYieldSelection.PORTFOLIO)


@pytest.mark.skipif(not (NATIVE_EXAMPLES / "Exposure/Input/ore_fx.xml").is_file(),
                    reason="pinned Exposure source is unavailable")
def test_compounded_basis_prerequisite_failure_stays_with_its_curve(tmp_path, monkeypatch):
    from ingot.adapters import ore_exposure_market, ore_exposure_selected_market
    from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError

    eur, usd, *_ = _treasury(NATIVE_EXAMPLES)
    case = _stage(NATIVE_EXAMPLES, tmp_path, "fx", (eur,),
                  analytics=("npv", "cashflow", "simulation"), seed=801)
    entrypoint = case / "Input/ore.xml"
    ore = ET.parse(entrypoint)
    ore.find("./Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']").text = "N"
    ore.write(entrypoint)
    shared = case.parent / "Input"
    config_file = shared / "curveconfig.xml"
    config = ET.parse(config_file)
    definitions = config.find("./YieldCurves")
    ordinary = definitions.find("./YieldCurve[CurveId='USD3M']")
    dependent = ET.fromstring(ET.tostring(ordinary))
    for node in dependent.iter():
        if node.text == "USD3M":
            node.text = "USD3M-Dependent"
    dependent.find("DiscountCurve").text = "USD6M"
    definitions.append(dependent)
    config.write(config_file)
    basis_ref, dependent_ref = "Yield/USD/USD6M", "Yield/USD/USD3M-Dependent"

    market = ET.Element("TodaysMarket")
    discounts = ET.SubElement(market, "DiscountingCurves", id="default")
    ET.SubElement(discounts, "DiscountingCurve", currency="EUR").text = "Yield/EUR/EUR1D"
    ET.SubElement(discounts, "DiscountingCurve", currency="USD").text = "Yield/USD/USD1D"
    forwards = ET.SubElement(market, "IndexForwardingCurves", id="default")
    ET.SubElement(forwards, "Index", name="EUR-EURIBOR-6M").text = "Yield/EUR/EUR6M"
    ET.SubElement(forwards, "Index", name="USD-LIBOR-3M").text = dependent_ref
    spots = ET.SubElement(market, "FxSpots", id="default")
    ET.SubElement(spots, "FxSpot", pair="EURUSD").text = "FX/EUR/USD"
    ET.ElementTree(market).write(shared / "todaysmarket.xml")
    source = shared / "market_20160205.txt"

    states = []
    build = ore_exposure_market.build_selected_exposure_market

    def capture(*args, **kwargs):
        result = build(*args, **kwargs)
        states.append(result)
        return result

    monkeypatch.setattr(ore_exposure_market, "build_selected_exposure_market", capture)
    original, *expected = _reprice(entrypoint, ExposureYieldSelection.CONFIGURED)
    assert original.selected_curve_dependencies[basis_ref] == ("Yield/USD/USD1D", "Yield/USD/USD3M")
    assert original.selected_curve_dependencies.get(dependent_ref) == (basis_ref,), states[-1].blockers
    assert {basis_ref, dependent_ref} <= original.curve_quote_evidence.keys()
    assert not states[-1].blockers.keys() & {basis_ref, dependent_ref}
    _, *scoped = _reprice(entrypoint, ExposureYieldSelection.PORTFOLIO)
    assert scoped == expected
    assert basis_ref not in states[-1].curves

    raw = source.read_text()
    quote_id = "BASIS_SWAP/BASIS_SPREAD/3M/6M/USD/5Y"
    quote_prefix = f"20160205 {quote_id} "
    quote_lines = [line for line in raw.splitlines(keepends=True) if line.startswith(quote_prefix)]
    (quote_line,) = quote_lines
    portfolio_file = case / "Input/book.xml"
    portfolio = ET.parse(portfolio_file)

    for replacement, reason in (("", "is missing"), ("nan", "must be finite"),
                                ("inf", "must be finite")):
        source.write_text(raw.replace(quote_line, f"{quote_prefix}{replacement}\n" if replacement else ""))
        for selection in ExposureYieldSelection:
            detached, *reports = _reprice(entrypoint, selection)
            assert reports == expected
            if selection is ExposureYieldSelection.CONFIGURED:
                assert reason in states[-1].blockers[basis_ref]
                assert quote_id in states[-1].blockers[basis_ref]
                assert "USD6M" in states[-1].blockers[dependent_ref]
            else:
                assert not states[-1].blockers.keys() & {basis_ref, dependent_ref}
            assert not detached.curve_quote_evidence.keys() & {basis_ref, dependent_ref}
            assert not detached.roles["pricing"].missing
            assert detached.source_sha256["marketDataFile"] != original.source_sha256["marketDataFile"]
            detached.assert_sources_unchanged()

        portfolio.getroot().append(usd)
        portfolio.write(portfolio_file)
        for selection in ExposureYieldSelection:
            consumed = assemble_exposure_market(entrypoint, yield_selection=selection)
            missing_role = f"pricing:IndexForwardingCurves:USD-LIBOR-3M:{dependent_ref}"
            assert missing_role in consumed.roles["pricing"].missing
            assert reason in states[-1].blockers[basis_ref]
            assert quote_id in states[-1].blockers[basis_ref]
            with pytest.raises(KeyError, match="USD-LIBOR-3M"):
                build_heterogeneous_ordinary_artifacts(consumed)
        portfolio.getroot().remove(usd)
        portfolio.write(portfolio_file)

    source.write_text(raw.replace(quote_line, f"{quote_prefix}invalid\n"))
    for selection in ExposureYieldSelection:
        with pytest.raises(ExposureCcsMarketError, match="invalid ORE market quote"):
            assemble_exposure_market(entrypoint, yield_selection=selection)

    portfolio.getroot().append(usd)
    portfolio.write(portfolio_file)
    source.write_text(raw)
    built, *consumed_reports = _reprice(entrypoint, ExposureYieldSelection.CONFIGURED)
    scoped, *scoped_reports = _reprice(entrypoint, ExposureYieldSelection.PORTFOLIO)
    assert consumed_reports == scoped_reports
    assert scoped.roles["pricing"].index_curves["USD-LIBOR-3M"] is scoped.available_curves[dependent_ref]
    assert scoped.curve_quote_evidence[dependent_ref] == built.curve_quote_evidence[dependent_ref]

    portfolio.getroot().remove(usd)
    portfolio.write(portfolio_file)

    def no_discount_root(*args, **kwargs):
        raise RuntimeError("compounded basis bootstrap did not find a discount root")

    monkeypatch.setattr(ore_exposure_selected_market, "build_compounded_tenor_basis_curve", no_discount_root)
    detached, *reports = _reprice(entrypoint, ExposureYieldSelection.CONFIGURED)
    assert reports == expected
    assert states[-1].blockers[basis_ref] == "compounded basis bootstrap did not find a discount root"
    assert not detached.selected_curve_dependencies.keys() & {basis_ref, dependent_ref}

    def changed_market(*args, **kwargs):
        source.write_text(raw + "# Changed while binding the selected market\n")
        no_discount_root()

    monkeypatch.setattr(ore_exposure_selected_market, "build_compounded_tenor_basis_curve", changed_market)
    with pytest.raises(ExposureMarketAssemblyError, match="source changed"):
        assemble_exposure_market(entrypoint)
