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
