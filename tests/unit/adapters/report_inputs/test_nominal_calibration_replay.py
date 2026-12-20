from types import SimpleNamespace

import pytest

from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _CurveReads
from ingot.adapters.report_inputs.nominal_calibration_replay import (
    _report_pass, nominal_report_lookup_evidence,
)


def test_report_lookup_snapshots_before_lazy_index_binding_and_deduplicates():
    sections = {
        "DiscountingCurves": {"X": "base", "Z": "other"},
        "YieldCurves": {"unused": "unconsumed"},
        "IndexForwardingCurves": {
            "z_alias": "overnight", "b_secondary": "later",
            "a_initial": "late", "c_discount_alias": "base",
        },
    }
    graph = {"base": ("d",), "d": (), "late": ("overnight",),
             "overnight": (), "later": (), "other": ("late",)}
    reported = set()
    pricing = _report_pass(("base",), graph, sections, reported)
    assert [r["reference"] for r in pricing] == ["base", "overnight"]
    assert pricing[1]["trigger_chain"] == (("bootstrap", "late"), ("report_index_lookup", "a_initial"))
    xva = _report_pass(("other",), graph, sections, reported)
    assert [r["reference"] for r in xva] == ["other", "late"]
    assert xva[1]["trigger_chain"] == (("bootstrap", "other"), ("consumer", "other"))


@pytest.mark.parametrize("graph", [{}, {"linked": ("linked",)}])
def test_absent_or_cyclic_build_evidence_fails_closed(graph):
    with pytest.raises(ValueError, match="incomplete nominal"):
        _report_pass(("linked",), graph, {}, set())


def test_stale_assembly_declines_receipt_before_replay():
    def reject():
        raise ValueError("source changed")

    assert nominal_report_lookup_evidence(SimpleNamespace(assert_sources_unchanged=reject), None, None) is None


def test_successful_object_reads_not_probes_are_dependencies():
    value = object()
    reads = _CurveReads({"read": value, "unread": object()})
    assert "unread" in reads
    assert reads.get("absent") is None
    assert reads.get("read") is value
    assert reads.references == {"read"}


def test_nominal_report_only_replays_roles_proved_equivalent_to_default_mappings(tmp_path):
    from ingot.adapters.ore_market_selection import resolve_pricing_configuration

    market = tmp_path / "today.xml"
    market.write_text("""<TodaysMarket>
      <Configuration id="default"><DiscountingCurvesId>base</DiscountingCurvesId></Configuration>
      <Configuration id="pricing"><DiscountingCurvesId>alias</DiscountingCurvesId></Configuration>
      <Configuration id="simulation"><DiscountingCurvesId>alternate</DiscountingCurvesId></Configuration>
      <DiscountingCurves id="base"><DiscountingCurve currency="EUR">Yield/EUR/BASE</DiscountingCurve></DiscountingCurves>
      <DiscountingCurves id="alias"><DiscountingCurve currency="EUR">Yield/EUR/BASE</DiscountingCurve></DiscountingCurves>
      <DiscountingCurves id="alternate"><DiscountingCurve currency="EUR">Yield/EUR/CHANGED</DiscountingCurve></DiscountingCurves>
    </TodaysMarket>""")
    ref = "Yield/EUR/BASE"
    assembly = SimpleNamespace(
        source_files={"marketConfigFile": market},
        source_sha256={"marketConfigFile": "bound", "curveConfigFile": "curves"},
        selected_curve_dependencies={ref: ()},
        assert_sources_unchanged=lambda: None,
    )

    def receipt(role):
        return SimpleNamespace(configuration=role, market_config_sha256="bound",
                               metadata=lambda: {"physical_references": (ref,)})

    def selected(role):
        return SimpleNamespace(selector=resolve_pricing_configuration(market, role))

    assembly.roles = {"pricing": selected("pricing"), "simulation": selected("default")}
    result = nominal_report_lookup_evidence(assembly, receipt("pricing"), receipt("default"))
    assert [x["reference"] for x in result["first_reported"]["PRICING"]] == [ref]
    assert not result["first_reported"]["XVA"]

    # Different selector IDs can be equivalent; different physical maps
    # cannot. This is not an assertion that the first analytic failed.
    assembly.roles["simulation"] = selected("simulation")
    assert nominal_report_lookup_evidence(assembly, receipt("pricing"), receipt("simulation")) is None
