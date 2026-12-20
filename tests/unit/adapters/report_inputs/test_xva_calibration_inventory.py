from types import SimpleNamespace as NS

import pytest

from ingot.adapters.report_inputs.xva_calibration_inventory import completed_scenario_curve_roots
from ingot.scenario_pricing.curve_grid_validation import scenario_curve_fingerprint_key as fpkey


def _case():
    ref = "Yield/EUR/overnight"
    hashes = {"oreXml": "a"*64, "marketConfigFile": "b"*64}
    sim_hash = "c"*64
    selector = NS(selected_configuration="sim", requested_configuration="sim",
                  objects={"DiscountingCurves": NS(values={"EUR": ref, "GBP": "Yield/GBP/unused"}),
                           "IndexForwardingCurves": NS(values={"EUR-ON": ref})})
    assembly = NS(source_sha256=hashes, simulation_source=NS(source_sha256=sim_hash),
                  roles={"simulation": NS(selector=selector)})
    fp = {ref: "f"*64, fpkey("discount", ref): "d"*64, fpkey("projection", ref): "e"*64}
    generated = NS(source_sha256=tuple(("market:"+k, v) for k,v in hashes.items())+(("simulation_xml", sim_hash),),
                   market_role_configurations=(("simulation","sim"),), scenario_discount_references=(("EUR",ref),),
                   forward_references=(("EUR-ON",ref),), scenarios=NS(curve_fingerprints=fp))
    artifacts = ({"name":"scenario_cube","analytic":"simulation","status":"COMPLETE"},
                 {"name":"raw_npv_cube","analytic":"xva","status":"COMPLETE"})
    return assembly,generated,artifacts


def test_role_specific_path_evidence_excludes_dormant_references_and_is_not_first_producer():
    a,g,status = _case()
    m = completed_scenario_curve_roots(a,g,artifacts=status).metadata()
    assert m["consumer"] == "XVA" and "producer" not in m
    assert m["physical_references"] == ("Yield/EUR/overnight",)
    assert m["bindings"] == (("DiscountingCurves","EUR","Yield/EUR/overnight","d"*64),
                             ("IndexForwardingCurves","EUR-ON","Yield/EUR/overnight","e"*64))


@pytest.mark.parametrize("problem", ["selector", "mapping", "simulation_xml", "market_source", "bare_only",
                                     "missing_cube", "no_xva", "duplicate"])
def test_inconsistent_or_incomplete_path_evidence_is_never_published(problem):
    a,g,status = _case()
    if problem == "selector":
        a.roles["simulation"].selector.requested_configuration = "fallback"
    elif problem == "mapping":
        a.roles["simulation"].selector.objects["DiscountingCurves"].values["EUR"] = "Yield/EUR/other"
    elif problem == "simulation_xml":
        a.simulation_source.source_sha256 = "0"*64
    elif problem == "market_source":
        a.source_sha256["oreXml"] = "0"*64
    elif problem == "bare_only":
        del g.scenarios.curve_fingerprints[fpkey("projection","Yield/EUR/overnight")]
    elif problem == "duplicate":
        g.forward_references *= 2
    elif problem == "missing_cube":
        status = status[1:]
    else:
        status = status[:1]
    assert completed_scenario_curve_roots(a,g,artifacts=status) is None
