from pathlib import Path
from types import SimpleNamespace

import pytest

from ingot.adapters.scenario_inputs.exposure_linear_fx_scope import (
    ordinary_fx_forward_option_scope,
)
from ingot.ore_definitions import GridInput, PeriodSpec
from ingot.reports.ore_request import OreAnalyticRequest, OreReportRequest

_ENGINE = """<PricingEngines>
    <Product type="FxOption">
        <Model>GarmanKohlhagen</Model><Engine>AnalyticEuropeanEngine</Engine>
    </Product>
</PricingEngines>"""


def _scope(tmp_path: Path, *, product_types=("FxForward", "FxOption"),
           simulation_controls="", xva_params=None, simulation_params=None,
           decay="ConstantVariance", engine=_ENGINE, dimension="ATM", sensitivity=False):
    simulation = tmp_path / "simulation.xml"
    simulation.write_text(
        f"<Simulation><Parameters>{simulation_controls}</Parameters></Simulation>")
    engines = tmp_path / "pricingengines.xml"
    engines.write_text(engine)
    active = [
        OreAnalyticRequest("xva", "Y", xva_params or {}),
        OreAnalyticRequest("simulation", "Y", simulation_params or {}),
    ]
    if sensitivity:
        active.append(OreAnalyticRequest("xvaSensitivity", "Y", {}))
    assembly = SimpleNamespace(
        product_types=product_types, report_request=OreReportRequest(tuple(active)),
        simulation_source=SimpleNamespace(path=simulation, fx_volatility_decay=decay),
        source_files={"pricingEnginesFile": engines},
        roles={"simulation": SimpleNamespace(selector=SimpleNamespace(objects={
            "FxVolatilities": SimpleNamespace(values={"pair": "selected", "dormant": "unused"}),
        }))},
        available_fx_volatilities={"selected": SimpleNamespace(dimension=dimension)},
    )
    process = SimpleNamespace(
        sequence="SobolBrownianBridge",
        grid_input=GridInput("23,3M", "uniform", 23, PeriodSpec(3, "M", "3M")),
    )
    return ordinary_fx_forward_option_scope(assembly, process)


def test_verified_fx_forward_option_scope_requires_selected_atm_surface(tmp_path):
    assert _scope(tmp_path)


@pytest.mark.parametrize("changes", [
    {"product_types": ("FxForward",)},
    {"product_types": ("FxForward", "FxOption", "Swap")},
    {"product_types": ("FxForward", "FxOption", "Swaption")},
    {"simulation_controls": "<CloseOutLag>0D</CloseOutLag>"},
    {"simulation_controls": "<MporMode>StickyDate</MporMode>"},
    {"simulation_controls": "<TimeStepsPerYear>24</TimeStepsPerYear>"},
    {"xva_params": {"useDoublePrecisionCubes": "Y"}},
    {"xva_params": {"calculationType": "NoLag"}},
    {"xva_params": {"cvaSensi": "Y"}},
    {"simulation_params": {"scenarioFile": "supplied.csv.gz"}},
    {"simulation_params": {"storeExerciseValues": "Y"}},
    {"decay": "ForwardVariance"},
    {"dimension": "Smile"},
    {"engine": _ENGINE.replace("GarmanKohlhagen", "Heston")},
    {"sensitivity": True},
])
def test_other_sources_keep_the_existing_route(tmp_path, changes):
    assert not _scope(tmp_path, **changes)
