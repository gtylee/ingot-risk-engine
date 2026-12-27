"""Validation entry points for native ORE simulation intermediates."""

from pathlib import Path

from ingot.ore_definitions.simulation_artifacts import (
    read_ore_aggregation_scenario_data, read_ore_npv_cube,
)

def inspect_ore_simulation_artifact(path: Path, artifact_format: str) -> dict[str, object]:
    """Parse one declared simulation intermediate and return JSON-safe structure."""
    if artifact_format == "ore_npv_cube":
        cube = read_ore_npv_cube(path)
        return {
            "format": "ORE NPVCubeWithMetaData (gzip or native text)",
            "status": "PASS",
            "asof": cube.asof.isoformat(),
            "id_count": len(cube.ids),
            "ids": list(cube.ids),
            "date_count": len(cube.dates),
            "samples": cube.samples,
            "depth": cube.depth,
            "uses_double_precision": cube.uses_double_precision,
            "scenario_generator_metadata": cube.scenario_generator_xml is not None,
            "store_flows": cube.store_flows,
            "store_credit_state_npvs": cube.store_credit_state_npvs,
            "data_row_count": cube.data_rows,
        }
    if artifact_format == "ore_aggregation_scenario_data":
        data = read_ore_aggregation_scenario_data(path)
        return {
            "format": "ORE AggregationScenarioData (gzip or native text)",
            "status": "PASS",
            "date_count": data.dim_dates,
            "samples": data.dim_samples,
            "keys": [{"type": kind, "qualifier": qualifier} for kind, qualifier in data.keys],
            "data_row_count": data.data_rows,
        }
    raise ValueError(f"unsupported ORE simulation artifact format {artifact_format!r}")


__all__ = ["inspect_ore_simulation_artifact"]
