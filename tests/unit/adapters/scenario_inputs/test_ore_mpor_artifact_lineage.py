from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ingot.adapters.scenario_inputs.ore_mpor_artifact import (
    OreMporPredecessorCubes, build_ore_mpor_artifact_lineage,
    expected_cube_source_hashes, numerical_content_sha256,
)
from ingot.adapters.scenario_inputs.ore_mpor_xva import build_ore_mpor_predecessor_xva
from ingot.errors import UnsupportedInputError
from ingot.reports.mpor_cva_diagnostic import (
    MporCvaDiagnosticRow, render_mpor_cva_diagnostic,
)
from ingot.scenario_identity import ScenarioIdentity


def _lineage(run, cubes, *, source_sha256=None, generated=None):
    selected_run = run if generated is None else replace(
        run, generated=generated, source_factor_order=generated.factor_order,
    )
    grid_dates = tuple(selected_run.generated.scenarios.grid.calendar_dates)
    return build_ore_mpor_artifact_lineage(
        selected_run,
        expected_cube_source_hashes(selected_run) if source_sha256 is None else source_sha256,
        grid_dates=grid_dates,
        daily_dates=cubes.lineage.daily_dates,
        trade_ids=cubes.grid_raw.trade_ids,
        assignments=cubes.assignments,
        numerical_content_sha256=numerical_content_sha256(
            cubes.grid_raw, cubes.grid_deflated, cubes.daily_raw,
            cubes.daily_deflated, cubes.daily_numeraires),
    )


def test_generated_cube_carries_full_source_model_axis_lineage(predecessor_run_and_cubes):
    run, cubes = predecessor_run_and_cubes
    lineage = cubes.lineage
    lineage.assert_compatible(run, cubes)

    assert lineage.schema_version == "ore-mpor-predecessor-cubes-v2"
    assert lineage.scenario_identity == run.generated.scenarios.identity
    assert lineage.scenario_identity.path_ids == cubes.grid_raw.path_ids
    assert lineage.grid_dates == run.generated.scenarios.grid.calendar_dates
    assert lineage.grid_dates == cubes.grid_raw.dates == cubes.grid_deflated.dates
    assert lineage.daily_dates == cubes.daily_raw.dates
    assert lineage.daily_dates == cubes.daily_deflated.dates == cubes.daily_numeraires.dates
    assert lineage.factor_order == run.generated.factor_order == run.source_factor_order
    assert lineage.model_spec_fingerprint == run.generated.scenarios.model_spec_fingerprint
    assert lineage.grid_fingerprint == run.generated.scenarios.grid_fingerprint
    assert lineage.source_sha256 == cubes.source_sha256
    assert len(lineage.configuration_sha256) == len(lineage.artifact_sha256) == 64


def test_consumer_rejects_cube_from_different_raw_configuration(predecessor_run_and_cubes):
    run, cubes = predecessor_run_and_cubes
    changed_hashes = tuple(
        (name, sha256(b"different source configuration").hexdigest()
         if name == "producerOreXml" else digest)
        for name, digest in run.source_sha256
    )
    changed_run = replace(run, source_sha256=changed_hashes)
    changed_lineage = _lineage(changed_run, cubes)
    changed_cubes = replace(
        cubes, source_sha256=changed_lineage.source_sha256, lineage=changed_lineage,
    )
    assert changed_lineage.configuration_sha256 != cubes.lineage.configuration_sha256
    with pytest.raises(UnsupportedInputError, match="artifact does not match"):
        build_ore_mpor_predecessor_xva(
            run, netting_set_id="CPTY_A", cubes=changed_cubes,
        )


def test_producer_cube_identity_excludes_consumer_policy_and_csa(predecessor_run_and_cubes):
    run, cubes = predecessor_run_and_cubes
    names = set(dict(run.source_sha256))
    assert "consumerOreXml" not in names
    assert "consumerNettingFile" not in names
    cubes.lineage.assert_compatible(run, cubes)


@pytest.mark.parametrize("source_name", ("consumerOreXml", "simulationFile"))
def test_predecessor_rejects_stale_consumer_policy_or_producer_grid(
    predecessor_run_and_cubes, tmp_path, source_name,
):
    run, _cubes = predecessor_run_and_cubes
    source = run.source_files[source_name]
    changed = tmp_path / source.name
    raw = source.read_bytes()
    if source_name == "consumerOreXml":
        raw = raw.replace(b"<Parameter name=\"quantile\">0.95", b"<Parameter name=\"quantile\">0.90")
    else:
        raw = raw.replace(b"<Grid>290,2W</Grid>", b"<Grid>289,2W</Grid>")
    assert raw != source.read_bytes()
    changed.write_bytes(raw)
    files = dict(run.source_files)
    files[source_name] = changed
    stale = replace(run, source_files=files)
    with pytest.raises(UnsupportedInputError, match="source changed after calibration"):
        stale.assert_sources_unchanged()


def test_consumer_rejects_cube_with_different_factor_order(predecessor_run_and_cubes):
    run, cubes = predecessor_run_and_cubes
    generated = run.generated
    factor_order = generated.factor_order[1:] + generated.factor_order[:1]
    changed_generated = SimpleNamespace(
        scenarios=generated.scenarios,
        factor_order=factor_order,
        stream_algorithm=generated.stream_algorithm,
        stream_seed=generated.stream_seed,
        source_sha256=generated.source_sha256,
        market_role_configurations=generated.market_role_configurations,
        market_references=generated.market_references,
    )
    changed_lineage = _lineage(run, cubes, generated=changed_generated)
    changed_cubes = replace(cubes, lineage=changed_lineage)
    assert changed_lineage.factor_order != cubes.lineage.factor_order
    with pytest.raises(UnsupportedInputError, match="artifact does not match"):
        build_ore_mpor_predecessor_xva(
            run, netting_set_id="CPTY_A", cubes=changed_cubes,
        )


def test_consumer_rejects_changed_numeric_marks_with_identical_axes(predecessor_run_and_cubes):
    run, cubes = predecessor_run_and_cubes
    altered_marks = tuple(
        tuple((path[0] + (1.0 if trade_index == 0 and path_index == 0 else 0.0), *path[1:])
              for path_index, path in enumerate(trade))
        for trade_index, trade in enumerate(cubes.daily_raw.marks)
    )
    altered_raw = replace(cubes.daily_raw, marks=altered_marks)
    assert altered_raw.dates == cubes.daily_raw.dates
    assert altered_raw.path_ids == cubes.daily_raw.path_ids
    with pytest.raises(ValueError, match="lineage"):
        replace(cubes, daily_raw=altered_raw)


def test_terminal_symmetric_valuation_and_unsupported_analytics_are_reported(
    predecessor_run_and_cubes,
):
    run, cubes = predecessor_run_and_cubes
    result = build_ore_mpor_predecessor_xva(run, netting_set_id="CPTY_A", cubes=cubes)
    horizon_end = run.generated.scenarios.grid.calendar_dates[-1]
    terminal_closeout = run.request.netting_set("CPTY_A").closeout_date(horizon_end)
    assert result.generated_horizon_end == horizon_end
    assert result.last_supported_valuation_date == result.adjustment.closeout_dates[-1]
    assert result.omitted_terminal_events == ()
    assert terminal_closeout > horizon_end  # no future mark is needed by Symmetric
    assert result.terminal_default_intervals_omitted == 0
    assert result.adjustment.default_dates[-1] == horizon_end
    assert all(value == 0.0 for value in result.exposure.settled_collateral[-1])
    assert result.unsupported_analytics == (
        "DVA", "FVA", "COLVA", "trade marginal allocation",
        "trade Basel exposure report",
    )

    row = MporCvaDiagnosticRow(
        result.netting_set_id, run.source.asof, result.currency,
        result.exposure.identity.run_id, result.exposure.identity.measure,
        result.exposure.identity.day_counter, result.stream_algorithm,
        result.stream_seed, result.adjustment.cva, result.path_count,
        len(result.adjustment.default_dates),
        run.request.netting_set("CPTY_A").margin_period_days,
        result.factor_order, result.unsupported_factor_families,
        result.source_provenance_sha256, result.artifact_sha256,
        result.configuration_sha256, result.generated_horizon_end,
        result.last_supported_valuation_date, result.omitted_terminal_events,
        result.unsupported_analytics, result.scope, result.native_comparison,
    )
    report = render_mpor_cva_diagnostic(row)
    assert "ArtifactSHA256,ConfigurationSHA256,GeneratedHorizonEnd" in report
    assert f"{result.artifact_sha256},{result.configuration_sha256}" in report
    assert "LastSupportedValuationDate,OmittedTerminalEvents" in report
    assert f"{horizon_end.isoformat()},{horizon_end.isoformat()},none" in report
    assert "DVA;FVA;COLVA;trade marginal allocation;trade Basel exposure report" in report


def test_cube_schema_rejects_changed_daily_dates_and_path_ids(predecessor_run_and_cubes):
    _run, cubes = predecessor_run_and_cubes
    altered_dates = tuple(day + timedelta(days=offset)
                          for offset, day in enumerate(cubes.daily_raw.dates))
    with pytest.raises(ValueError, match="lineage"):
        replace(
            cubes,
            daily_raw=replace(cubes.daily_raw, dates=altered_dates),
            daily_deflated=replace(cubes.daily_deflated, dates=altered_dates),
            daily_numeraires=replace(cubes.daily_numeraires, dates=altered_dates),
        )

    old_identity = cubes.grid_raw.identity
    new_ids = tuple(f"changed-{index}" for index in range(len(old_identity.path_ids)))
    new_identity = ScenarioIdentity(
        old_identity.run_id, old_identity.base_currency, old_identity.measure_currency,
        old_identity.measure, old_identity.clock_reference_date,
        old_identity.day_counter, new_ids,
    )
    with pytest.raises(ValueError, match="lineage"):
        OreMporPredecessorCubes(
            replace(cubes.grid_raw, path_ids=new_ids, identity=new_identity),
            replace(cubes.grid_deflated, path_ids=new_ids, identity=new_identity),
            replace(cubes.daily_raw, path_ids=new_ids, identity=new_identity),
            replace(cubes.daily_deflated, path_ids=new_ids, identity=new_identity),
            replace(cubes.daily_numeraires, path_ids=new_ids, identity=new_identity),
            cubes.assignments, cubes.source_sha256, cubes.lineage,
        )
