from __future__ import annotations

from datetime import date
from hashlib import sha256

import pytest

from ingot.adapters.risk_inputs.ore_par_stress_conversion_private import (
    PrivateParStressConversionRequest, PrivateParStressConversionStage,
)
from ingot.adapters.risk_inputs.ore_par_stress_conversion_serializer_private import (
    serialize_private_par_stress_conversion,
)
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import RiskFactorKey


def _case(tmp_path):
    source = tmp_path / "portfolio.xml"
    source.write_text("<Portfolio/>\n")
    digest = sha256(source.read_bytes()).hexdigest()
    dkeys = tuple(RiskFactorKey("DISCOUNT_CURVE", "EUR", {"pillar": t}) for t in ("1Y", "2Y"))
    ikeys = tuple(RiskFactorKey("INDEX_CURVE", "EUR-ESTER", {"tenor": t}) for t in ("1Y", "2Y"))
    request = PrivateParStressConversionRequest(
        "source-scenario", "EUR", "EUR-ESTER", "Yield/EUR/EUR-ESTER", "Yield/EUR/EUR-ESTER",
        dkeys, ikeys, {dkeys[0]: 0.0, dkeys[1]: 0.01, ikeys[0]: 0.0, ikeys[1]: 0.01},
        "result.xml", {"portfolio": source}, {"portfolio": digest}, {"market": "a" * 64},
    )
    stage = PrivateParStressConversionStage(
        "source-scenario", "result.xml",
        {dkeys[0]: 0.0, dkeys[1]: 0.0099, ikeys[0]: 0.0, ikeys[1]: 0.0099},
        {dkeys[0]: 0.03, dkeys[1]: 0.04, ikeys[0]: 0.03, ikeys[1]: 0.04},
        {dkeys[0]: 0.03, dkeys[1]: 0.04, ikeys[0]: 0.03, ikeys[1]: 0.04},
        {dkeys[0]: date(2024, 3, 6), dkeys[1]: date(2025, 3, 5),
         ikeys[0]: date(2024, 3, 6), ikeys[1]: date(2025, 3, 5)},
        {"portfolio": digest},
    )
    return request, stage, dkeys, ikeys


def test_private_serializer_round_trips_complete_native_axis_semantics(tmp_path):
    request, stage, dkeys, ikeys = _case(tmp_path)
    result = serialize_private_par_stress_conversion(request, stage, asof=date(2024, 3, 5))
    assert result.scenario_label == "source-scenario"
    assert result.discount_keys == dkeys
    assert result.index_keys == ikeys
    assert result.helper_tenors == ("1D", "365D")
    assert len(result.definitions.cases[0].shifts) == 2
    shifts = {(item.family, item.qualifier): item for item in result.definitions.cases[0].shifts}
    assert shifts[("DiscountCurves", "EUR")].values == (0.0, 0.0099)
    assert shifts[("IndexCurves", "EUR-ESTER")].values == (0.0, 0.0099)
    assert "<StressTest id=\"source-scenario\">" in result.content
    assert "<ParShifts>" in result.content and "<IRCurves>false</IRCurves>" in result.content


def test_private_serializer_rejects_mismatched_date_or_partial_coverage(tmp_path):
    request, stage, _dkeys, ikeys = _case(tmp_path)
    changed = dict(stage.helper_pillar_dates)
    changed[ikeys[1]] = date(2025, 3, 6)
    bad_dates = PrivateParStressConversionStage(
        stage.scenario_label, stage.output_filename, stage.zero_shifts,
        stage.recomputed_par_quotes, stage.target_par_quotes, changed, stage.source_sha256)
    with pytest.raises(UnsupportedInputError, match="pillar dates differ"):
        serialize_private_par_stress_conversion(request, bad_dates, asof=date(2024, 3, 5))

    incomplete = dict(stage.zero_shifts)
    incomplete.pop(ikeys[1])
    bad_coverage = PrivateParStressConversionStage(
        stage.scenario_label, stage.output_filename, incomplete,
        {key: value for key, value in stage.recomputed_par_quotes.items() if key in incomplete},
        {key: value for key, value in stage.target_par_quotes.items() if key in incomplete},
        {key: value for key, value in stage.helper_pillar_dates.items() if key in incomplete},
        stage.source_sha256)
    with pytest.raises(UnsupportedInputError, match="complete bound helper axes"):
        serialize_private_par_stress_conversion(request, bad_coverage, asof=date(2024, 3, 5))


def test_private_serializer_rejects_failed_repricing_without_partial_xml(tmp_path):
    request, stage, dkeys, _ikeys = _case(tmp_path)
    quotes = dict(stage.recomputed_par_quotes)
    quotes[dkeys[1]] += 2e-8
    bad = PrivateParStressConversionStage(
        stage.scenario_label, stage.output_filename, stage.zero_shifts, quotes,
        stage.target_par_quotes, stage.helper_pillar_dates, stage.source_sha256)
    with pytest.raises(UnsupportedInputError, match="repricing gate"):
        serialize_private_par_stress_conversion(request, bad, asof=date(2024, 3, 5))
